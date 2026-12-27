"""Amazing Race - autonomous RC car. Follows the dashed line; black lines help when it is lost.

  python drive_final.py                         live preview, never sends a packet
  python drive_final.py --trial --seconds 60    preview, then key 1 starts one run
  python drive_final.py --trial --pace 1        slower run (default pace is 2.4)
  python drive_final.py --video run.mp4 --log run.txt    offline replay (no car)

SPACE / Q / ESC stops at any time.
Internal unit: one lane width (W). x = right of camera, z = forward.
Command: -100 (left) .. +100 (right), see --max-steer. Curvature: positive = right turn.
"""
import argparse
import json
import math
import re
import socket
import time
from collections import deque
from pathlib import Path
from threading import Thread, Event, Lock
from time import monotonic

import cv2 as cv
import numpy as np
cv.setNumThreads(1)

URL = 'rtsp://172.16.11.1:554/live/ch00_1'
CAR = ('172.16.11.1', 23458)
ROOT = Path(__file__).resolve().parent
CALIB = ROOT / 'calib_v40.json'
WIDE = 0.35            # in a bend swing this far to the outside (may cross the DASHED line)
INSIDE = .18         # lane widths the car aims inside the centre line in bends
COAST = 6.0          # longest time a hard turn is held without a confirmed lane
UNWIND = 30          # steering units per second while the lane is unclear
AGE = .5           # oldest video frame allowed to steer (short gaps are tolerated)
STEP = .05         # command period
PRE = 6            # steering-only packets before throttle
SLEW = 40          # largest steering change per packet
REACT = .06        # picture received -> its command sent, seconds

# Defaults estimated from the v38/v39 recordings. Calibration overrides them.
DEFAULTS = dict(
    # camera: horizon row, centre column, focal length (px), camera height (W)
    v0=241.0, u0=400.0, focal=400.0, cam_h=0.377, homography=None,
    lane_cm=25.0,            # MEASURE: centre of one line to centre of the next
    trim=-12.0,              # command that drives straight
    gain=0.0066,             # curvature (1/W) per command unit
    speed=0.29,              # W per second at drive power
    delay=0.15,              # command -> motion, seconds (includes video delay)
    rear_w=0.55,             # camera to rear axle, in W
    entry_bias=0.1,          # move this far outward before a bend, in W (0 = off)
    max_left=100, max_right=100,   # largest commands sent. 45 was too little for these bends;
                             # the car's own app steers much further (its 100% setting)
    fast=2.9,                # wanted speed on straights (--fast)
    pace=2.4,                # wanted speed, lane widths per second (--pace)
    power_max=45,            # the motor never gets more than this
    power_straight=19, power_curve=17,   # start values; the camera corrects them
)


def load_config():
    cfg = dict(DEFAULTS)
    if CALIB.exists():
        cfg.update(json.loads(CALIB.read_text(encoding='utf8')))
    return cfg


def save_config(**changes):
    data = json.loads(CALIB.read_text(encoding='utf8')) if CALIB.exists() else {}
    data.update(changes)
    CALIB.write_text(json.dumps(data, indent=2), encoding='utf8')
    print('Saved', CALIB)


# ---------------------------------------------------------------- geometry
def curve_of(cfg, command):
    """Curvature (1/W, + = right) the car drives with this command."""
    return cfg['gain'] * (np.asarray(command, float) - cfg['trim'])


class Camera:
    """Flat-floor mapping between the 800x450 image and ground coordinates."""
    X0, X1, Z0, Z1, PPU = -3.0, 3.0, -1.0, 4.0, 50

    def __init__(self, cfg):
        if cfg.get('homography'):
            self.G = np.array(cfg['homography'], float)       # ground -> image
        else:
            ground = np.float32([[-.6, .8], [.6, .8], [1.2, 3], [-1.2, 3]])
            image = []
            for x, z in ground:
                v = cfg['v0'] + cfg['focal'] * cfg['cam_h'] / z
                image.append((cfg['u0'] + x * (v - cfg['v0']) / cfg['cam_h'], v))
            self.G = cv.getPerspectiveTransform(ground, np.float32(image))
        self.size = (int((self.X1 - self.X0) * self.PPU), int((self.Z1 - self.Z0) * self.PPU))
        to_ground = np.array([[1 / self.PPU, 0, self.X0],
                              [0, -1 / self.PPU, self.Z1], [0, 0, 1]])
        self.M = self.G @ to_ground                            # BEV -> image
        visible = np.zeros((450, 800), np.uint8)
        visible[262:448, 3:797] = 255
        self.visible = self.warp(visible) > 200
        # pixels too close to the sky line carry no usable ground information
        gx, gy = np.meshgrid(np.arange(self.size[0]), np.arange(self.size[1]))
        self.visible &= (self.Z1 - gy / self.PPU) < 3.6

    def warp(self, img):
        return cv.warpPerspective(img, self.M, self.size,
                                  flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)

    def to_image(self, pts):
        if len(pts) == 0:
            return np.empty((0, 2))
        p = np.c_[pts, np.ones(len(pts))] @ self.G.T
        ok = p[:, 2] * np.sign(self.G[2, 1] or 1) > -1e9
        return p[ok, :2] / p[ok, 2:3]

    def to_ground(self, pts):
        p = np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(self.G).T
        return p[:, :2] / p[:, 2:3]


def line_mask(img, light=False):
    """Thin paint that contrasts with the floor. light=True: pale lines, dark floor."""
    top = 252
    gray = cv.cvtColor(img[top:], cv.COLOR_BGR2GRAY)
    if light:
        gray = 255 - gray
    small = cv.resize(gray, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
    floor = cv.morphologyEx(small, cv.MORPH_CLOSE,
                            cv.getStructuringElement(cv.MORPH_ELLIPSE, (31, 31)))
    floor = cv.resize(floor, (gray.shape[1], gray.shape[0]))
    if light:       # inverted picture: the floor is the darker-numbered side
        dark = ((floor.astype(np.int16) - gray > 60) & (floor > 120)).astype(np.uint8)
    else:
        dark = ((gray < .62 * floor) & (floor > 95)).astype(np.uint8)
    # Remove thick blobs (furniture, shoes, carpet shadows).
    half = cv.morphologyEx(dark[::2, ::2], cv.MORPH_OPEN,
                           cv.getStructuringElement(cv.MORPH_ELLIPSE, (21, 21)))
    if half.any():
        thick = cv.resize(half, (gray.shape[1], gray.shape[0]), interpolation=cv.INTER_NEAREST)
        dark &= 1 - cv.dilate(thick, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv.connectedComponentsWithStats(dark, 8)
    keep = stats[:, 4] >= 12
    keep[0] = False
    out = np.zeros((450, 800), np.uint8)
    out[top:] = keep[lab].astype(np.uint8) * 255
    return out


# ---------------------------------------------------------------- perception
def arc(x, z, psi, k, s):
    """Points and headings along arcs; k may be an array (one row per arc)."""
    k = np.asarray(k, float)[..., None]
    k = np.where(np.abs(k) < 1e-4, 1e-4, k)
    head = psi + k * s
    px = x + (np.cos(psi) - np.cos(head)) / k
    pz = z + (np.sin(head) - np.sin(psi)) / k
    return px, pz, head


class LaneTracer:
    """Follows the lane centre in ground coordinates, using one or both lines.

    At every step a set of short arcs is tried; the best one is the arc whose
    left and/or right offsets by half a lane fall on painted pixels.
    """
    DS = .18
    KS = np.linspace(-1.4, 1.4, 29)
    SHIFT = np.array([-.06, -.03, 0, .03, .06])

    def __init__(self, cam):
        self.cam = cam
        self.field = None
        self.fields = {}
        self.kinds = ('dash', 'solid')     # (left, right) boundary of OUR lane
        self.width = 1.0                   # lane width of THIS board, in W
        self.light = False                 # True: pale lines on a dark floor
        self.learned = False               # board known: never guess again in this run
        self.forget()

    def forget(self):
        # Painted points remembered in vehicle coordinates, per line type.
        self.points = {k: (np.empty((0, 2)), np.empty(0)) for k in ('solid', 'dash')}

    def move(self, matrix, cam_pos):
        for name, (p, age) in self.points.items():
            self.points[name] = ((p - cam_pos) @ matrix.T, age)

    def raster(self, pts):
        c = self.cam
        out = np.zeros((c.size[1], c.size[0]), np.uint8)
        i = np.rint((pts[:, 0] - c.X0) * c.PPU).astype(int)
        j = np.rint((c.Z1 - pts[:, 1]) * c.PPU).astype(int)
        ok = (i >= 0) & (i < c.size[0]) & (j >= 0) & (j < c.size[1])
        out[j[ok], i[ok]] = 1
        return out

    def field_of(self, layer):
        dist = cv.distanceTransform(1 - layer, cv.DIST_L2, 3) / self.cam.PPU
        return np.exp(-(np.minimum(dist, 5) / .075) ** 2).astype(np.float32)

    def prepare(self, img):
        bev = (self.cam.warp(line_mask(img, self.light)) > 60).astype(np.uint8)
        # Short pieces are dashes; long pieces are solid lines.
        n, lab, stats, _ = cv.connectedComponentsWithStats(bev, 8)
        long_piece = np.hypot(stats[:, 2], stats[:, 3]) > .75 * self.cam.PPU
        long_piece[0] = False
        solid = long_piece[lab].astype(np.uint8)
        c = self.cam
        live, full = {}, {}
        for name, layer in (('solid', solid), ('dash', bev & (1 - solid))):
            now = layer & c.visible.astype(np.uint8)
            live[name] = self.field_of(now)
            # Keep remembered paint only where the camera cannot look now.
            p, age = self.points[name]
            i = np.rint((p[:, 0] - c.X0) * c.PPU).astype(int)
            j = np.rint((c.Z1 - p[:, 1]) * c.PPU).astype(int)
            inside = (i >= 0) & (i < c.size[0]) & (j >= 0) & (j < c.size[1]) & (age < 45)
            keep = inside.copy()
            keep[inside] = ~c.visible[j[inside], i[inside]]
            jj, ii = np.nonzero(now)
            fresh = np.c_[c.X0 + ii / c.PPU, c.Z1 - jj / c.PPU]
            self.points[name] = (np.vstack([p[keep], fresh]),
                                 np.r_[age[keep] + 1, np.zeros(len(fresh))])
            full[name] = self.field_of(self.raster(self.points[name][0]))
        remembered = self.raster(np.vstack([v[0] for v in self.points.values()]))
        self.known = c.visible | (cv.dilate(remembered, np.ones((15, 15), np.uint8)) > 0)
        # The expected type counts fully, the other type only slightly.
        self.live = {}
        for name, other in (('solid', 'dash'), ('dash', 'solid')):
            f = np.maximum(full[name], .12 * full[other])
            f[~self.known] = 0
            self.fields[name] = f
            f = np.maximum(live[name], .12 * live[other])
            f[~c.visible] = 0
            self.live[name] = f
        self.field = np.maximum(full['solid'], full['dash'])

    def live_support(self, path):
        """Best evidence from the CURRENT image only, per side, along a path."""
        if len(path) < 3:
            return 0.0, 0.0
        d = np.gradient(path, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        n = np.c_[d[:, 1], -d[:, 0]]
        out = []
        for side, kind in zip((-.5, .5), self.kinds):
            p = path + side * self.width * n
            val, seen = self.sample(p[:, 0], p[:, 1], self.live[kind], self.cam.visible)
            out.append(float(val[seen].sum() / max(seen.sum(), 4)))
        return tuple(out)

    def sample(self, x, z, field, known=None):
        c = self.cam
        i = np.rint((x - c.X0) * c.PPU).astype(int)
        j = np.rint((c.Z1 - z) * c.PPU).astype(int)
        inside = (i >= 0) & (i < c.size[0]) & (j >= 0) & (j < c.size[1])
        i, j = np.clip(i, 0, c.size[0] - 1), np.clip(j, 0, c.size[1] - 1)
        seen = inside & (self.known if known is None else known)[j, i]
        return np.where(seen, field[j, i], 0), seen

    def sides(self, px, pz, head):
        """Mean paint evidence 0..1 on the left and right boundary of arcs."""
        nx, nz = np.cos(head), -np.sin(head)          # unit normal to the right
        out = []
        for side, kind in zip((-.5, .5), self.kinds):
            val, seen = self.sample(px + side * self.width * nx,
                                    pz + side * self.width * nz, self.fields[kind])
            count = seen.sum(-1)
            out.append(val.sum(-1) / np.maximum(count, 4))
        return out

    def fit_start(self, z, xs, psis, ks, prior):
        """Best (x, heading, curvature) at distance z over a first segment."""
        s = np.linspace(0, .9, 14)
        X, P, K = [a.ravel() for a in np.meshgrid(xs, psis, ks, indexing='ij')]
        px, pz, head = arc(X[:, None], z, P[:, None], K, s)
        left, right = self.sides(px, pz, head)
        score = np.maximum(left, right) + .35 * np.minimum(left, right)
        if prior is None:
            score = left + right
        if prior is not None:
            x0, p0, k0 = prior
            score = np.maximum(left, right) + .35 * np.minimum(left, right)
            score -= 8 * (X - x0) ** 2 + 1.5 * (P - p0) ** 2 + .04 * (K - k0) ** 2
        i = int(np.argmax(score))
        return (float(X[i]), float(P[i]), float(K[i])), float(left[i]), float(right[i])

    def march(self, x, z, psi, k, memory=None):
        s = np.linspace(.06, .60, 10)
        ks, shifts = np.meshgrid(self.KS, self.SHIFT, indexing='ij')
        ks, shifts = ks.ravel(), shifts.ravel()
        pts, curv, support = [(x, z)], [], []
        blind = 0
        for _ in range(22):
            sx = x + shifts * math.cos(psi)
            sz = z - shifts * math.sin(psi)
            px, pz, head = arc(sx[:, None], sz[:, None], psi, ks, s)
            left, right = self.sides(px, pz, head)
            score = (np.maximum(left, right) + .6 * np.minimum(left, right)
                     - .10 * (ks - k) ** 2 - .8 * shifts ** 2
                     - .004 * ks ** 2)
            if memory is not None and len(memory) > 2:
                # Temporal constraint: stay with the line remembered from before.
                apart = 0
                for j in (4, 9):
                    q = np.c_[px[:, j], pz[:, j]]
                    d2 = ((q[:, None] - memory[None]) ** 2).sum(2)
                    near_i = d2.argmin(1)
                    d2 = np.where(near_i < len(memory) - 1, d2.min(1), 0)
                    apart = apart + np.minimum(d2, .3)
                score -= 4 * apart
            score[np.abs(ks - k) > .55] = -1e9
            i = int(np.argmax(score))
            strength = max(left[i], right[i])
            if strength < .25:
                blind += 1
                nk, shift = k, 0.0          # carry the curvature over a gap
            else:
                blind = 0
                nk, shift = float(ks[i]), float(shifts[i])
            if blind > 2:
                break
            x += shift * math.cos(psi)
            z -= shift * math.sin(psi)
            px, pz, head = arc(x, z, psi, nk, np.array([self.DS]))
            x, z, psi = float(px[0]), float(pz[0]), float(head[0])
            k = .5 * k + .5 * nk
            pts.append((x, z))
            curv.append(nk)
            support.append(strength >= .25)
            if not (-2.8 < x < 2.8 and -.2 < z < 3.6) or abs(psi) > 3.0:
                break
        while support and not support[-1]:
            support.pop(); curv.pop(); pts.pop()
        return np.array(pts), np.array(curv)


def smooth(path, step=.18, window=5, passes=2):
    """Even spacing and a moving average; curve ends stay where they are."""
    if len(path) < 3:
        return path
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    t = np.linspace(0, s[-1], max(3, int(s[-1] / step) + 1))
    p = np.c_[np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])]
    h = window // 2
    for _ in range(passes):
        # point reflection keeps straight ends straight
        q = np.pad(p, ((h, h), (0, 0)), mode='reflect', reflect_type='odd') if len(p) > h else p
        if len(q) >= len(p) + 2 * h:
            p = np.c_[[np.convolve(q[:, i], np.ones(window) / window, 'valid') for i in (0, 1)]].T
    return p


def curvature(path, span=3):
    """Signed curvature along a path (+ = right) over a span of points."""
    if len(path) < span + 2:
        return np.zeros(max(len(path), 1))
    d = np.diff(path, axis=0)
    head = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
    length = np.linalg.norm(d, axis=1)
    k = (head[span:] - head[:-span]) / np.maximum(np.convolve(length, np.ones(span), 'valid')[:len(head) - span], .1)
    return np.pad(k, (span // 2, len(path) - len(k) - span // 2), mode='edge')


class LaneMemory:
    """Temporal state: the last reliable centre line, kept in vehicle frame."""
    ANCHOR = .8

    def __init__(self, cam):
        self.tracer = LaneTracer(cam)
        self.reset()

    def reset(self):
        self.tracer.forget()
        self.path = None
        self.curv = np.empty(0)
        self.quality = 0.0
        self.boundaries = ''
        self.hits = 0

    def move(self, ds, dtheta, rear):
        """Ego motion: re-express the remembered line in the new camera frame."""
        if self.path is None or ds == 0:
            return
        c, s = math.cos(dtheta), math.sin(dtheta)
        cam = np.array([ds * math.sin(dtheta / 2) + rear * s,
                        -rear + ds * math.cos(dtheta / 2) + rear * c])
        matrix = np.array([[c, -s], [s, c]])
        self.path = (self.path - cam) @ matrix.T
        if hasattr(self, 'tracer'):
            self.tracer.move(matrix, cam)

    def learn_board(self, img):
        """Find line colour, lane width and which side is dashed on this board."""
        tr = self.tracer
        if tr.learned:                  # one board per run of the program
            tr.forget()
            tr.prepare(img)
            return tr.fit_start(self.ANCHOR, np.linspace(-.45, .45, 31),
                                np.linspace(-.45, .45, 19), [-.3, 0, .3], None)
        grid = (np.linspace(-.45, .45, 19), np.linspace(-.45, .45, 13), [-.3, 0, .3])
        best = None
        for light in (False, True):
            tr.light = light
            tr.forget()
            tr.prepare(img)
            for kinds in (('dash', 'solid'), ('solid', 'dash'),
                          ('solid', 'solid'), ('dash', 'dash')):
                tr.kinds = kinds
                for width in (.8, .9, 1.0, 1.12, 1.25):
                    tr.width = width
                    start, left, right = tr.fit_start(self.ANCHOR, *grid, None)
                    # prefer the normal width when the evidence is equal
                    score = left + right - .08 * abs(width - 1)
                    # Usual board (dashed left, solid right, dark paint) wins
                    # unless another reading is clearly better.
                    score += .2 * (kinds == ('dash', 'solid') and not light)
                    if min(left, right) >= .16 and (best is None or score > best[0] + .02):
                        best = (score, light, kinds, width)
        if best is None:
            tr.light, tr.kinds, tr.width = False, ('dash', 'solid'), 1.0
            tr.forget()
            return None, 0.0, 0.0
        _, tr.light, tr.kinds, tr.width = best
        tr.learned = True
        tr.forget()
        tr.prepare(img)
        return tr.fit_start(self.ANCHOR, np.linspace(-.45, .45, 31),
                            np.linspace(-.45, .45, 19), [-.3, 0, .3], None)

    def update(self, img):
        """Returns True when this frame confirms the lane."""
        tr = self.tracer
        z0 = self.ANCHOR
        if self.path is None:
            start, left, right = self.learn_board(img)
            if min(left, right) < .16:        # acquisition needs BOTH lines
                self.quality, self.boundaries = 0.0, 'NEED BOTH LINES'
                return False
            index = 0
            near = None
        else:
            tr.prepare(img)
            ahead = np.flatnonzero((self.path[:, 1] >= z0 - .1) &
                                   (np.linalg.norm(self.path, axis=1) >= z0 - .1))
            if not len(ahead):
                self.reset()
                return False
            index = int(min(ahead[0], len(self.path) - 2))
            d = self.path[index + 1] - self.path[index]
            px, z0 = self.path[index]
            p0 = math.atan2(d[0], d[1])
            k0 = float(self.curv[index]) if index < len(self.curv) else 0.0
            start, left, right = tr.fit_start(
                float(z0), px + np.linspace(-.18, .18, 13),
                p0 + np.linspace(-.25, .25, 11),
                np.clip(k0 + np.array([-.4, -.2, 0, .2, .4]), -1.4, 1.4),
                (px, p0, k0))
            near = self.path[:index].copy()
        x, psi, k = start
        remembered = None if self.path is None else smooth(self.path[index:], step=.08)
        pts, curv = tr.march(x, float(z0), psi, k, remembered)
        # Memory may shape the path, but only the live image may confirm it.
        left, right = tr.live_support(smooth(pts[:10]))
        self.quality = max(left, right)
        self.boundaries = ('BOTH' if min(left, right) >= .14 else
                           'LEFT ONLY' if left >= .16 else
                           'RIGHT ONLY' if right >= .16 else 'NONE')
        if self.boundaries == 'NONE' or len(pts) < 4:
            return False                      # keep the old memory unchanged
        if near is None:
            # Fill the unseen strip between the car and the first visible point.
            s = np.arange(-1.4, -.01, tr.DS)
            bx, bz, _ = arc(x, float(z0), psi, 0.0, s)
            near = np.c_[bx, bz]
        else:
            if len(near):
                shift = .5 * (pts[0] - self.path[index])
                near = near + shift * np.linspace(0, 1, len(near))[:, None]
        path = np.vstack([near, smooth(pts)])
        behind = max(0, int(np.sum(path[:, 1] < -1.6)) - 1)
        self.path = path[behind:]
        self.curv = curvature(self.path)
        self.hits += 1
        return True

    def pose_error(self):
        """Offset of the camera from the centre line, + = car is RIGHT of it."""
        if self.path is None:
            return 0.0
        a, b = self.path[:-1], self.path[1:]
        d = b - a
        t = np.clip(-(a * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
        q = a + d * t[:, None]
        i = int(np.argmin((q * q).sum(1)))
        n = np.array([d[i, 1], -d[i, 0]]) / max(np.linalg.norm(d[i]), 1e-9)
        return float(-q[i] @ n)


# ---------------------------------------------------------------- control
class Pilot:
    """Perception memory + motion model + pure pursuit. Same code live/offline."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.cam = Camera(cfg)
        self.memory = LaneMemory(self.cam)
        self.sent = deque(maxlen=400)        # (time, command, moving)
        self.lock = Lock()                   # sender thread writes, vision reads
        self.clock = None
        self.reset()

    def reset(self):
        self.memory.reset()
        self.last_seen = None
        self.blind = 0.0                     # distance driven without evidence
        self.command = None
        self.turn = None                     # (time, command) of a hard turn
        self.turning = None                  # (since, side) before it counts
        self.dashes, self.dash_time = [], None
        self.solid = np.empty((0, 3))        # black line points: x, z, time seen
        self.stuck = 0.0                     # last time the car was seen moving
        self.began = 0.0                     # when the car started to move
        self.last_picture, self.calm_until = None, -1e9      # video stutter
        self.later = 0.0                     # steering planned after this one
        self.back = None                     # (since, side): coming back over a black line
        self.reached = -1e9                  # last time a reachable dash was known
        self.recent = deque(maxlen=20)
        self.seen_dashes = deque(maxlen=12)  # (time, dashes) for the speed
        self.pace, self.rough, self.pace_time = .0, .0, -1e9
        self.extra, self.motor, self.power_time, self.goal = 0.0, 17.0, None, .0
        self.far = deque(maxlen=5)
        self.info = {}

    def record(self, stamp, command, moving):
        with self.lock:
            self.sent.append((stamp, command, moving))

    def applied(self, stamp):
        """Command that is acting on the car at this time (delay model)."""
        when = stamp - self.cfg['delay']
        with self.lock:
            history = list(self.sent)
        for t, command, moving in reversed(history):
            if t <= when:
                return (command, moving) if when - t < .3 else (command, False)
        return 0, False

    def propagate(self, stamp):
        if self.clock is None or not 0 < stamp - self.clock < .5:
            self.clock = stamp
            return
        cfg, t = self.cfg, self.clock
        while t < stamp - 1e-6:
            dt = min(.02, stamp - t)
            command, moving = self.applied(t)
            if moving:
                ds = cfg['speed'] * dt
                k = cfg['gain'] * (command - cfg['trim'])
                self.memory.move(ds, k * ds, cfg['rear_w'])
                self.blind += ds
            t += dt
        self.clock = stamp

    def in_view(self, q):
        """True if the camera would certainly see a dash at this spot."""
        cam = self.cam
        u, v = int((q[0] - cam.X0) * cam.PPU), int((cam.Z1 - q[1]) * cam.PPU)
        return (.6 < q[1] < 1.8 and 4 <= u < cam.size[0] - 4 and 4 <= v < cam.size[1] - 4
                and bool(cam.visible[v - 4:v + 5, u - 4:u + 5].all()))

    def speed(self):
        """Lane widths per second, measured with the camera from the dashes."""
        return self.pace

    def measure(self, dashes, stamp):
        """Speed from the dashes: which driven distance brings the dashes of an
        older picture onto the new ones? The last picture gives a rough answer
        that cannot mix up neighbouring dashes (spacing 0.42), an older one
        then makes it exact."""
        past = [h for h in self.seen_dashes if .02 < stamp - h[0] <= .24 and len(h[1]) >= 2]
        self.seen_dashes.append((stamp, dashes))
        if not past or len(dashes) < 2:
            return
        last = past[-1]
        dt = stamp - last[0]
        if dt > .2:
            return
        # an accelerating car: look around the last known speed, but widely
        low = max(0.0, self.rough - 3.0)
        got = self.shift(last, dashes, stamp, low * dt, min(low * dt + .34, (self.rough + 3.0) * dt))
        if got is None:
            return
        self.rough += .35 * (got - self.rough)
        value = self.rough
        span = min(.2, .3 / max(self.rough, .5))
        old = min(past, key=lambda h: abs(stamp - h[0] - span))
        if old is not last:
            t = stamp - old[0]
            fine = self.shift(old, dashes, stamp, max(0, self.rough * t - .13), self.rough * t + .13)
            if fine is not None:
                value = fine
        self.pace += .4 * (value - self.pace)
        self.pace_time = stamp

    def shift(self, old, dashes, stamp, low, high):
        """Speed that explains old -> dashes, driven distance between low and high."""
        cfg, rear = self.cfg, self.cfg['rear_w']
        dt = stamp - old[0]
        a = np.array([p for p in old[1] if p[1] < 3.0])
        b = np.array(dashes)
        tries = np.arange(low, high + .003, .005)
        if len(a) < 2 or not len(tries):
            return None
        command, _ = self.applied((stamp + old[0]) / 2 - cfg['delay'])
        k = float(curve_of(cfg, command))
        best = (9.0, 0.0)
        for scale in (.6, 1.0, 1.4):                 # the turn itself is uncertain too
            turn = k * scale * tries
            c, sn = np.cos(turn)[:, None], np.sin(turn)[:, None]
            x = a[:, 0] - (tries * np.sin(turn / 2))[:, None]
            z = a[:, 1] + rear - (tries * np.cos(turn / 2))[:, None]
            x, z = c * x - sn * z, sn * x + c * z - rear
            gap = np.hypot(x[:, :, None] - b[:, 0], z[:, :, None] - b[:, 1]).min(2)
            near = z > .4                            # still inside the picture
            cost = (np.minimum(gap, .2) * near).sum(1) / np.maximum(near.sum(1), 1)
            cost = np.where(near.sum(1) >= 2, cost, 9)
            i = int(np.argmin(cost))
            if cost[i] < best[0]:
                best = (float(cost[i]), float(tries[i]) / dt)
        return best[1] if best[0] < .07 else None

    def ahead_of_time(self, stamp, *clouds):
        """The picture is old when its command reaches the wheels. Move all
        points to where they will be THEN, using the commands already sent."""
        cfg, rear = self.cfg, self.cfg['rear_w']
        x = z = head = 0.0                           # rear axle
        dt = .02
        for u in np.arange(0, cfg['delay'] + REACT, dt):
            command, moving = self.applied(stamp + u)
            if not moving and u == 0:
                return clouds
            ds = self.pace * dt
            turn = float(curve_of(cfg, command)) * ds
            x += ds * math.sin(head + turn / 2)
            z += ds * math.cos(head + turn / 2)
            head += turn
        c, sn = math.cos(head), math.sin(head)
        out = []
        for p in clouds:
            if p is None or not len(p):
                out.append(p)
                continue
            dx, dz = p[:, 0] - x, p[:, 1] + rear - z
            out.append(np.c_[c * dx - sn * dz, sn * dx + c * dz - rear])
        return out

    def control_pace(self, command, stamp):
        """Motor power for the wanted speed. Tight turns slow this car down a
        lot at the same power, so the power follows the measured speed."""
        cfg = self.cfg
        lock = min(1.0, abs(command - cfg['trim']) / 90)
        soon = max(lock, min(1.0, abs(self.later - cfg['trim']) / 90))
        straight = self.info.get('phase') == 'STRAIGHT'
        goal = max(cfg['fast'], cfg['pace'] * 1.2) if straight else cfg['pace'] * (1.0 - BRAKE * soon)
        if self.info.get('dashes', 9) < 3:           # short view: slower
            goal = min(goal, 1.0)
        # The video stutters: we see the road late, so drive calmly until the
        # pictures come regularly again.
        if self.last_picture is not None and stamp - self.last_picture > LATE:
            self.calm_until = stamp + .4
        self.last_picture = stamp
        calm = stamp < self.calm_until
        if calm:
            goal = min(goal, CALM)
        goal = min(goal, .8 + 1.5 * (stamp - self.began))     # soft start
        dt = min(max(stamp - self.power_time, 0), .2) if self.power_time else 0
        self.power_time = stamp
        self.goal = goal
        # power that usually gives this speed (v57 runs: 17 -> 0.4, 19 -> 0.8),
        # then corrected by the measured speed
        start = 16.5 + LOCK_PUSH * lock + PUSH * goal
        _, moving = self.applied(stamp - cfg['delay'])
        if not moving:
            self.extra, self.began = 0.0, stamp
        elif stamp - self.pace_time < .4:
            error = max(-1.0, min(1.0, goal - self.pace))
            if calm or stamp - self.pace_time > .09:     # old speed value: never add power
                error = min(error, 0.0)
                self.extra = min(self.extra, 1.0)
            self.extra += GAS * (1 if error > 0 else 2) * error * dt    # brake faster than speed up
        else:                                        # speed unknown: careful
            likely = max(.2, (self.motor - 16.5 - LOCK_PUSH * lock) / PUSH)     # from the motor power
            self.pace += (likely - self.pace) * min(1, 3 * dt)
            self.rough = self.pace
            self.extra -= max(self.extra, 0) * min(1, 3 * dt)
            start = min(start, 19.0 + LOCK_PUSH * lock * .5)
        self.extra = max(-6.0, min(8.0, self.extra))
        value = start + self.extra + 2.5 * max(-3, min(.5, goal - self.pace))
        if self.pace > .15 or not moving:
            self.stuck = stamp
        if stamp - self.stuck > 1.0:                 # does not move: do not push harder
            value = min(value, 21.0)
        self.motor = max(14.0, min(float(cfg['power_max']), value))

    def step(self, img, stamp):
        """Returns (command or None, state).

        1. OK     follow the DASHED line, as far as it can be seen.
        2. BLACK  no dash known: use the solid black line, stay one lane width
                  from it (that is where the dashed line is) and do not cross it.
        RETURN    standing on the black line in a bend: turn to the inside.
        3. MEMORY nothing seen: keep turning the way the road was bending.
        Dashes and black lines are remembered and moved with the car, because
        they leave the picture in sharp bends."""
        cfg = self.cfg
        rear = cfg['rear_w']
        if self.dash_time is not None:
            dt = min(max(stamp - self.dash_time, 0), .5)
            command, moving = self.applied(stamp - cfg['delay'])
            if not moving:                   # standing: the car may be moved by hand
                self.dashes, self.command = [], None
                self.solid = np.empty((0, 3))
                self.recent.clear()
                self.back = None
                self.reached = stamp
                self.pace = self.rough = 0.0
                self.seen_dashes.clear()
            else:
                ds = self.speed() * dt
                turn = float(curve_of(cfg, command)) * ds
                c, s = math.cos(turn), math.sin(turn)
                for q in list(self.dashes) + list(self.solid):      # rows are views
                    x = q[0] - ds * math.sin(turn / 2)
                    z = q[1] + rear - ds * math.cos(turn / 2)
                    q[0], q[1] = c * x - s * z, s * x + c * z - rear
        self.dash_time = stamp
        dashes, solid = find_paint(self, img)
        self.measure(dashes, stamp)
        for x, z in dashes:
            for q in self.dashes:
                if math.dist(q[:2], (x, z)) < (.2 if z < 2 else .3):
                    q[0], q[1], q[2] = x, z, stamp
                    break
            else:
                self.dashes.append([x, z, stamp])
        # far dashes jump about: use them only from the newest picture
        self.dashes = [q for q in self.dashes if stamp - q[2] < (12 if q[1] < 2 else 1 if q[1] < 3.5 else .01)
                       and q[1] > -rear and math.hypot(q[0], q[1]) < 7.5
                       and not (stamp - q[2] > .6 and self.in_view(q))]
        # black line: what is seen now, plus the part that slid under the picture
        old = self.solid
        if len(old):
            old = old[(stamp - old[:, 2] < 4) & (old[:, 1] < .7) & (old[:, 1] > -.5)]
        self.solid = np.vstack([old, np.c_[solid, np.full(len(solid), stamp)]])
        if len(self.solid):
            cell = np.round(self.solid[:, :2] / .08).astype(int)
            self.solid = self.solid[np.unique(cell, axis=0, return_index=True)[1]]
        black = self.solid[:, :2]
        ahead = chain_of([q[:2] for q in self.dashes], rear)
        if ahead and blocked(ahead, black):
            # these dots are behind a black line (another part of the track)
            if stamp - self.reached < 5 and len(solid):
                ahead = []
        elif ahead:
            self.reached = stamp
        # Over the black line in a bend: the road is on the INSIDE of the bend.
        # Keep turning that way until the dashed line is reachable again.
        bend = sum(self.recent) / max(1, len(self.recent))
        body = black[(np.abs(black[:, 0]) < .22) & (black[:, 1] < .15) & (black[:, 1] > -rear)]
        if ahead:
            self.back = None
        elif self.back is None and len(body) >= 3 and abs(bend) > 25:
            self.back = (stamp, 1 if bend > 0 else -1)
        elif self.back is not None and stamp - self.back[0] > 9:
            self.back = None
        last = self.command if self.command is not None else cfg['trim']
        path = np.array(ahead) if len(ahead) >= 2 else None
        if ahead:
            if path is None:
                path = np.array([(0.0, 0.0), ahead[0]])
            path, near = self.ahead_of_time(stamp, path, black)
            keep = np.nonzero(path[:, 1] > -rear)[0]          # already driven past
            path = path[keep[0]:] if len(keep) and len(path) - keep[0] >= 2 else path[-2:]
            close = path[np.r_[True, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1)) < 3.6]]
            command, route, later = plan(cfg, close if len(close) > 1 else path[:2], near, last)
            state = 'OK'
        elif self.command is not None and self.back is not None:
            command = cfg['max_right'] if self.back[1] > 0 else -cfg['max_left']
            state, route = 'RETURN', np.linspace((0, 0), (0, 1.0), 12)
        elif self.command is not None and len(solid) and solid[:, 1].min() < 2.5:
            command, route, later = plan(cfg, None, self.ahead_of_time(stamp, black)[0], last)
            state = 'BLACK'
        elif self.command is not None:
            # search: keep turning the way the road was bending
            command = ((cfg['max_right'] if bend > 0 else -cfg['max_left']) if abs(bend) > 10
                       else self.command)
            state, route = 'MEMORY', np.linspace((0, 0), (0, 1.0), 12)
        else:
            self.info = {'why': 'no dashed line in view'}
            self.memory.path = None
            return None, 'HOLD'
        if state != 'MEMORY':
            self.recent.append(command - cfg['trim'])
        self.later = later if state in ('OK', 'BLACK') else command
        self.command, self.command_time = command, stamp
        self.memory.path = route                               # for the obstacle check
        turning = (abs(command - cfg['trim']) >= 12 or state != 'OK'
                   or any(abs(q[0]) > .35 for q in ahead if q[1] < SEE))   # bend ahead
        self.info = dict(phase='CURVE' if turning else 'STRAIGHT', target=route[-1],
                         dashes=len(ahead), k_near=0.0, k_far=0.0, error=0.0, saturated=command in (cfg['max_right'], -cfg['max_left']),
                         lines=f'DASHES {len(ahead)} BLACK {len(solid)}', quality=1.0)
        self.control_pace(command, stamp)
        self.info['lines'] += f' PACE {self.pace:.2f}/{self.goal:.2f} MOTOR {self.motor:.1f}'
        return command, state

    def lane_step(self, img, stamp):
        """Returns (command or None, state). state: OK / MEMORY / HOLD / LOST.

        A sharp bend is longer than what the camera can follow: the near lines
        leave the picture. After a second of hard turning, only a CLEAR view
        of both lines may ease or reverse the wheel. Until then the turn is
        held, while road paint is visible, for at most COAST seconds.
        """
        command, state = self.track(img, stamp)
        trim = self.cfg['trim']
        hard = command is not None and state == 'OK' and abs(command - trim) >= 35
        if self.turn is None:
            if not hard:
                self.turning = None
            else:
                side = math.copysign(1, command - trim)
                if self.turning is None or self.turning[1] != side:
                    self.turning = (stamp, side)
                if stamp - self.turning[0] >= 1.0:
                    self.turn = (stamp, command)
            return command, state
        since, held = self.turn
        side = math.copysign(1, held - trim)
        clear = (state == 'OK' and self.memory.boundaries == 'BOTH'
                 and self.memory.quality >= .7)
        if command is not None and clear:
            self.turn = (stamp, command) if (command - trim) * side >= 35 else None
            self.turning = None
            return command, state
        if hard and (command - trim) * side >= (held - trim) * side:
            self.turn = (stamp, command)
            return command, state
        if stamp - since > COAST or not self.paint_visible(img):
            return None, 'HOLD'              # turn not confirmed: stand still
        if stamp - since > .6 and self.memory.path is not None:
            self.memory.reset()              # stale memory: search the road again
        self.command, self.command_time = held, stamp
        self.info = dict(phase='CURVE', k_near=0.0, k_far=0.0, error=0.0,
                         saturated=True, lines='HOLDING TURN', quality=0.0,
                         target=np.array([0.0, 1.0]))
        return held, 'MEMORY'

    def paint_visible(self, img):
        tracer = self.memory.tracer
        tracer.prepare(img)
        return any(int(((field > .5) & self.cam.visible).sum()) >= 60
                   for field in tracer.live.values())

    def track(self, img, stamp):
        self.propagate(stamp)
        seen = self.memory.update(img)
        if seen:
            self.last_seen, self.blind = stamp, 0.0
        if self.memory.path is None or self.last_seen is None:
            self.info = {'why': self.memory.boundaries or 'no lane'}
            return None, 'LOST'
        age = stamp - self.last_seen
        if age > 2.0:
            self.reset()
            return None, 'LOST'
        error = self.memory.pose_error()
        lo, hi = self.corridor()
        if not lo - .35 < error < hi + .35:
            self.info = {'why': f'off lane {-error:+.2f}W'}
            return None, 'LOST'
        if not seen and (age > .45 or self.blind > .25):
            self.info = {'why': f'no lines for {age:.2f}s'}
            return None, 'HOLD'              # stop and wait; never drive blind
        if self.kinked():
            self.info = {'why': 'implausible lane shape'}
            return None, 'HOLD'
        command = self.steer(stamp)
        if command is None:
            return None, 'HOLD'
        return command, 'OK' if seen else 'MEMORY'

    def kinked(self):
        """True if the path near the car bends more than any real part of the track."""
        path = smooth(self.memory.path, step=.08, window=9)
        if len(path) < 8:
            return False
        k = curvature(path, span=7)
        i = int(np.argmin(np.linalg.norm(path - (0, .4), axis=1)))
        return float(np.abs(k[max(0, i - 8):i + 14]).max()) > 1.5

    def corridor(self):
        """How far (lane widths, + = right) the car may be from its lane centre."""
        left, right = self.memory.tracer.kinds
        return (-1.2 if left == 'dash' else -.25), (1.2 if right == 'dash' else .25)

    def steer(self, stamp):
        cfg, mem = self.cfg, self.memory
        rear = cfg['rear_w']
        # Latency: predict where the car will be when this command takes effect.
        ahead = LaneMemory.__new__(LaneMemory)
        ahead.path = mem.path.copy()
        _, moving = self.applied(stamp + cfg['delay'] - .01)
        if moving:
            for i in range(int(round(cfg['delay'] / .025))):
                command, _ = self.applied(stamp + i * .025)
                ds = cfg['speed'] * .025
                ahead.move(ds, cfg['gain'] * (command - cfg['trim']) * ds, rear)
        path = smooth(ahead.path, step=.08, window=9)
        if len(path) < 6:
            return None
        k = curvature(path, span=7)
        # How much road is known in front of the car.
        start = int(np.argmin(np.linalg.norm(path - (0, -rear / 2), axis=1)))
        if (len(path) - start) * .08 < .8:
            return None
        here = int(np.argmin(np.linalg.norm(path - (0, .4), axis=1)))
        k_near = float(np.median(k[here:here + 10]))
        window = k[here:here + 34]
        curved = np.flatnonzero(np.abs(window) > .3)
        self.far.append(float(np.median(window[curved[0]:curved[0] + 12])) if len(curved) else 0.0)
        k_far = float(np.median(self.far))

        # Model predictive steering: try two-stage commands, keep the best.
        levels = np.linspace(-45, 45, 31)
        c1, c2 = [a.ravel() for a in np.meshgrid(levels, levels, indexing='ij')]
        k1 = cfg['gain'] * (c1 - cfg['trim'])
        k2 = cfg['gain'] * (c2 - cfg['trim'])
        step = .16
        x = np.zeros_like(k1)
        z = np.full_like(k1, -rear)
        head = np.zeros_like(k1)
        xs, zs = [], []
        for i in range(12):
            turn = (k1 if i < 4 else k2) * step
            x = x + step * np.sin(head + turn / 2)
            z = z + step * np.cos(head + turn / 2)
            head = head + turn
            xs.append(np.stack([x, x + rear * np.sin(head)]))     # rear, front
            zs.append(np.stack([z, z + rear * np.cos(head)]))
        points = np.stack([np.stack(xs, -1), np.stack(zs, -1)], -1)   # axle, roll, t, xy
        d = np.gradient(path, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        normal = np.c_[d[:, 1], -d[:, 0]]
        flat = points.reshape(-1, 2).astype(np.float32)
        p32 = path.astype(np.float32)
        dist2 = ((flat ** 2).sum(1)[:, None] + (p32 ** 2).sum(1)[None]
                 - 2 * flat @ p32.T)
        nearest = dist2.argmin(1)
        error = ((flat - p32[nearest]) * normal[nearest]).sum(1).reshape(points.shape[:-1])
        known = (nearest < len(path) - 1).reshape(points.shape[:-1])   # beyond the end = unknown
        nearest = nearest.reshape(points.shape[:-1])
        # The road: the car may cross the DASHED line, never a solid one.
        lo, hi = self.corridor()
        if abs(k_near) > .3:
            want = 0.0
        elif abs(k_far) > .3:
            want = min(max(-WIDE * math.copysign(1, k_far), lo), hi)
        else:
            want = 0.0
        cost = ((error - want) ** 2
                + 20 * np.maximum(lo - error, 0) ** 2
                + 20 * np.maximum(error - hi, 0) ** 2)
        cost = (cost * known * np.linspace(1, .6, 12)).sum((0, 2))
        previous = self.command if self.command is not None else cfg['trim']
        cost = cost + .00002 * (c1 - previous) ** 2 + .000003 * (c2 - c1) ** 2 + .000002 * (c1 - cfg["trim"]) ** 2
        best = int(np.argmin(cost))
        command = int(round(c1[best]))
        # Inside a curve never steer the other way unless close to the inner edge.
        side = math.copysign(1, k_near)
        if abs(k_near) > .35 and mem.pose_error() * side < (hi if side > 0 else -lo) - .05:
            t0 = int(round(cfg['trim']))
            command = max(command, t0) if side > 0 else min(command, t0)
        trim = int(round(cfg['trim']))
        # Sharp bend: this car can only just make it, so keep the wheel at full
        # lock unless it is getting close to the inner edge of the road.
        if abs(k_near) > .45:
            side = math.copysign(1, k_near)
            edge = hi if side > 0 else -lo
            if mem.pose_error() * side < edge - .35:
                command = int(45 * side)
        # Do not turn in early: while the road at the car is still nearly
        # straight, turn towards the coming bend only as much as it asks for.
        if abs(k_near) < .3 < abs(k_far):
            side = math.copysign(1, k_far)
            turning = self.command is not None and (self.command - trim) * side >= 35
            if not turning and mem.pose_error() * side < .25:
                cap = max(k_near * side - .15, 0) / cfg['gain']
                if (command - trim) * side > cap:
                    command = int(round(trim + side * cap))
        # Swinging out before a bend is a gentle move, never a hard turn away.
        if abs(k_near) < .3 < abs(k_far):
            side = math.copysign(1, k_far)
            if (command - trim) * side < -12:
                command = int(round(trim - side * 12))
        # One weak reading must not release a hard turn: unless both lines are
        # clearly seen, the wheel may only unwind gradually.
        trim = int(round(cfg['trim']))
        clear = mem.boundaries == 'BOTH' and mem.quality >= .7
        if self.command is not None and not clear and abs(self.command - trim) >= 15:
            side = math.copysign(1, self.command - trim)
            dt = min(max(stamp - self.command_time, 0), .15)
            floor = abs(self.command - trim) - UNWIND * dt
            if (command - trim) * side < floor:
                command = int(round(trim + side * floor))
        self.command, self.command_time = command, stamp
        phase = ('CURVE' if abs(k_near) > .3 else
                 'APPROACH' if abs(k_far) > .3 else 'STRAIGHT')
        target = points[1, best, 6]
        self.info = dict(phase=phase, k_near=k_near, k_far=k_far, target=target,
                         error=mem.pose_error(), saturated=abs(command) >= 45,
                         lines=mem.boundaries, quality=mem.quality,
                         board=(f'{mem.tracer.kinds[0]}|{mem.tracer.kinds[1]} '
                                f'width x{mem.tracer.width:.2f}'
                                + (' light lines' if mem.tracer.light else '')))
        return command

    def power(self):
        """May be a fraction: the sender mixes the two nearest whole powers."""
        return self.motor

    def describe(self):
        i = self.info
        if 'phase' not in i:
            return i.get('why', '')
        return (f"{i['phase']} {i['lines']} q={i['quality']:.2f} "
                f"off={-i['error']:+.2f}W k={i['k_near']:+.2f}/{i['k_far']:+.2f} "
                + ('FULL-LOCK ' if i['saturated'] else '') + f"[{i.get('board', '')}]")

    def draw(self, img, state, command):
        out = img.copy()
        points = [q[:2] for q in self.dashes if q[2] == self.dash_time and q[1] > 0]
        if points:
            for u, v in self.cam.to_image(np.array(points)).astype(int):
                cv.circle(out, (int(u), int(v)), 6, (0, 235, 255), -1, cv.LINE_AA)
        cv.rectangle(out, (0, 0), (799, 66), (30, 24, 20), -1)
        color = (100, 240, 130) if state == 'OK' else (0, 190, 255) if state == 'MEMORY' else (90, 90, 255)
        text = 'STEER --'
        if command is not None:
            value = command - self.cfg['trim']
            side = 'RIGHT' if value > 2 else 'LEFT' if value < -2 else 'STRAIGHT'
            full = self.cfg['max_right'] - self.cfg['trim'] if value > 0 else self.cfg['max_left'] + self.cfg['trim']
            text = f'STEER {side} {min(100, abs(value) / full * 100):.0f}%'
        cv.putText(out, f'{state}  {text}', (12, 27), 0, .75, color, 2, cv.LINE_AA)
        cv.putText(out, f"{'dashed line lost: guided by black line' if state in ('BLACK', 'RETURN') else 'following dashed line'}: {len(points)} dashes   speed {self.pace:.2f} (wanted {self.goal:.2f})   power {self.motor:.1f}",
                   (12, 55), 0, .55, (255, 255, 255), 1, cv.LINE_AA)
        return out


# ---------------------------------------------------------------- safety
def detect_red(frame):
    # A bright red marker in the lower viewing area stops the car.
    h, s, v = cv.split(cv.cvtColor(frame[255:], cv.COLOR_BGR2HSV))
    mask = (((h <= 10) | (h >= 170)) & (s >= 110) & (v >= 65)).astype(np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, l = cv.boundingRect(c)
        if cv.contourArea(c) >= 130 and min(w, l) >= 8 and y + l >= 43:
            return x, y + 255, w, l


def dark_boxes(img):
    # Thick dark patches near the road, excluding thin lane markings.
    g = cv.cvtColor(img[245:], cv.COLOR_BGR2GRAY)
    threshold = min(95, .52 * np.percentile(g[::5, ::5], 75))
    m = cv.morphologyEx((g < threshold).astype(np.uint8), cv.MORPH_OPEN, np.ones((38, 39), np.uint8))
    for c in cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv.boundingRect(c)
        if y + h >= 65 and x < 650 and x + w > 150 and (x > 4 and x + w < 796 or y + h > 120) and h >= 37 and w >= 39:
            # lower edge of the patch itself, not of the box around it
            part = m[y:y + h, x:x + w] > 0
            columns = np.linspace(0, w - 1, 25).astype(int)
            columns = columns[part[:, columns].any(0)]
            low = h - 1 - part[::-1, columns].argmax(0)
            yield np.c_[columns + x, low + y + 245]


def behind_line(road, spot, solid):
    """Is there a solid black line between this place on the road and the spot?"""
    if not len(solid):
        return False
    way = np.linspace(road, spot, 20)
    return bool((np.linalg.norm(way[:, None] - solid[None], axis=2).min(1) < .07).any())


def hazard(pilot, img):
    """Red marker, or a dark obstacle close to the planned path."""
    path = pilot.memory.path
    red = detect_red(img)
    if red:
        x, y, w, h = red
        spot = pilot.cam.to_ground([(x + w / 2, min(y + h, 449))])[0]
        # red things on the other side of the black line are not on the road
        if path is None or not behind_line(np.array([0.0, .2]), spot, pilot.solid[:, :2]):
            return 'RED MARKER'
    for edge in dark_boxes(img):
        if path is None:
            return 'DARK PATCH'
        base = pilot.cam.to_ground(edge)
        base = base[(base[:, 1] > 0) & (base[:, 1] < 2.5)]
        near = path[(path[:, 1] > 0) & (path[:, 1] < 2.8)]
        if len(base) and len(near):
            gap = np.linalg.norm(base[:, None] - near[None], axis=2)
            i, j = np.unravel_index(int(np.argmin(gap)), gap.shape)
            # a dark floor or furniture behind the black line is not on the road
            if gap[i, j] < .55 and not behind_line(near[j], base[i], pilot.solid[:, :2]):
                return 'DARK PATCH'
    return ''


BLACK = .25          # a near dash must be this dark compared with the floor around it


def find_paint(pilot, img):
    """Returns (dashes, solid): dash centres and points of the solid black lines,
    both in ground coordinates. Works in the picture itself, so thin far marks
    are not lost the way they are in the resampled top view."""
    cam = pilot.cam
    mask = line_mask(img)
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    n, lab, stats, _ = cv.connectedComponentsWithStats(mask[250:], 8)
    stats[:, 1] += 250
    lab = np.vstack([np.zeros((250, 800), lab.dtype), lab])
    dashes, solid, sure = [], [], []
    white = float(np.percentile(gray[270::6, ::6], 70))       # brightness of the board
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if y + h < 266 or w < 5:
            continue
        x0, y0, x1, y1 = max(x - 12, 0), max(y - 12, 0), min(x + w + 12, 800), min(y + h + 12, 450)
        part = lab[y0:y1, x0:x1] == i
        mark = part.astype(np.uint8)
        ring = ((cv.dilate(mark, np.ones((9, 17), np.uint8)) > 0)
                & (cv.dilate(mark, np.ones((5, 5), np.uint8)) == 0)
                & (mask[y0:y1, x0:x1] == 0))
        if ring.sum() < 20:
            continue
        patch = gray[y0:y1, x0:x1]
        around = patch[ring]
        around = np.sort(around)
        q = len(around) // 4
        floor = max(float(around[2 * q]), 1.0)
        ink = patch[part]
        core = float(np.partition(ink, len(ink) // 4)[len(ink) // 4]) / floor
        rough = (float(around[3 * q]) - float(around[q])) / floor
        warm = float(img[y0:y1, x0:x1, 2][ring].mean() - img[y0:y1, x0:x1, 0][ring].mean()) / floor
        thick = area / max(w, h)
        long = max(w, h) > 150
        # Dashes keep a clean bar shape. Patches of carpet or floor do not.
        bar = False
        if not long:
            hull = cv.contourArea(cv.convexHull(cv.findNonZero(mark)))
            bar = area > .85 * hull
        # Grey because the car is fast and the picture is blurred
        blurred = (thick > 6 and core < .52 and rough < .22 and warm < .06 and floor > .7 * white
                   and (long or bar and min(w, h) >= 8))
        # Grey because it is thin and far away: only on the smooth white board.
        # Yellow room light also makes the board yellowish, so then the mark must
        # be a clean bar on a bright floor.
        far = (core < FAINT and rough < ROUGH
               and (warm < .09 or warm < .3 and bar and rough < .05 and floor > .9 * white))
        if not (core < .15 or core < BLACK and (thick > 6 or long) or far or blurred):
            continue
        ys, xs = np.nonzero(part)
        low = ys + y0 >= 262
        if not low.any():
            continue
        ys, xs = ys[low], xs[low]
        pts = cam.to_ground(np.c_[xs + x0, ys + y0].astype(float))
        size = math.hypot(*(np.ptp(pts, axis=0)))
        if size < .95:
            cx, cz = pts.mean(0) if thick > 6 else cam.to_ground([(xs.mean() + x0, ys.mean() + y0)])[0]
            if .3 < cz < FAR and abs(cx) < 4.5 and size > .08:
                dashes.append((float(cx), float(cz)))
                if (cz < 1.6 and thick > 9 and size > .18 and bar and x > 2 and x + w < 798 and y + h < 448):
                    sure.append(dashes[-1])          # large and clear: counts alone
        elif size > 1.0 and thick < 6 + .3 * (y + h / 2 - 262):      # not furniture
            pts = pts[(pts[:, 1] < 4.2) & (np.abs(pts[:, 0]) < 2.9)]
            if len(pts):
                solid.append(np.unique(np.round(pts / .08).astype(int), axis=0) * .08)
    old = [q[:2] for q in pilot.dashes]
    # a dash counts next to another one, or where one was already known
    good = [p for p in dashes if any(.12 < math.dist(p, q) < .85 for q in dashes)
            or p in sure or any(math.dist(p, q) < .25 for q in old)]
    return good, (np.vstack(solid) if solid else np.empty((0, 2)))


FAR, FAINT, ROUGH = 6.5, .55, .08
DS = .15             # step of the planned drive, lane widths
SEE = 2.4            # a bend inside this distance ends the straight
BRAKE = .45          # part of the speed taken away for the tightest bend
LATE = .11           # seconds between pictures that count as a stutter (normal: .05)
CALM = 1.1           # speed while the video stutters
LOCK_PUSH = 2.2      # extra motor power with the wheels fully turned
PUSH = 2.6           # motor power for each wanted 1 W/s
GAS = 2.0            # motor power per second for each missing 1 W/s
WIDER = 0.           # lane widths to the outside before a bend
NEAR = 0.5           # price of leaving the dashed line a little
JUMP = 1e-4          # cost of changing the steering, per command unit


def find_dashes(pilot, img):
    return find_paint(pilot, img)[0]


def chain_of(points, rear):
    """The dashed line in front of the car: start at the nearest dash and keep
    stepping to the next one. Anything not connected to it is ignored."""
    front = [p for p in points if p[1] > -.2 and abs(math.atan2(p[0], p[1] + rear)) < 1.3]
    if not front:
        return []
    chain = [min(front, key=lambda p: math.hypot(p[0], p[1]))]
    heading = np.array([0.0, 1.0])
    rest = [p for p in points if p != chain[0]]
    while rest:
        last = np.array(chain[-1])
        near = []
        for p in rest:
            d = np.array(p) - last
            dist = float(np.linalg.norm(d))
            if dist < .9 and d @ heading > (.35 * dist if len(chain) > 1 else 0):
                near.append((dist, p))
        if not near:
            break
        dist, nxt = min(near)
        if dist > .08:                               # same dash seen twice: keep heading
            heading = (np.array(nxt) - last) / dist
            chain.append(nxt)
        rest.remove(nxt)
    return chain


def blocked(chain, solid):
    """Is there a solid black line between the car and the start of the chain?"""
    if not len(solid):
        return False
    way = np.linspace((0, .1), chain[0], 25)[:-3]
    return bool((np.linalg.norm(way[:, None] - solid[None], axis=2).min(1) < .07).any())


def plan(cfg, path, solid, last):
    """Best steering for what is ahead, using what this car can really do.

    Tries many drives (one steering, then another), each inside the real
    left/right limits, and scores them on the whole visible road. So a wide
    turning car starts to turn before the bend and not inside it.
    path: dashed line points, or None = keep one lane width from the solid line."""
    rear = cfg['rear_w']
    c = np.linspace(-cfg['max_left'], cfg['max_right'], 17)
    length = 3.0
    if path is not None:
        length = min(4.5, np.linalg.norm(np.diff(path, axis=0), axis=1).sum() + np.linalg.norm(path[0]) + .3)
    c1, c2, sw = [g.ravel() for g in np.meshgrid(c, c, (.4, .9, 1.6), indexing='ij')]
    s = np.arange(DS / 2, length + DS, DS)
    k1, k2 = curve_of(cfg, c1), curve_of(cfg, c2)
    k = np.where(s[None] < sw[:, None], k1[:, None], k2[:, None])
    head = np.cumsum(k * DS, axis=1)
    x = np.cumsum(np.sin(head - k * DS / 2) * DS, axis=1) + rear * np.sin(head)
    z = np.cumsum(np.cos(head - k * DS / 2) * DS, axis=1) + rear * np.cos(head) - rear
    x, z = x.astype(np.float32), z.astype(np.float32)
    cost = JUMP * (1 if path is not None else 8) * np.abs(c1 - last) + 2e-5 * np.abs(c2 - c1)      # no needless flipping
    if path is not None:
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        at = np.arange(0, seg[-1] + 1e-6, .25)
        ref = np.c_[np.interp(at, seg, path[:, 0]), np.interp(at, seg, path[:, 1])].astype(np.float32)
        # A bend is coming: go to its OUTSIDE first (never as far as the black
        # line), because this car needs the whole road to get around.
        if len(ref) > 4:
            step = np.gradient(ref, axis=0)
            way = np.unwrap(np.arctan2(step[:, 0], step[:, 1]))
            way = way - way[0]
            total = float(way[-1])
            if abs(total) > .5:
                share = np.clip(1 - np.abs(way) / (.5 * abs(total)), 0, 1)
                normal = np.c_[step[:, 1], -step[:, 0]] / np.maximum(np.linalg.norm(step, axis=1), 1e-6)[:, None]
                ref = ref - normal * (math.copysign(WIDER, total) * share)[:, None]
        d2 = (x[:, :, None] - ref[:, 0]) ** 2 + (z[:, :, None] - ref[:, 1]) ** 2
        off = np.sqrt(d2.min(1))
        # near the dashed line all is well; close to the black line is expensive.
        # This lets the car enter a bend from the outside and use the lane width.
        cost = cost + (NEAR * off ** 2 + 6 * np.maximum(0, off - .55) ** 2).mean(1)
    if len(solid):
        free = np.full((90, 120), 255, np.uint8)     # 5 cm cells of a lane width
        i, j = ((solid[:, 0] + 3) * 20).astype(int), ((solid[:, 1] + .5) * 20).astype(int)
        ok = (i >= 0) & (i < 120) & (j >= 0) & (j < 90)
        free[j[ok], i[ok]] = 0
        if ok.any():
            gap = cv.distanceTransform(free, cv.DIST_L2, 5) / 20
            i = np.clip(((x + 3) * 20).astype(int), 0, 119)
            j = np.clip(((z + .5) * 20).astype(int), 0, 89)
            near = gap[j, i]
            cost = cost + 2.0 * np.maximum(0, .35 - near).mean(1)
            if path is None:
                cost = cost + (np.minimum(np.abs(near - 1.0), 1.0) ** 2).mean(1)
    best = int(np.argmin(cost))
    return int(round(c1[best])), np.c_[x[best], z[best]], float(c2[best])


def neutral_drive(angle):
    if not isinstance(angle, int) or abs(angle) > 110:
        raise ValueError('Invalid angle')
    b = bytearray.fromhex('ca47d500000000006680808000008099')
    b[9] = 128 + angle
    b[14] = b[9] ^ b[10] ^ b[11]
    return bytes(b)


def drive_packet(angle, power):
    b = bytearray(neutral_drive(angle))
    b[10] = 128 + max(0, min(45, int(power)))
    b[14] = b[9] ^ b[10] ^ b[11]
    return bytes(b)


def send_stop(sock):
    errors = 0
    for _ in range(16):
        try:
            sock.sendto(neutral_drive(0), CAR)
        except OSError:
            errors += 1
        time.sleep(.05)
    return errors


def stream(stop, latest):
    epoch = 0
    while not stop.is_set():
        cap = None
        try:
            cap = cv.VideoCapture(URL, cv.CAP_FFMPEG, [cv.CAP_PROP_OPEN_TIMEOUT_MSEC, 4500,
                                  cv.CAP_PROP_READ_TIMEOUT_MSEC, 1800, cv.CAP_PROP_N_THREADS, 1])
            epoch += 1
            while cap.isOpened() and not stop.is_set():
                ok, img = cap.read()
                if not ok or img is None:
                    break
                latest.append((epoch, time.monotonic(), img))
        except cv.error as e:
            print('Video error', e)
        finally:
            if cap is not None:
                cap.release()
            latest.clear()
        if not stop.is_set():
            print('Retrying camera...')
            stop.wait(.6)


def run_test(sock, readings, cancel, report, log, seconds, pilot):
    """Sender thread. reading = (epoch, stamp, command, state, fatal, power)."""
    drive = round(seconds / STEP)
    sent = 0
    why = 'complete'
    angle = readings[-1][2]
    epoch = readings[-1][0]
    held_since = None
    carry = 0.0
    start = monotonic()
    try:
        for i in range(PRE + drive):
            due = start + i * STEP
            cancel.wait(max(0, due - monotonic()))
            try:
                e, stamp, command, state, fatal, power = readings[-1]
            except IndexError:
                why = 'video gap'
                break
            if fatal or cancel.is_set():
                why = fatal or 'cancelled'
                break
            now = monotonic()
            if e != epoch or now - stamp > AGE:
                why = 'video gap'
                break
            if now - due > .15:
                why = 'scheduler stall'
                break
            if command is None:
                # SEARCH: lines not seen. Keep driving with the wheel where it
                # is until a line shows up again (SPACE and the timer stop it).
                power = pilot.cfg['power_curve']
            else:
                angle += max(-SLEW, min(SLEW, command - angle))
            if now - stamp > .25:            # old picture: slow until a new one comes
                power = min(power, 17)
            elif now - stamp > .17:
                power = min(power, 19)
            carry += power
            power = int(carry)               # 17.5 is sent as 17, 18, 17, 18 ...
            carry -= power
            if i < PRE:
                power, carry = 0, 0.0
            sock.sendto(drive_packet(angle, power), CAR)
            pilot.record(now, angle, power > 0)
            log.append(f'{now:.4f} TX steer={angle} power={power} age_ms={1000 * (now - stamp):.0f}')
            sent += int(power > 0)
    except OSError:
        why = 'send error'
    except Exception as exc:                  # any bug must still stop the car
        why = f'error {exc!r}'
    finally:
        log.append(f'{monotonic():.4f} NEUTRAL {why}')
        errors = send_stop(sock)
        msg = f'Drive sent {sent * STEP:.1f}s of {seconds}s | {why} | stop errors {errors}'
        print(msg, flush=True)
        report.append(msg)


def live(cfg, trial, seconds):
    title = 'V40 | SPACE / Q = STOP'
    latest, readings = deque(maxlen=1), deque(maxlen=1)
    stop, cancel = Event(), Event()
    reader = Thread(target=stream, args=(stop, latest), daemon=True)
    pilot = Pilot(cfg)
    report, log, frames = [], [], []
    steady = deque(maxlen=8)
    job = sock = None
    last = epoch = changed = 0
    previous = None
    command, state, problem = None, 'LOST', 'video gap'
    display = np.zeros((450, 800, 3), np.uint8)
    out = ROOT / time.strftime('v40_%Y%m%d_%H%M%S')
    if not CALIB.exists():
        print('WARNING: no calib_v40.json - using estimates from old recordings.')
    cv.namedWindow(title, cv.WINDOW_NORMAL)
    cv.resizeWindow(title, 960, 540)
    reader.start()
    try:
        while True:
            try:
                e, ts, raw = latest[-1]
            except IndexError:
                e, ts, raw = 0, 0, None
            if raw is None or monotonic() - ts > AGE:
                steady.clear()
                problem = 'video gap'
                if job:
                    cancel.set()
                else:
                    pilot.reset()
                    readings.clear()
                display = np.zeros((450, 800, 3), np.uint8)
                cv.putText(display, 'STOP - waiting for video', (20, 40), 0, .8, (80, 80, 255), 2)
            elif ts != last:
                if epoch and (e != epoch or ts - last > AGE):
                    steady.clear()
                    if job:
                        cancel.set()
                    else:
                        pilot.reset()
                    previous = None
                last, epoch = ts, e
                small = cv.resize(raw, (800, 450), interpolation=cv.INTER_AREA)
                sample = small[245::4, ::4].copy()
                if previous is None or not np.array_equal(previous, sample):
                    changed = ts
                previous = sample
                frozen = ts - changed >= AGE
                command, state = pilot.step(small, ts)
                if state == 'LOST' and not job:
                    pilot.reset()            # standing still: search again
                problem = 'frozen' if frozen else hazard(pilot, small)
                if job and problem == 'DARK PATCH' and command is None:
                    problem = ''             # searching: the room is not an obstacle
                if problem:
                    command = None
                power = pilot.power() if command is not None else 0
                if state == 'MEMORY':
                    power = min(power, cfg['power_curve'] + 1.0)
                readings.append((e, ts, command, state, problem, power))
                steady.append(command if state == 'OK' else None)
                display = pilot.draw(small, state, command)
                if job and not report:
                    log.append(f'{ts:.4f} FRAME {state} {problem} steer={command} {pilot.describe()}')
                    if len(frames) < 2000:
                        ok, jpg = cv.imencode('.jpg', small, [cv.IMWRITE_JPEG_QUALITY, 85])
                        if ok:
                            frames.append((ts, jpg))
            ready = (len(steady) == 8 and None not in steady and not problem
                     and max(steady) - min(steady) <= 25 and monotonic() - last <= AGE)
            message = problem or ('READY - press 1' if ready and trial else
                                  'READY (preview only)' if ready else 'WAIT')
            if job:
                message = report[0] if report else 'RUNNING - SPACE to stop'
            shown = display.copy()
            cv.rectangle(shown, (0, 416), (799, 449), (20, 20, 20), -1)
            cv.putText(shown, message, (12, 440), 0, .65, (255, 255, 255), 2, cv.LINE_AA)
            cv.imshow(title, shown)
            key = cv.waitKey(3) & 255
            if key in (27, 32, 81, 113) or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                if job and not report:
                    log.append(f'{monotonic():.4f} USER STOP')
                break
            if report:
                break
            if key == ord('1') and ready and trial and not job:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.settimeout(.03)
                log.append(f'{monotonic():.4f} START cfg={json.dumps(cfg)}')
                job = Thread(target=run_test, args=(sock, readings, cancel, report, log, seconds, pilot))
                job.start()
    finally:
        cancel.set()
        stop.set()
        if job:
            job.join()
        if sock:
            sock.close()
        cv.destroyAllWindows()
        if job:
            stamps = [f'{ts:.4f} video_frame={i}' for i, (ts, _) in enumerate(frames)]
            out.with_suffix('.txt').write_text('\n'.join(report + sorted(log + stamps)), encoding='utf8')
            print('Log:', out.with_suffix('.txt'))
            if len(frames) > 1:
                fps = (len(frames) - 1) / max(.01, frames[-1][0] - frames[0][0])
                writer = cv.VideoWriter(str(out.with_suffix('.mp4')), cv.VideoWriter_fourcc(*'mp4v'),
                                        max(1, min(60, fps)), (800, 450))
                for _, jpg in frames:
                    writer.write(cv.imdecode(jpg, cv.IMREAD_COLOR))
                writer.release()
                print('Video:', out.with_suffix('.mp4'))
        reader.join(5)


# ---------------------------------------------------------------- offline
def read_log(path):
    stamps, sent = {}, []
    for line in Path(path).read_text(encoding='utf8', errors='replace').splitlines():
        m = re.match(r'([\d.]+) video_frame=(\d+)', line)
        if m:
            stamps[int(m[2])] = float(m[1])
        m = re.match(r'([\d.]+) TX steer=(-?\d+) power=(\d+)', line)
        if m:
            sent.append((float(m[1]), int(m[2]), int(m[3]) > 0))
    return stamps, sent


def replay(cfg, video, logfile, output, show):
    """Perception and decisions only. Commands here do NOT move anything."""
    cap = cv.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f'Cannot open {video}')
    fps = cap.get(cv.CAP_PROP_FPS) or 15
    stamps, sent = read_log(logfile) if logfile else ({}, [])
    if logfile and not stamps:
        raise SystemExit('Log has no video_frame timestamps')
    pilot = Pilot(cfg)
    output = Path(output or Path(video).stem + '_v40.mp4')
    writer = cv.VideoWriter(str(output), cv.VideoWriter_fourcc(*'mp4v'), fps, (800, 450))
    rows = ['frame,time,state,hazard,steer,recorded_steer,offset_W_plus_left,k_near,k_far,lines,ms']
    counts, times, index, next_tx = {}, [], 0, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        img = cv.resize(img, (800, 450))
        stamp = stamps.get(index, index / fps)
        while next_tx < len(sent) and sent[next_tx][0] <= stamp:
            pilot.record(*sent[next_tx])          # motion that really happened
            next_tx += 1
        begin = time.perf_counter()
        command, state = pilot.step(img, stamp)
        problem = hazard(pilot, img)
        ms = 1000 * (time.perf_counter() - begin)
        times.append(ms)
        counts[state] = counts.get(state, 0) + 1
        recorded = sent[next_tx - 1][1] if next_tx else ''
        i = pilot.info
        rows.append(f"{index},{stamp:.3f},{state},{problem},{'' if command is None else command},"
                    f"{recorded},{-i.get('error', 0):.3f},{i.get('k_near', 0):.2f},"
                    f"{i.get('k_far', 0):.2f},{i.get('lines', '')},{ms:.1f}")
        view = pilot.draw(img, state, command)
        cv.putText(view, f'OFFLINE frame {index} recorded={recorded} {problem}', (12, 440), 0, .65,
                   (0, 0, 255), 2, cv.LINE_AA)
        writer.write(view)
        if show:
            cv.imshow('offline', view)
            if cv.waitKey(int(1000 / fps)) & 255 in (27, 32, 113):
                break
        index += 1
    writer.release()
    cv.destroyAllWindows()
    csv = output.with_suffix('.csv')
    csv.write_text('\n'.join(rows), encoding='utf8')
    print(f'{index} frames {counts} | ms median {np.median(times):.0f} p95 {np.percentile(times, 95):.0f}')
    print('Video:', output, '| Table:', csv)


# ---------------------------------------------------------------- simulation
def make_track(radius):
    """Right lane: straight, right hairpin, straight, left quarter, straight."""
    pose = [0.0, -2.0, 0.0]
    pts = []
    for length, k in ((6.0, 0), (math.pi * radius, 1 / radius), (2.0, 0),
                      (math.pi / 2 * 2.2, -1 / 2.2), (3.0, 0)):
        s = np.linspace(0, length, int(length / .02) + 2)
        x, z, head = arc(pose[0], pose[1], pose[2], k, s)
        pts.append(np.c_[x, z, head])
        pose = [x[-1], z[-1], head[-1]]
    return np.vstack(pts)


def render(cam, world):
    """Camera view of the simulated floor. world(points) -> paint mask."""
    u, v = np.meshgrid(np.arange(800), np.arange(262, 450))
    ground = cam.to_ground(np.c_[u.ravel(), v.ravel()])
    img = np.full((450, 800, 3), 90, np.uint8)
    floor = np.full(len(ground), 200, np.uint8)
    floor[world(ground)] = 25
    img[262:] = floor.reshape(188, 800, 1)
    return img


def simulate_once(cfg, truth, radius, video=None):
    track = make_track(radius)
    res = 60
    low = track[:, :2].min(0) - 4
    size = ((track[:, :2].max(0) + 4 - low) * res).astype(int)
    world = np.zeros((size[1], size[0]), np.uint8)
    normal = np.c_[np.cos(track[:, 2]), -np.sin(track[:, 2])]
    for offset, dashed in ((-.5, True), (.5, False), (-1.5, False)):
        line = ((track[:, :2] + offset * normal - low) * res).astype(np.int32)
        for i in range(0, len(line) - 1):
            if not dashed or (i // 11) % 2 == 0:
                cv.line(world, tuple(map(int, line[i])), tuple(map(int, line[i + 1])), 255,
                        max(1, int(.07 * res)))
    pilot = Pilot(cfg)
    x, z, head = 0.05, -0.5, 0.0
    history = deque([cfg['trim']] * int(truth['delay'] / STEP + 1), maxlen=int(truth['delay'] / STEP) + 1)
    angle, t, errors, progress, holds, saturated = 0, 100.0, [], 0, 0, 0
    writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*'mp4v'), 15, (800, 450)) if video else None

    def paint(g):
        c, s = math.cos(head), math.sin(head)
        wx = x + g[:, 0] * c + g[:, 1] * s
        wz = z - g[:, 0] * s + g[:, 1] * c
        i = ((wx - low[0]) * res).astype(int)
        j = ((wz - low[1]) * res).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < size[0]) & (j < size[1]) & (g[:, 1] > 0) & (g[:, 1] < 6)
        out = np.zeros(len(g), bool)
        out[ok] = world[j[ok], i[ok]] > 0
        return out

    command, state = None, 'LOST'
    for tick in range(int(60 / STEP)):
        if tick % 2 == 0:                               # camera about 10 fps
            img = render(pilot.cam, paint)
            command, state = pilot.step(img, t)
            if truth.get('probe') and pilot.memory.path is not None:
                p = pilot.memory.path
                c, sn = math.cos(head), math.sin(head)
                wp = np.c_[x + p[:, 0] * c + p[:, 1] * sn, z - p[:, 0] * sn + p[:, 1] * c]
                gap = [float(np.linalg.norm(track[:, :2] - q, axis=1).min()) for q in wp]
                seg = lambda a, b: max([g for g, q in zip(gap, p) if a <= q[1] < b and abs(q[0]) < 1.5] or [0])
                truth['probe'](seg(0, .6), seg(.6, 1.2), seg(1.2, 2.2), command, state, progress / len(track),
                               float(np.linalg.norm(track[:, :2] - (x, z), axis=1).min()), pilot.memory.boundaries)
            if writer:
                writer.write(pilot.draw(img, state, command))
        power = 0
        if command is not None:
            angle += max(-12, min(12, command - angle))
            power = pilot.power()
        else:
            holds += 1
        pilot.record(t, angle, power > 0)
        history.append(angle if power else None)
        acting = history[0]
        if acting is not None:
            ds = truth['speed'] * STEP
            dh = truth['gain'] * (acting - truth['trim']) * ds
            rx, rz = x - cfg['rear_w'] * math.sin(head), z - cfg['rear_w'] * math.cos(head)
            rx += ds * math.sin(head + dh / 2)
            rz += ds * math.cos(head + dh / 2)
            head += dh
            x, z = rx + cfg['rear_w'] * math.sin(head), rz + cfg['rear_w'] * math.cos(head)
        d = np.linalg.norm(track[:, :2] - (x, z), axis=1)
        lo, hi = max(0, progress - 20), min(len(track), progress + 60)
        progress = lo + int(np.argmin(d[lo:hi]))
        errors.append(d[progress])
        saturated += abs(angle) >= 45
        t += STEP
        if progress >= len(track) - 60 or d[progress] > .6 or holds > 80:
            break
    if writer:
        writer.release()
    return dict(done=progress >= len(track) - 60, progress=progress / len(track),
                worst=float(np.max(errors)), mean=float(np.mean(errors)),
                lock=saturated / len(errors), seconds=len(errors) * STEP)


def simulate(cfg):
    print('Closed-loop SOFTWARE simulation (synthetic floor, ideal light).')
    print('It checks logic and feasibility, NOT the real track.\n')
    print('steering gain | full-lock radius | hairpin radius | result')
    for scale in (1.0, 1.6, 2.4):
        for radius in (1.2, 1.7):
            truth = dict(cfg, gain=cfg['gain'] * scale)
            r = simulate_once(truth, truth, radius,
                              ROOT / f'sim_g{scale}_r{radius}.mp4' if scale == 2.4 else None)
            full = 1 / (truth['gain'] * (45 - truth['trim']))
            print(f"{truth['gain']:.4f}        | {full:5.2f} W          | {radius:.2f} W         | "
                  f"{'FINISHED' if r['done'] else 'FAILED at %d%%' % (100 * r['progress'])}, "
                  f"worst {r['worst']:.2f} W, mean {r['mean']:.2f} W")


# ---------------------------------------------------------------- calibration
def grab(source):
    cap = cv.VideoCapture(URL if source == 'live' else source)
    img = None
    for _ in range(20 if source == 'live' else 1):
        ok, frame = cap.read()
        if ok:
            img = frame
    cap.release()
    if img is None:
        raise SystemExit('No image')
    return cv.resize(img, (800, 450))


def calib_camera(cfg, source, near_cm, length_cm, width_cm):
    """Rectangle on the floor, centred on the car's axis and parallel to it."""
    img, points = grab(source), []
    names = ['NEAR-LEFT', 'NEAR-RIGHT', 'FAR-RIGHT', 'FAR-LEFT']

    def click(event, x, y, *_):
        if event == cv.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv.namedWindow('calibrate')
    cv.setMouseCallback('calibrate', click)
    while True:
        view = img.copy()
        for p in points:
            cv.circle(view, p, 4, (0, 0, 255), -1)
        text = f'Click {names[len(points)]}' if len(points) < 4 else 'ENTER = save, R = redo'
        cv.putText(view, text, (15, 30), 0, .8, (0, 0, 255), 2)
        cv.imshow('calibrate', view)
        key = cv.waitKey(20) & 255
        if key in (27, 113):
            return cv.destroyAllWindows()
        if key == ord('r'):
            points.clear()
        if key in (10, 13) and len(points) == 4:
            break
    cv.destroyAllWindows()
    lane = cfg['lane_cm']
    half, near, far = width_cm / 2 / lane, near_cm / lane, (near_cm + length_cm) / lane
    ground = np.float32([[-half, near], [half, near], [half, far], [-half, far]])
    H = cv.getPerspectiveTransform(ground, np.float32(points))
    save_config(homography=H.tolist())


def calib_drive(cfg, command, seconds, power):
    """Open loop: fixed steering for a few seconds. Needs about 1.5 m clear floor."""
    if abs(command) > 45 or not 1 <= seconds <= 10:
        raise SystemExit('command must be -45..45 and seconds 1..10')
    print(f'OPEN LOOP: steer {command:+d}, power {power}, {seconds}s. Clear the floor.')
    print('Mark the floor under the middle of the REAR axle and the car direction.')
    print('Press SPACE in the window to abort.')
    cv.namedWindow('calibration')
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(.03)
    screen = np.zeros((120, 620, 3), np.uint8)
    cv.putText(screen, 'ENTER = start   SPACE = stop', (20, 65), 0, .9, (255, 255, 255), 2)
    driven = 0.0
    try:
        while True:
            cv.imshow('calibration', screen)
            key = cv.waitKey(30) & 255
            if key in (10, 13):
                break
            if key in (27, 32, 113):
                return
        start = monotonic()
        while monotonic() - start < PRE * STEP:
            sock.sendto(drive_packet(command, 0), CAR)
            time.sleep(STEP)
        start = monotonic()
        while monotonic() - start < seconds:
            sock.sendto(drive_packet(command, power), CAR)
            if cv.waitKey(int(STEP * 1000)) & 255 in (27, 32, 113):
                break
            driven = monotonic() - start
    finally:
        send_stop(sock)
        sock.close()
        cv.destroyAllWindows()
    if driven < 1:
        return
    print('\nWait until the car has stopped, then measure from the START mark (cm):')
    forward = float(input('  forward distance along the start direction: '))
    side = float(input('  sideways distance, + right / - left: '))
    lane = cfg['lane_cm']
    if abs(side) < 1:
        curvature, length = 0.0, forward
    else:
        radius = (forward ** 2 + side ** 2) / (2 * side)       # signed, cm
        curvature = lane / radius
        length = abs(radius * 2 * math.atan2(abs(side), forward))
    speed = length / lane / driven
    runs = json.loads(CALIB.read_text()).get('runs', []) if CALIB.exists() else []
    runs = [r for r in runs if r[0] != command] + [[command, curvature, speed]]
    changes = dict(runs=runs, speed=float(np.median([r[2] for r in runs])))
    if len({r[0] for r in runs}) >= 2:
        a = np.array(runs)
        gain, constant = np.polyfit(a[:, 0], a[:, 1], 1)
        if gain > .001:
            changes.update(gain=float(gain), trim=float(np.clip(-constant / gain, -25, 25)))
            radius = lane / (gain * (45 + constant / gain)) if 45 * gain + constant > 0 else 0
            print(f'gain={gain:.4f} trim={-constant / gain:+.1f} speed={speed:.2f} W/s')
            print(f'Smallest right-turn radius about {radius:.0f} cm (rear axle).')
        else:
            print('Runs are inconsistent; repeat them.')
    save_config(**changes)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--trial', action='store_true')
    p.add_argument('--seconds', type=int, default=8)
    p.add_argument('--pace', type=float, help='wanted speed, 0.3 (slow) to 4 (very fast); default 2.4')
    p.add_argument('--max-steer', type=int, choices=range(45, 111), metavar='45..110',
                   help='largest steering command (default 100). Use less if the steering buzzes or clicks')
    p.add_argument('--video')
    p.add_argument('--log')
    p.add_argument('--out')
    p.add_argument('--show', action='store_true')
    p.add_argument('--simulate', action='store_true')
    p.add_argument('--calib-camera', metavar='live|image|video')
    p.add_argument('--near-cm', type=float, default=20)
    p.add_argument('--length-cm', type=float, default=40)
    p.add_argument('--width-cm', type=float, default=25)
    p.add_argument('--calib-drive', type=int, metavar='STEER')
    p.add_argument('--power', type=int, default=16, choices=range(12, 21))
    p.add_argument('--set', nargs=2, action='append', metavar=('NAME', 'VALUE'),
                   help='save a setting, e.g. --set lane_cm 27')
    a = p.parse_args()
    if a.set:
        for name, value in a.set:
            if name not in DEFAULTS or name == 'homography':
                raise SystemExit(f'Unknown setting {name}')
            save_config(**{name: float(value)})
        return
    cfg = load_config()
    if a.pace:
        cfg['pace'] = max(.3, min(4.0, a.pace))
    if a.max_steer:
        cfg.update(max_left=a.max_steer, max_right=a.max_steer)
    if a.video:
        replay(cfg, a.video, a.log, a.out, a.show)
    elif a.simulate:
        simulate(cfg)
    elif a.calib_camera:
        calib_camera(cfg, a.calib_camera, a.near_cm, a.length_cm, a.width_cm)
    elif a.calib_drive is not None:
        calib_drive(cfg, a.calib_drive, min(a.seconds, 10), a.power)
    else:
        if not 1 <= a.seconds <= 90:
            raise SystemExit('--seconds must be 1..90')
        live(cfg, a.trial, a.seconds)


if __name__ == '__main__':
    main()
