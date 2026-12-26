"""Closed-loop simulation on a map of our real board. No car needed.

    python simulator/simulate_board.py                 three cars, default pace
    python simulator/simulate_board.py --pace 1        slower
    python simulator/simulate_board.py --video         also write sim.mp4 and sim.csv

board_map.npz is the dashed line of the real board. It was rebuilt from the
camera recording of a full lap. The simulated camera sees that board with motion
blur, and the real decision code (drive_final.Pilot) steers a simulated car with
video delay, steering speed, motor lag and the turning strength measured on the
real car. It is a model: a good result here does not prove a good real run.
"""
import argparse
import math
import sys
from collections import deque
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import drive_final as car  # noqa: E402

# steering command -> curvature (1 / lane width), measured on the real car
COMMAND, CURVE = np.array([
    (-100, -.59), (-74, -.52), (-48, -.31), (-36, -.22), (-20, -.09), (-5, 0), (2, .05),
    (23, .31), (38, .40), (50, .54), (62, .61), (79, .75), (100, .86)], float).T
# motor power -> speed in lane widths per second (above 20: assumed)
POWER = (14, 15, 16, 17, 18, 19, 20, 22, 45)
SPEED = (.05, .2, .33, .42, .8, 1.15, 1.6, 2.5, 9)
TICK, PIXELS, SPARE = .01, 60, 6        # seconds, pixels per lane width, border

CARS = {
    'measured car': {},
    'stronger motor': dict(motor=1.4, lag=.5),
    'weaker steering, more delay': dict(turn=.88, delay=.25),
}


class Board:
    def __init__(self):
        data = np.load(HERE / 'board_map.npz')
        self.line, self.length = data['line'].astype(float), float(data['distance'][-1])
        self.side = np.c_[np.cos(self.line[:, 2]), -np.sin(self.line[:, 2])]
        self.low = self.line[:, :2].min(0) - SPARE
        self.size = ((self.line[:, :2].max(0) + SPARE - self.low) * PIXELS).astype(int)
        self.paint = np.zeros((self.size[1], self.size[0]), np.uint8)
        for offset in (0, 1, -1):                       # dashed line, two black lines
            p = ((self.line[:, :2] + offset * self.side - self.low) * PIXELS).astype(int)
            for i in range(len(p) - 1):
                if offset or i % 21 < 12:
                    cv.line(self.paint, tuple(map(int, p[i])), tuple(map(int, p[i + 1])), 255, 4)


class Simulation:
    def __init__(self, board, cfg, delay=.2, motor=1.0, lag=.35, turn=1.0, seed=0):
        self.board, self.cfg, self.pilot = board, cfg, car.Pilot(cfg)
        self.delay, self.motor, self.lag, self.turn = delay, motor, lag, turn
        self.random = np.random.default_rng(seed)
        u, v = np.meshgrid(np.arange(800), np.arange(262, 450))
        self.floor = self.pilot.cam.to_ground(np.c_[u.ravel(), v.ravel()]).astype(np.float32)
        self.x, self.z, self.head = board.line[0]
        self.speed, self.wheel = 0.0, float(cfg['trim'])

    def picture(self):
        """What the camera sees now, blurred by the movement (1/30 s exposure)."""
        b, g, shots = self.board, self.floor, []
        c, s = math.cos(self.head), math.sin(self.head)
        for part in (0, .5, 1):
            z = g[:, 1] - part * self.speed / 30
            i = ((self.x + g[:, 0] * c + z * s - b.low[0]) * PIXELS).astype(int)
            j = ((self.z - g[:, 0] * s + z * c - b.low[1]) * PIXELS).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < b.size[0]) & (j < b.size[1]) & (g[:, 1] > 0) & (g[:, 1] < 8)
            shot = np.full(len(g), 200, np.uint8)
            shot[ok] = np.where(b.paint[j[ok], i[ok]] > 0, 20, 200)
            shots.append(shot)
        img = np.full((450, 800, 3), 90, np.uint8)
        img[262:] = np.mean(np.stack(shots).astype(np.float32), 0).astype(np.uint8).reshape(188, 800, 1)
        return img

    def move(self, command, power):
        self.wheel += max(-4, min(4, command - self.wheel))
        lock = min(1, abs(self.wheel + 5) / 95)
        goal = self.motor * float(np.interp(power, POWER, SPEED)) * (1 - .5 * lock ** 2)
        self.speed += (goal - self.speed) * TICK / self.lag
        ds = self.speed * TICK
        dh = self.turn * float(np.interp(self.wheel, COMMAND, CURVE)) * ds
        rear = self.cfg['rear_w']
        rx = self.x - rear * math.sin(self.head) + ds * math.sin(self.head + dh / 2)
        rz = self.z - rear * math.cos(self.head) + ds * math.cos(self.head + dh / 2)
        self.head += dh
        self.x, self.z = rx + rear * math.sin(self.head), rz + rear * math.cos(self.head)

    def run(self, laps, writer=None, rows=None):
        line, n = self.board.line, len(self.board.line)
        t, picture_at, sent_at = 100.0, 100.0, 100.0
        thinking, road = deque(), deque()               # decisions / packets on their way
        command, motor, angle, carry = None, 0, 0, 0.0
        acting, place, steps, errors = (self.cfg['trim'], 0), 0, 0, []
        while t < 100 + 100 * laps:
            if t >= picture_at - 1e-9:
                img = self.picture()
                choice, state = self.pilot.step(img, t)
                power = self.pilot.power() if choice is not None else self.cfg['power_curve']
                thinking.append((t + .06, choice, power))
                picture_at += .05 + self.random.uniform(-.008, .008)
                if writer:
                    writer.write(self.pilot.draw(img, state, choice))
                if rows is not None:
                    rows.append(f"{len(rows) - 1},{t - 100:.3f},{'' if choice is None else choice},"
                                f'{power:.1f},{self.speed:.2f},{state}')
            while thinking and thinking[0][0] <= t:
                _, command, motor = thinking.popleft()
            if t - sent_at >= car.STEP - 1e-9:
                if command is not None:
                    angle += max(-car.SLEW, min(car.SLEW, command - angle))
                carry += motor
                power = int(carry)
                carry -= power
                driving = t > 100.4                     # wheels first, then the motor
                self.pilot.record(t, angle, driving)
                road.append((t + self.delay, angle, power if driving else 0))
                sent_at = t
            while road and road[0][0] <= t:
                acting = road.popleft()[1:]
            self.move(*acting)
            t += TICK
            near = np.arange(place - 30, place + 60) % n
            gap = np.hypot(line[near, 0] - self.x, line[near, 1] - self.z)
            best = int(np.argmin(gap))
            steps, place = steps + best - 30, int(near[best])
            errors.append(gap[best])
            if gap[best] > 2 or steps * .02 >= laps * self.board.length:
                break
        errors, distance = np.array(errors), steps * .02
        return dict(done=distance >= laps * self.board.length, laps=distance / self.board.length,
                    lap=(t - 100.4) / max(distance / self.board.length, .01),
                    worst=errors.max(), over=100 * (errors > 1).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--pace', type=float)
    p.add_argument('--laps', type=float, default=1.0)
    p.add_argument('--video', action='store_true')
    a = p.parse_args()
    cfg = dict(car.DEFAULTS)
    if a.pace:
        cfg['pace'] = max(.3, min(4.0, a.pace))
    board = Board()
    print(f'One lap = {board.length:.0f} lane widths. The black lines are 1.00 from the dashed line.')
    for number, (name, changes) in enumerate(CARS.items()):
        writer = rows = None
        if a.video and number == 0:
            writer = cv.VideoWriter(str(HERE / 'sim.mp4'), cv.VideoWriter_fourcc(*'mp4v'), 20, (800, 450))
            rows = ['frame,time_s,wheel,power,speed_lanes_per_s,state']
        r = Simulation(board, dict(cfg), **changes).run(a.laps, writer, rows)
        if writer:
            writer.release()
            (HERE / 'sim.csv').write_text('\n'.join(rows), encoding='utf8')
        result = f"FINISHED, lap {r['lap']:.0f} s" if r['done'] else f"LEFT THE BOARD after {r['laps']:.2f} laps"
        print(f"{name:28s} {result}, largest distance {r['worst']:.2f}, "
              f"beyond the black line {r['over']:.1f}% of the time", flush=True)


if __name__ == '__main__':
    main()
