"""Tests that need no car:   python -m unittest discover tests"""
import sys
import threading
import time
import unittest
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'simulator')]
import drive_final as car  # noqa: E402
import simulate_board as sim  # noqa: E402


class FakeSocket:
    def __init__(self):
        self.sent = []

    def sendto(self, packet, address):
        self.sent.append(bytes(packet))


def drive(feed, seconds=1, cancel_after=None):
    """Runs the real sender with a fake socket. feed(age) -> newest decision."""
    sock, newest, cancel = FakeSocket(), deque(maxlen=1), threading.Event()
    done, report, begin = threading.Event(), [], time.monotonic()
    newest.append(feed(0))

    def pump():
        while not done.is_set():
            age = time.monotonic() - begin
            item = feed(age)
            if item:
                newest.append(item)
            if cancel_after and age > cancel_after:
                cancel.set()
            time.sleep(.02)
    helper = threading.Thread(target=pump)
    helper.start()
    car.run_test(sock, newest, cancel, report, [], seconds, car.Pilot(dict(car.DEFAULTS)))
    done.set()
    helper.join()
    return sock.sent


def decision(problem='', command=10):
    return 1, time.monotonic(), command, 'OK', problem, 16


class Packets(unittest.TestCase):
    def test_format_and_checksum(self):
        p = car.drive_packet(12, 16)
        self.assertEqual((p[9], p[10]), (140, 144))
        self.assertEqual(p[14], p[9] ^ p[10] ^ p[11])

    def test_never_reverse_and_never_too_strong(self):
        self.assertEqual(car.drive_packet(0, -50)[10], 128)
        self.assertLessEqual(car.drive_packet(0, 999)[10] - 128, car.DEFAULTS['power_max'])


class Stopping(unittest.TestCase):
    def check(self, sent, most):
        self.assertEqual(sent[-16:], [car.neutral_drive(0)] * 16)
        self.assertLessEqual(sum(p[10] > 128 for p in sent), most)

    def test_time_is_over(self):
        self.check(drive(lambda age: decision()), 21)

    def test_stop_key(self):
        self.check(drive(lambda age: decision(), 4, cancel_after=.8), 15)

    def test_video_lost(self):
        self.check(drive(lambda age: decision() if age < .8 else None, 4), 25)

    def test_red_marker(self):
        self.check(drive(lambda age: decision() if age < .8 else decision('RED MARKER'), 4), 15)


class Vision(unittest.TestCase):
    def test_empty_picture_gives_no_command(self):
        for level in (0, 128, 235):
            pilot = car.Pilot(dict(car.DEFAULTS))
            self.assertIsNone(pilot.step(np.full((450, 800, 3), level, np.uint8), 1.0)[0])

    def test_finds_the_dashed_line_on_the_board(self):
        run = sim.Simulation(sim.Board(), dict(car.DEFAULTS))
        dashes, solid = car.find_paint(run.pilot, run.picture())
        self.assertGreaterEqual(len(dashes), 5)
        self.assertGreater(len(solid), 10)


class Driving(unittest.TestCase):
    def test_simulated_lap(self):
        result = sim.Simulation(sim.Board(), dict(car.DEFAULTS)).run(1)
        self.assertTrue(result['done'])
        self.assertLess(result['lap'], 60)
        self.assertLess(result['worst'], 1)


if __name__ == '__main__':
    unittest.main()
