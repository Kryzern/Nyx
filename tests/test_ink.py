import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import desktop
import ink
import slip


class InkTests(unittest.TestCase):
    monitor = dict(left=0, top=0, width=3440, height=1440)

    def test_circle_stays_round_on_ultrawide(self):
        path = ink.path(*desktop.parse("circle 500 500 200"), self.monitor)
        self.assertEqual(path[0], path[-1])
        self.assertLessEqual(abs(np.ptp(path, axis=0).astype(int).dot([1, -1])), 1)
        self.assertLess(np.linalg.norm(np.diff(path, axis=0), axis=1).max(), 10)

    def test_bad_late_path_prevents_all_dispatch(self):
        desk = desktop.Desktop(True)
        desk.monitor = self.monitor
        with patch("ink.draw") as draw:
            for bad in ("curve 1 2 3", "circle 999 10 200", "stroke -1 0 100 100",
                        "key x", "drag 0 0 10 10"):
                self.assertIn("error", desk.run(["stroke 10 10 20 20", bad]))
            draw.assert_not_called()

    def test_release_on_interruption(self):
        stop = Mock()
        stop.is_set.return_value = False
        check = Mock(side_effect=[None, InterruptedError("focus changed")])
        with patch("ink.user") as user, patch("ink.inject") as inject:
            with self.assertRaises(InterruptedError):
                ink.draw([(20, 40), (30, 50)], check, stop)
            self.assertEqual(inject.call_args_list[-1].args[1:], ((20, 40), ink.UP))
            user.DestroySyntheticPointerDevice.assert_called_once()

    def test_blank_or_unrelated_changes_fail(self):
        before = np.zeros((100, 100, 4), np.uint8)
        after = before.copy()
        points = [(10, 10), (90, 90)]
        self.assertEqual(ink.coverage(before, after, points), 0)
        after[:20, 60:] = 255
        self.assertEqual(ink.coverage(before, after, points), 0)
        cv2.line(after, *points, (255, 255, 255), 2)
        self.assertEqual(ink.coverage(before, after, points), 1)

    def test_no_ink_stops_batch_and_pauses_model(self):
        desk = desktop.Desktop(True)
        desk.monitor = self.monitor
        desk.capture = Mock()
        desk.capture.grab.return_value = np.zeros((200, 200, 4), np.uint8)
        with patch("ink.gui") as gui, patch("ink.draw") as draw, \
                patch("desktop.win32gui.GetForegroundWindow", return_value=10), \
                patch("ink.win32api.GetAsyncKeyState", return_value=0):
            gui.GetForegroundWindow.return_value = gui.GetAncestor.return_value = 10
            gui.ClientToScreen.return_value = (0, 0)
            gui.GetClientRect.return_value = (0, 0, 3440, 1440)
            commands = ["stroke 10 10 20 20", "stroke 20 20 30 30"]
            result = desk.run(commands)
            draw.assert_called_once()
            self.assertTrue(result["stroke_failed"])
            self.assertEqual(result["coverage"], [0])
            guard = slip.TurnGuard()
            guard.record(commands, result)
            self.assertTrue(guard.paused)
