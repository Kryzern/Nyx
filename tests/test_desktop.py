"""Offline tests for choosing which attached display the desktop captures."""
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import unittest

import numpy as np

import desktop


PRIMARY = {"left": 0, "top": 0, "width": 3440, "height": 1440, "is_primary": True}
PORTRAIT = {"left": 3440, "top": -255, "width": 1080, "height": 1920}


class FakeCapture:
    """mss-shaped capture whose grab records the chosen monitor."""

    def __init__(self, monitors):
        self.monitors = monitors
        self.grabs = []

    def grab(self, monitor):
        self.grabs.append(monitor)
        return np.zeros((monitor["height"], monitor["width"], 4), np.uint8)


def _desk(monitors=None):
    desk = desktop.Desktop.__new__(desktop.Desktop)
    desk.capture = FakeCapture([{"left": 0, "top": 0, "width": 1, "height": 1}]
                               + (monitors or [PORTRAIT, PRIMARY]))
    desk.monitor = PRIMARY
    desk.try_dxgi = True
    desk.camera = object()
    return desk


class SelectDisplayTests(unittest.TestCase):
    def test_selects_by_exact_rect_not_by_list_order(self):
        desk = _desk()
        chosen = desk.select_display((3440, -255, 4520, 1665))
        self.assertIs(desk.monitor, PORTRAIT)
        self.assertEqual(chosen, PORTRAIT)
        self.assertIsNot(chosen, PORTRAIT)  # callers cannot mutate our monitor
        self.assertFalse(desk.try_dxgi)
        self.assertIsNone(desk.camera)

    def test_frame_grabs_the_selected_display(self):
        desk = _desk()
        desk.select_display((3440, -255, 4520, 1665))
        jpeg = desk.frame()
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))
        self.assertIs(desk.capture.grabs[0], PORTRAIT)

    def test_unknown_rect_refuses_and_lists_the_attached_displays(self):
        desk = _desk()
        with self.assertRaises(ValueError) as raised:
            desk.select_display((1, 2, 3, 4))
        self.assertIn("(3440, -255, 4520, 1665)", str(raised.exception))
        self.assertIs(desk.monitor, PRIMARY)  # unchanged on refusal

    def test_duplicate_rects_are_ambiguous(self):
        desk = _desk([PORTRAIT, dict(PORTRAIT)])
        with self.assertRaises(ValueError):
            desk.select_display((3440, -255, 4520, 1665))


if __name__ == "__main__":
    unittest.main()
