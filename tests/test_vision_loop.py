import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import time
import unittest

import vision_loop as vl


class VisionLoopTests(unittest.TestCase):
    def test_caption_is_literal(self):
        recent = [(0.1, ("type", "BarbieenterBACKSPACE")), (0.0, ("key", "enter"))]
        self.assertEqual(vl.caption_lines(recent), ['typed "BarbieenterBACKSPACE"', "pressed enter"])

    def test_timed_list_forgets_old_inputs(self):
        sent = vl.TimedList()
        sent.append(("clickpx", 10, 10))
        sent.stamps[-1] -= 10
        sent.append(("key", "enter"))
        self.assertEqual([i for _, i in sent.recent()], [("key", "enter")])

    def test_annotate_draws_and_keeps_size(self):
        import cv2
        import numpy as np
        img = np.full((700, 900, 3), 230, np.uint8)
        jpeg = cv2.imencode(".jpg", img)[1].tobytes()
        recent = [(0.5, ("clickpx", 1300, 500)), (0.2, ("type", "hello")), (0.1, ("dragpx", 1100, 300, 1400, 400))]
        out = vl.annotate(jpeg, (1000, 200), recent)
        dec = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(dec.shape, img.shape)
        self.assertGreater(int(np.abs(dec.astype(int) - img.astype(int)).sum()), 10000)
        self.assertEqual(vl.annotate(jpeg, (0, 0), []), jpeg)


if __name__ == "__main__":
    unittest.main()
