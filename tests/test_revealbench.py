import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import random
import unittest
from dataclasses import replace

import cv2
import numpy as np

from revealbench import DECOY, decorate, detector, frame, overlaps, run, score
from v2_contract import Decision, Observation


class RevealTests(unittest.IsolatedAsyncioTestCase):
    async def test_seed_replay_and_clean_receipts(self):
        async def replay():
            targets = []
            async def decide(obs):
                result = await detector(obs)
                targets.append(result.point)
                return result
            rows = [r async for r in run(decide, 7, 6, delay_ms=(0, 0))]
            self.assertEqual(targets[::2], [None]*6)
            self.assertGreater(len(set(targets[1::2])), 1)
            for row in rows:
                self.assertEqual(row["status"], "correct")
                self.assertFalse(row["premature"])
                self.assertLessEqual(row["ready_ns"], row["receipt_ns"])
            return targets
        self.assertEqual(await replay(), await replay())

    async def test_premature_click_and_stale_answer(self):
        async def stale(obs):
            return Decision(0, obs.intent_id, (100, 120))
        row, = [r async for r in run(stale, 0, 1, delay_ms=(0, 0))]
        self.assertTrue(row["premature"])
        self.assertEqual(row["status"], "stale")

    async def test_busy_arm_is_paired_and_still_solvable(self):
        async def targets(busy):
            seen = []
            async def decide(obs):
                result = await detector(obs)
                seen.append(result.point)
                return result
            rows = [r async for r in run(decide, 11, 6, delay_ms=(0, 0), busy=busy)]
            return rows, seen[1::2]
        plain_rows, plain = await targets(False)
        busy_rows, busy = await targets(True)
        self.assertEqual(plain, busy)  # identical targets: the arms are paired
        self.assertTrue(all(r["busy"] for r in busy_rows))
        self.assertEqual([r["status"] for r in busy_rows], ["correct"]*6)
        self.assertFalse(any(r["premature"] for r in busy_rows))

    async def test_busy_probe_punishes_acting_on_change(self):
        async def on_change(obs):
            # Clicks anything that is not background: fine on a quiet screen, premature on a busy one.
            image = cv2.imdecode(np.frombuffer(obs.jpeg, np.uint8), cv2.IMREAD_COLOR)
            ys, xs = np.where(np.abs(image.astype(int) - 32).sum(axis=2) > 60)
            return Decision(obs.scene_id, obs.intent_id, (int(xs[0]), int(ys[0])) if len(xs) else None)
        plain = [r async for r in run(on_change, 3, 4, delay_ms=(0, 0))]
        busy = [r async for r in run(on_change, 3, 4, delay_ms=(0, 0), busy=True)]
        self.assertFalse(any(r["premature"] for r in plain))
        self.assertTrue(all(r["premature"] for r in busy))

    async def test_decoy_outcome(self):
        async def lookalike(obs):
            image = cv2.imdecode(np.frombuffer(obs.jpeg, np.uint8), cv2.IMREAD_COLOR)
            ys, xs = np.where(np.abs(image.astype(int) - DECOY).sum(axis=2) < 40)
            return Decision(obs.scene_id, obs.intent_id, (int(np.median(xs)), int(np.median(ys))) if len(xs) else None)
        rows = [r async for r in run(lookalike, 5, 4, delay_ms=(0, 0), busy=True)]
        self.assertEqual([r["status"] for r in rows], ["decoy"]*4)

    def test_decorate_never_covers_target(self):
        rng = random.Random(1)
        for tick in range(40):
            image, box = frame(rng, True)
            before = image[box[1]:box[3], box[0]:box[2]].copy()
            decoy = decorate(image, rng, tick, keep=box)
            self.assertTrue((image[box[1]:box[3], box[0]:box[2]] == before).all())
            self.assertFalse(overlaps(decoy, box))

    def test_half_open_bounds_and_intent(self):
        obs = Observation(0, 1, 2, (0, 0, 100, 100), b"")
        box = (10, 10, 20, 20)
        hit = Decision(1, 2, (10, 10))
        self.assertEqual(score(obs, hit, box), "correct")
        self.assertEqual(score(obs, replace(hit, intent_id=1), box), "stale")
        self.assertEqual(score(obs, replace(hit, point=(20, 19)), box), "wrong")
        self.assertEqual(score(obs, replace(hit, point=None), box), "abstain")
