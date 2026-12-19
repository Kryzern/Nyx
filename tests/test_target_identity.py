"""Offline tests for target_identity.py. No UIA, OCR, desktop input or network."""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]

import unittest

import numpy as np

from live_perception import ControlCandidate
from target_identity import (
    LiveTargetView,
    REASONS,
    TargetGuard,
    TargetKey,
)


class FakeClock:
    def __init__(self, start_ns: int = 1_000_000_000) -> None:
        self.now_ns = start_ns

    def __call__(self) -> int:
        return self.now_ns

    def advance_ms(self, ms: float) -> None:
        self.now_ns += int(ms * 1e6)


class SequenceClock:
    """Returns the next value on each call, then repeats the last one."""

    def __init__(self, *values: int) -> None:
        self.values = list(values)

    def __call__(self) -> int:
        if len(self.values) > 1:
            return self.values.pop(0)
        return self.values[0]


def candidate(label: str, bounds, *, enabled: bool = True, control_type: str = "") -> ControlCandidate:
    return ControlCandidate(label=label, bounds=bounds, enabled=enabled, control_type=control_type)


def random_patch(seed: int = 7, size: int = 12) -> np.ndarray:
    return np.random.default_rng(seed).integers(40, 230, (size, size, 3), dtype=np.uint8)


def frame_with(patch: np.ndarray, *positions, size: int = 128) -> np.ndarray:
    frame = np.full((size, size, 3), 20, np.uint8)
    for x, y in positions:
        frame[y:y + patch.shape[0], x:x + patch.shape[1]] = patch
    return frame


def instant_bus(clock):
    from os_events import SceneBus

    class InstantBus(SceneBus):
        def wait_evidence(self, since_ns, timeout_ms, region=None):
            self.feed_dirty([region], ts=since_ns + 1)
            return True

    return InstantBus(clock)


class GuardBase(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()

    def guard(self, **kwargs) -> TargetGuard:
        kwargs.setdefault("clock_ns", self.clock)
        return TargetGuard(**kwargs)

    def view(self, **kwargs) -> LiveTargetView:
        kwargs.setdefault("timestamp_ns", self.clock())
        return LiveTargetView(**kwargs)

    def bind_label(self, guard: TargetGuard, point=(140, 120), bounds=(100, 100, 180, 140)) -> None:
        guard.bind(TargetKey(point=point, label="Save", bounds=bounds, root=7))

    def assertReason(self, verdict, reason: str) -> None:
        self.assertIn(verdict.reason, REASONS)
        self.assertEqual(verdict.reason, reason)


class BindTests(GuardBase):
    def test_requires_label_or_patch(self):
        with self.assertRaises(ValueError):
            self.guard().bind(TargetKey(point=(10, 10)))

    def test_blank_label_is_not_an_identity(self):
        with self.assertRaises(ValueError):
            self.guard().bind(TargetKey(point=(10, 10), label="   "))

    def test_rejects_bad_patch(self):
        with self.assertRaises(ValueError):
            self.guard().bind(TargetKey(point=(10, 10), patch=np.zeros((3, 8, 3), np.uint8)))
        with self.assertRaises(ValueError):
            self.guard().bind(TargetKey(point=(10, 10), patch=np.zeros((8, 8, 3), np.float32)))
        with self.assertRaises(ValueError):
            self.guard().bind(TargetKey(point=(10, 10), patch=np.zeros((8, 8), np.uint8)))

    def test_rejects_empty_geometry(self):
        with self.assertRaises(ValueError):
            self.guard().bind(TargetKey(point=(10, 10), label="Save", bounds=(0, 0, 0, 10)))
        with self.assertRaises(ValueError):
            self.guard().bind(TargetKey(point=(10, 10), label="Save", search_bounds=(5, 5, 5, 9)))

    def test_patch_is_copied_at_bind(self):
        patch = random_patch()
        guard = self.guard()
        key = guard.bind(TargetKey(point=(50, 50), patch=patch, bounds=(44, 44, 56, 56)))
        patch[:] = 0  # caller mutation must not change the bound identity
        frame = frame_with(random_patch(), (44, 44))
        verdict = guard.check(self.view(frame_rgb=frame, frame_bounds=(0, 0, 128, 128)))
        self.assertTrue(verdict.ok)

    def test_label_is_normalised(self):
        guard = self.guard()
        key = guard.bind(TargetKey(point=(140, 120), label="  Save   File "))
        self.assertEqual(key.label, "save file")


class LabelTests(GuardBase):
    def test_unique_label_returns_fresh_center(self):
        guard = self.guard()
        self.bind_label(guard)
        view = self.view(candidates=(
            candidate("Save", (102, 102, 178, 138)),  # 2 px jitter is fine
            candidate("Cancel", (200, 100, 280, 140)),
        ), root=7)
        verdict = guard.check(view)
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.reason, "ok")
        self.assertEqual(verdict.point, (140, 120))

    def test_duplicate_labels_refuse_without_nearest_guess(self):
        guard = self.guard()
        self.bind_label(guard)
        view = self.view(candidates=(
            candidate("Save", (100, 100, 180, 140)),   # exactly where planned
            candidate("Save", (400, 300, 480, 340)),   # identical control elsewhere
        ), root=7)
        verdict = guard.check(view)
        self.assertFalse(verdict.ok)
        self.assertIsNone(verdict.point)
        self.assertReason(verdict, "ambiguous_identity")

    def test_missing_or_disabled_target_refuses(self):
        guard = self.guard()
        self.bind_label(guard)
        self.assertReason(guard.check(self.view(candidates=(), root=7)), "target_missing")
        view = self.view(candidates=(
            candidate("Save", (100, 100, 180, 140), enabled=False),
            candidate("Cancel", (200, 100, 280, 140)),
        ), root=7)
        self.assertReason(guard.check(view), "target_missing")

    def test_control_type_is_part_of_identity(self):
        guard = self.guard()
        guard.bind(TargetKey(point=(140, 120), label="Save", control_type="Button",
                             bounds=(100, 100, 180, 140)))
        view = self.view(candidates=(
            candidate("Save", (100, 100, 180, 140), control_type="Hyperlink"),
        ))
        self.assertReason(guard.check(view), "target_missing")
        view = self.view(candidates=(
            candidate("Save", (100, 100, 180, 140), control_type="Button"),
        ))
        self.assertTrue(guard.check(view).ok)

    def test_label_drift_beyond_tolerance_refuses(self):
        guard = self.guard(max_label_drift_px=8)
        self.bind_label(guard)
        view = self.view(candidates=(
            candidate("Save", (180, 100, 260, 140)),  # center moved 40 px
        ), root=7)
        self.assertReason(guard.check(view), "target_moved")

    def test_label_without_bounds_checks_uniqueness_and_root(self):
        guard = self.guard()
        guard.bind(TargetKey(point=(140, 120), label="Save", root=7))
        view = self.view(candidates=(candidate("Save", (100, 100, 180, 140)),), root=7)
        self.assertTrue(guard.check(view).ok)


class RootAndFreshnessTests(GuardBase):
    def test_root_change_refuses(self):
        guard = self.guard()
        self.bind_label(guard)
        view = self.view(candidates=(candidate("Save", (100, 100, 180, 140)),), root=8)
        self.assertReason(guard.check(view), "root_changed")

    def test_missing_root_refuses_when_root_was_bound(self):
        guard = self.guard()
        self.bind_label(guard)
        view = self.view(candidates=(candidate("Save", (100, 100, 180, 140)),), root=None)
        self.assertReason(guard.check(view), "root_changed")

    def test_unbound_root_does_not_gate(self):
        guard = self.guard()
        guard.bind(TargetKey(point=(140, 120), label="Save"))
        view = self.view(candidates=(candidate("Save", (100, 100, 180, 140)),), root=8)
        self.assertTrue(guard.check(view).ok)

    def test_stale_view_refuses(self):
        guard = self.guard(max_view_age_ms=250)
        self.bind_label(guard)
        view = LiveTargetView(
            timestamp_ns=self.clock() - 300_000_000,
            candidates=(candidate("Save", (100, 100, 180, 140)),),
            root=7,
        )
        self.assertReason(guard.check(view), "stale_view")

    def test_future_view_timestamp_refuses(self):
        guard = self.guard()
        self.bind_label(guard)
        view = LiveTargetView(
            timestamp_ns=self.clock() + 1,
            candidates=(candidate("Save", (100, 100, 180, 140)),),
            root=7,
        )
        self.assertReason(guard.check(view), "stale_view")

    def test_fresh_view_at_age_limit_passes(self):
        guard = self.guard(max_view_age_ms=250)
        self.bind_label(guard)
        view = LiveTargetView(
            timestamp_ns=self.clock() - 250_000_000,
            candidates=(candidate("Save", (100, 100, 180, 140)),),
            root=7,
        )
        self.assertTrue(guard.check(view).ok)

    def test_view_that_goes_stale_during_matching_refuses(self):
        seq = SequenceClock(0, 300_000_000)
        guard = TargetGuard(clock_ns=seq, max_view_age_ms=250)
        self.bind_label(guard)
        view = LiveTargetView(
            timestamp_ns=0,
            candidates=(candidate("Save", (100, 100, 180, 140)),),
            root=7,
        )
        self.assertReason(guard.check(view), "stale_view")

    def test_unbound_guard_refuses(self):
        verdict = self.guard().check(self.view())
        self.assertReason(verdict, "not_bound")


class SamplerTests(GuardBase):
    def test_sampler_is_used_when_no_view_is_passed(self):
        guard = self.guard(sampler=lambda: self.view(
            candidates=(candidate("Save", (100, 100, 180, 140)),), root=7))
        self.bind_label(guard)
        self.assertTrue(guard.check().ok)

    def test_sampler_stamped_view_is_not_seen_as_future(self):
        # Regression (review #116 / review #117): check() used to read the clock
        # before calling the sampler, so a view stamped inside the sampler looked
        # like it came from the future and every real check refused stale_view.
        def sample():
            self.clock.advance_ms(5)  # a real UIA/frame sample takes time
            return self.view(candidates=(candidate("Save", (100, 100, 180, 140)),), root=7)

        guard = self.guard(sampler=sample)
        self.bind_label(guard)
        verdict = guard.check()
        self.assertTrue(verdict.ok, verdict.reason)
        self.assertGreaterEqual(verdict.checked_ns, self.clock())

    def test_sampler_exception_fails_closed(self):
        def boom():
            raise OSError("UIA gone")
        guard = self.guard(sampler=boom)
        self.bind_label(guard)
        self.assertReason(guard.check(), "sampler_error")

    def test_missing_sampler_fails_closed(self):
        guard = self.guard()
        self.bind_label(guard)
        self.assertReason(guard.check(), "no_sampler")

    def test_check_ok_composes_with_executor_predicate(self):
        guard = self.guard(sampler=lambda: self.view(
            candidates=(candidate("Save", (100, 100, 180, 140)),), root=7))
        self.bind_label(guard)
        predicate = guard.check_ok
        self.assertTrue(predicate())
        self.assertTrue(guard.last_verdict.ok)
        self.assertIsNotNone(guard.last_verdict)


class AnchorTests(GuardBase):
    def _bind_patch(self, guard: TargetGuard, patch: np.ndarray, point=(66, 46)):
        guard.bind(TargetKey(point=point, patch=patch, bounds=(54, 34, 78, 58), root=7))

    def test_unique_anchor_returns_fresh_point(self):
        patch = random_patch()
        guard = self.guard()
        self._bind_patch(guard, patch)
        frame = frame_with(patch, (60, 40))
        verdict = guard.check(self.view(frame_rgb=frame, frame_bounds=(0, 0, 128, 128), root=7))
        self.assertTrue(verdict.ok, verdict.reason)
        self.assertLessEqual(abs(verdict.point[0] - 66), 2)
        self.assertLessEqual(abs(verdict.point[1] - 46), 2)

    def test_ambiguous_identical_anchors_refuse(self):
        patch = random_patch()
        guard = self.guard()
        self._bind_patch(guard, patch)
        frame = frame_with(patch, (60, 40), (80, 40))
        verdict = guard.check(self.view(frame_rgb=frame, frame_bounds=(0, 0, 128, 128), root=7))
        self.assertReason(verdict, "ambiguous_identity")

    def test_missing_anchor_refuses(self):
        patch = random_patch()
        guard = self.guard()
        self._bind_patch(guard, patch)
        frame = frame_with(patch, (60, 90))  # outside the local search region
        verdict = guard.check(self.view(frame_rgb=frame, frame_bounds=(0, 0, 128, 128), root=7))
        self.assertReason(verdict, "target_missing")

    def test_anchor_requires_frame(self):
        guard = self.guard()
        self._bind_patch(guard, random_patch())
        verdict = guard.check(self.view(root=7))
        self.assertReason(verdict, "no_frame")

    def test_anchor_point_outside_frame_refuses(self):
        guard = self.guard()
        self._bind_patch(guard, random_patch())
        frame = frame_with(random_patch(), (10, 10), size=64)
        verdict = guard.check(self.view(frame_rgb=frame, frame_bounds=(0, 0, 64, 64), root=7))
        self.assertReason(verdict, "target_not_in_view")

    def test_anchor_moved_beyond_tolerance_refuses(self):
        patch = random_patch()
        guard = self.guard(max_anchor_drift_px=6)
        self._bind_patch(guard, patch, point=(66, 46))
        frame = frame_with(patch, (80, 40))  # moved 20 px right, still inside search
        verdict = guard.check(self.view(frame_rgb=frame, frame_bounds=(0, 0, 128, 128), root=7))
        self.assertReason(verdict, "anchor_moved")

    def test_flat_patch_is_invalid(self):
        patch = np.full((12, 12, 3), 90, np.uint8)
        guard = self.guard()
        self._bind_patch(guard, patch)
        frame = frame_with(random_patch(), (60, 40))
        verdict = guard.check(self.view(frame_rgb=frame, frame_bounds=(0, 0, 128, 128), root=7))
        self.assertReason(verdict, "invalid_patch")


class ExecutorCompositionTests(GuardBase):
    def test_guard_predicate_gates_executor_dispatch(self):
        from v2_executor import Executor, Step

        bus = instant_bus(self.clock)
        guard = TargetGuard(clock_ns=self.clock, sampler=lambda: self.view(
            candidates=(candidate("Save", (100, 100, 180, 140)),), root=7))
        guard.bind(TargetKey(point=(140, 120), label="Save",
                             bounds=(100, 100, 180, 140), root=7))
        sent = []
        step = Step(name="save", action=lambda: sent.append("click"),
                    stamp=bus.stamp(), expected_region=(100, 100, 180, 140),
                    root=7, target_ok=guard.check_ok)
        results = Executor(bus).run_queue([step])
        self.assertEqual([r.status for r in results], ["advanced"])
        self.assertEqual(sent, ["click"])

    def test_identity_refusal_blocks_dispatch(self):
        from v2_executor import Executor, Step

        bus = instant_bus(self.clock)
        guard = TargetGuard(clock_ns=self.clock, sampler=lambda: self.view(
            candidates=(candidate("Cancel", (200, 100, 280, 140)),), root=7))
        guard.bind(TargetKey(point=(140, 120), label="Save",
                             bounds=(100, 100, 180, 140), root=7))
        sent = []
        step = Step(name="save", action=lambda: sent.append("click"),
                    stamp=bus.stamp(), expected_region=(100, 100, 180, 140),
                    root=7, target_ok=guard.check_ok)
        results = Executor(bus).run_queue([step])
        self.assertEqual([(r.status, r.reason) for r in results], [("refused", "target")])
        self.assertEqual(sent, [])
        self.assertEqual(guard.last_verdict.reason, "target_missing")


class DualSignalTests(GuardBase):
    def test_both_signals_must_pass(self):
        patch = random_patch()
        guard = self.guard()
        guard.bind(TargetKey(point=(66, 46), label="Save", patch=patch,
                             bounds=(54, 34, 78, 58), root=7))
        # Label is unique, but the patch is absent: refuse rather than trust one signal.
        frame = frame_with(random_patch(99), (60, 40))
        view = self.view(candidates=(candidate("Save", (54, 34, 78, 58)),),
                         frame_rgb=frame, frame_bounds=(0, 0, 128, 128), root=7)
        self.assertReason(guard.check(view), "target_missing")

        frame = frame_with(patch, (60, 40))
        view = self.view(candidates=(candidate("Save", (54, 34, 78, 58)),),
                         frame_rgb=frame, frame_bounds=(0, 0, 128, 128), root=7)
        self.assertTrue(guard.check(view).ok)

    def test_disagreeing_signals_refuse(self):
        patch = random_patch()
        guard = self.guard(max_label_drift_px=10, max_anchor_drift_px=10,
                           cross_signal_px=4, search_pad_px=32)
        guard.bind(TargetKey(point=(50, 50), label="Save", patch=patch,
                             bounds=(44, 44, 56, 56), root=7))
        frame = frame_with(patch, (52, 44))  # patch center at 58, 50
        view = self.view(candidates=(candidate("Save", (44, 44, 56, 56)),),  # center 50, 50
                         frame_rgb=frame, frame_bounds=(0, 0, 128, 128), root=7)
        verdict = guard.check(view)
        self.assertReason(verdict, "signals_disagree")


if __name__ == "__main__":
    unittest.main()
