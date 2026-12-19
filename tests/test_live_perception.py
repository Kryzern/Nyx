"""Offline unit tests for live_perception.py (no API calls)."""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]

import asyncio
import io
import unittest

import numpy as np
from PIL import Image, ImageDraw

from live_perception import (
    ControlCandidate,
    FramePackager,
    FramePayload,
    LivePerceptionPipeline,
    ModelIntent,
    TargetGrounder,
    TokenBudgetMeter,
    map_atlas_point_to_screen,
)
from v2_contract import Observation, Rect, SceneEvent


def _make_test_jpeg(width: int = 800, height: int = 600) -> bytes:
    img = Image.new("RGB", (width, height), (30, 30, 40))
    draw = ImageDraw.Draw(img)
    draw.rectangle((100, 100, 220, 160), fill=(220, 60, 60))
    draw.rectangle((500, 300, 620, 360), fill=(60, 200, 80))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class FakeClock:
    def __init__(self, start_ns: int = 1_000_000_000) -> None:
        self.now_ns = start_ns

    def __call__(self) -> int:
        return self.now_ns

    def advance_ms(self, ms: int) -> None:
        self.now_ns += ms * 1_000_000


class FakeTransport:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.payloads: list[FramePayload] = []

    async def infer(self, payload: FramePayload) -> ModelIntent:
        self.payloads.append(payload)
        return await self.handler(payload)


class TestTokenBudgetMeter(unittest.TestCase):
    def test_rolling_window_and_budget(self) -> None:
        clock = FakeClock()
        meter = TokenBudgetMeter(budget_tpm=65_000, clock_ns=clock)
        self.assertTrue(meter.within_budget())

        meter.record(40_000)
        self.assertEqual(meter.tpm(), 40_000)
        self.assertEqual(meter.remaining(), 25_000)
        self.assertTrue(meter.within_budget())

        clock.advance_ms(30_000)
        meter.record(25_000)
        self.assertEqual(meter.tpm(), 65_000)
        self.assertFalse(meter.within_budget())

        # Advance past first entry's 60s window
        clock.advance_ms(31_000)
        self.assertEqual(meter.tpm(), 25_000)
        self.assertTrue(meter.within_budget())
        self.assertEqual(meter.total_tokens, 65_000)


class TestFramePackager(unittest.TestCase):
    def setUp(self) -> None:
        self.jpeg = _make_test_jpeg(800, 600)
        self.obs = Observation(
            timestamp_ns=1_000_000_000,
            scene_id=1,
            intent_id=1,
            bounds=(0, 0, 1600, 1200),  # 2x scaled screen vs 800x600 JPEG
            jpeg=self.jpeg,
            instruction="Click green box",
        )
        self.packager = FramePackager(overview_max_px=256, crop_pad_px=20)

    def test_change_crop_overview_produces_two_images(self) -> None:
        payload = self.packager.pack_change_crop_overview(
            self.obs,
            dirty_rects=((1000, 600, 1240, 720),),
        )
        self.assertEqual(payload.arm, "change_crop_overview")
        self.assertEqual(len(payload.images), 2)
        self.assertLessEqual(max(payload.image_size), 256)

    def test_stitched_atlas_maps_back_to_screen_pixels(self) -> None:
        r1: Rect = (200, 200, 440, 320)
        r2: Rect = (1000, 600, 1240, 720)
        payload = self.packager.pack_stitched_atlas(self.obs, dirty_rects=(r1, r2))
        self.assertEqual(payload.arm, "stitched_atlas")
        self.assertEqual(len(payload.images), 1)
        self.assertEqual(len(payload.tile_map), 2)

        # Center of second tile in atlas space should map near center of r2 in screen space
        atlas_rect2, screen_rect2 = payload.tile_map[1]
        ax = (atlas_rect2[0] + atlas_rect2[2]) // 2
        ay = (atlas_rect2[1] + atlas_rect2[3]) // 2
        mapped = map_atlas_point_to_screen((ax, ay), payload.tile_map)
        self.assertIsNotNone(mapped)
        assert mapped is not None
        self.assertTrue(screen_rect2[0] <= mapped[0] < screen_rect2[2])
        self.assertTrue(screen_rect2[1] <= mapped[1] < screen_rect2[3])

    def test_persistent_video_rate_limit(self) -> None:
        p1 = self.packager.pack_persistent_video(self.obs, last_sent_ns=None)
        self.assertIsNotNone(p1)
        too_soon = Observation(
            timestamp_ns=1_500_000_000,
            scene_id=2,
            intent_id=1,
            bounds=self.obs.bounds,
            jpeg=self.jpeg,
        )
        self.assertIsNone(
            self.packager.pack_persistent_video(too_soon, last_sent_ns=1_000_000_000)
        )
        ready = Observation(
            timestamp_ns=2_000_000_000,
            scene_id=3,
            intent_id=1,
            bounds=self.obs.bounds,
            jpeg=self.jpeg,
        )
        self.assertIsNotNone(
            self.packager.pack_persistent_video(ready, last_sent_ns=1_000_000_000)
        )


class TestTargetGrounder(unittest.TestCase):
    def setUp(self) -> None:
        self.grounder = TargetGrounder(proximity_px=40)

    def test_unique_label_snap_fixes_coarse_drift(self) -> None:
        candidates = (
            ControlCandidate(label="Save", bounds=(100, 100, 180, 140), source="uia"),
            ControlCandidate(label="Cancel", bounds=(200, 100, 280, 140), source="uia"),
        )
        intent = ModelIntent(scene_id=1, intent_id=1, target_label="Save", coarse_point=(125, 110))
        point, reason = self.grounder.snap_to_control(intent, candidates, (125, 110))
        self.assertEqual(point, (140, 120))
        self.assertEqual(reason, "unique_label_snap")

    def test_ambiguous_identical_labels_refuse(self) -> None:
        candidates = (
            ControlCandidate(label="Delete", bounds=(100, 100, 160, 140), source="uia"),
            ControlCandidate(label="Delete", bounds=(100, 160, 160, 200), source="uia"),
        )
        intent = ModelIntent(scene_id=1, intent_id=1, target_label="Delete")
        point, reason = self.grounder.snap_to_control(intent, candidates, None)
        self.assertIsNone(point)
        self.assertEqual(reason, "ambiguous_label_match")

    def test_visual_anchor_unique_vs_ambiguous_canvas_controls(self) -> None:
        # Create a 64x64 canvas with a distinctive 12x12 pattern
        rng = np.random.default_rng(42)
        patch = rng.integers(40, 230, size=(12, 12, 3), dtype=np.uint8)
        canvas = np.full((64, 64, 3), 20, dtype=np.uint8)
        canvas[10:22, 14:26] = patch

        pt, reason = TargetGrounder.match_visual_anchor(canvas, patch, bounds=(0, 0, 64, 64), stride=2)
        self.assertEqual(reason, "unique_visual_anchor")
        self.assertEqual(pt, (20, 16))

        # Place an identical copy elsewhere on the canvas -> must refuse!
        canvas[40:52, 42:54] = patch
        pt2, reason2 = TargetGrounder.match_visual_anchor(canvas, patch, bounds=(0, 0, 64, 64), stride=2)
        self.assertIsNone(pt2)
        self.assertEqual(reason2, "ambiguous_visual_anchor")


class TestLivePerceptionPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.jpeg = _make_test_jpeg(800, 600)
        self.obs = Observation(
            timestamp_ns=1_000_000_000,
            scene_id=5,
            intent_id=2,
            bounds=(0, 0, 800, 600),
            jpeg=self.jpeg,
            instruction="Click Export",
        )

    def test_decide_echoes_ids_and_snaps_to_uia(self) -> None:
        clock = FakeClock()

        async def handler(payload: FramePayload) -> ModelIntent:
            return ModelIntent(
                scene_id=payload.scene_id,
                intent_id=payload.intent_id,
                target_label="Export",
                coarse_point=(520, 310),
                expected_change_rect=(500, 300, 620, 360),
                first_output_ns=clock() + 5_000_000,
                tool_ns=clock() + 8_000_000,
                tokens=420,
            )

        candidates = (ControlCandidate(label="Export", bounds=(500, 300, 620, 360)),)
        pipeline = LivePerceptionPipeline(
            transport=FakeTransport(handler),
            arm="ordered_jpeg",
            candidate_provider=lambda _obs: candidates,
            clock_ns=clock,
        )
        decision = asyncio.run(pipeline.decide(self.obs))
        self.assertEqual(decision.scene_id, 5)
        self.assertEqual(decision.intent_id, 2)
        self.assertEqual(decision.point, (560, 330))
        self.assertEqual(decision.tokens, 420)
        self.assertEqual(pipeline.meter.tpm(), 420)
        self.assertIsNotNone(pipeline.last_intent)
        assert pipeline.last_intent is not None
        self.assertEqual(pipeline.last_intent.expected_change_rect, (500, 300, 620, 360))

    def test_override_invalidates_inflight_reply(self) -> None:
        clock = FakeClock()
        pipeline_holder: list[LivePerceptionPipeline] = []

        async def handler(payload: FramePayload) -> ModelIntent:
            # Simulate SceneBus.feed_override arriving while Live is thinking:
            # SceneBus increments intent_id BEFORE emitting, so event carries intent_id + 1.
            pipeline_holder[0].apply_event(
                SceneEvent(
                    timestamp_ns=clock(),
                    kind="override",
                    scene_id=payload.scene_id,
                    intent_id=payload.intent_id + 1,
                )
            )
            return ModelIntent(
                scene_id=payload.scene_id,
                intent_id=payload.intent_id,
                coarse_point=(560, 330),
                tokens=300,
            )

        pipeline = LivePerceptionPipeline(
            transport=FakeTransport(handler),
            arm="ordered_jpeg",
            clock_ns=clock,
        )
        pipeline_holder.append(pipeline)
        decision = asyncio.run(pipeline.decide(self.obs))
        self.assertIsNone(decision.point)
        self.assertEqual(pipeline.last_reason, "stale_model_reply")

    def test_fresh_observation_after_override_decides_normally(self) -> None:
        """Regression for #190: override bumps intent to N+1; fresh obs at N+1 must not be stale."""
        clock = FakeClock()

        async def handler(payload: FramePayload) -> ModelIntent:
            return ModelIntent(
                scene_id=payload.scene_id,
                intent_id=payload.intent_id,
                coarse_point=(560, 330),
                tokens=210,
            )

        pipeline = LivePerceptionPipeline(
            transport=FakeTransport(handler),
            arm="ordered_jpeg",
            clock_ns=clock,
        )
        # Override bumps intent from 2 -> 3 (event carries new generation 3)
        pipeline.apply_event(
            SceneEvent(timestamp_ns=clock(), kind="override", scene_id=5, intent_id=3)
        )
        # Pre-override observation at intent_id=2 is stale
        stale_dec = asyncio.run(pipeline.decide(self.obs))
        self.assertIsNone(stale_dec.point)
        self.assertEqual(pipeline.last_reason, "stale_observation")

        # Fresh observation at new intent_id=3 decides normally
        fresh_obs = Observation(
            timestamp_ns=clock(),
            scene_id=5,
            intent_id=3,
            bounds=self.obs.bounds,
            jpeg=self.obs.jpeg,
            instruction=self.obs.instruction,
        )
        fresh_dec = asyncio.run(pipeline.decide(fresh_obs))
        self.assertEqual(fresh_dec.point, (560, 330))
        self.assertEqual(fresh_dec.intent_id, 3)

    def test_commit_barrier_requires_explicit_authorization(self) -> None:
        clock = FakeClock()

        async def handler(payload: FramePayload) -> ModelIntent:
            return ModelIntent(
                scene_id=payload.scene_id,
                intent_id=payload.intent_id,
                coarse_point=(560, 330),
                commit_barrier=True,
                tokens=250,
            )

        pipeline = LivePerceptionPipeline(
            transport=FakeTransport(handler),
            arm="ordered_jpeg",
            clock_ns=clock,
        )
        d1 = asyncio.run(pipeline.decide(self.obs))
        self.assertIsNone(d1.point)
        self.assertEqual(pipeline.last_reason, "commit_barrier_unauthorized")

        pipeline.authorize_commit_barrier(self.obs.intent_id)
        d2 = asyncio.run(pipeline.decide(self.obs))
        self.assertEqual(d2.point, (560, 330))

    def test_roi_crop_refinement_maps_to_screen(self) -> None:
        clock = FakeClock()
        calls = 0

        async def handler(payload: FramePayload) -> ModelIntent:
            nonlocal calls
            calls += 1
            if not payload.is_crop_refinement:
                return ModelIntent(
                    scene_id=payload.scene_id,
                    intent_id=payload.intent_id,
                    request_crop=(500, 300, 620, 360),
                    tokens=260,
                )
            # Return center of the sharp ROI crop in image space
            cx = payload.image_size[0] // 2
            cy = payload.image_size[1] // 2
            return ModelIntent(
                scene_id=payload.scene_id,
                intent_id=payload.intent_id,
                coarse_point=(cx, cy),
                point_space="image",
                tokens=180,
            )

        transport = FakeTransport(handler)
        pipeline = LivePerceptionPipeline(
            transport=transport,
            arm="change_crop_overview",
            clock_ns=clock,
        )
        decision = asyncio.run(pipeline.decide(self.obs))
        self.assertEqual(calls, 2)
        self.assertEqual(decision.tokens, 440)
        self.assertIsNotNone(decision.point)
        assert decision.point is not None
        self.assertTrue(500 <= decision.point[0] <= 620)
        self.assertTrue(300 <= decision.point[1] <= 360)

    def test_tpm_budget_exceeded_abstains(self) -> None:
        clock = FakeClock()
        meter = TokenBudgetMeter(budget_tpm=500, clock_ns=clock)
        meter.record(500)

        async def handler(payload: FramePayload) -> ModelIntent:
            raise AssertionError("Transport must not be called when over TPM budget")

        pipeline = LivePerceptionPipeline(
            transport=FakeTransport(handler),
            meter=meter,
            clock_ns=clock,
        )
        decision = asyncio.run(pipeline.decide(self.obs))
        self.assertIsNone(decision.point)
        self.assertEqual(pipeline.last_reason, "tpm_budget_exceeded")

    def test_revealbench_wiring_integration(self) -> None:
        import revealbench

        async def synthetic_green_transport(payload: FramePayload) -> ModelIntent:
            with Image.open(io.BytesIO(payload.images[0])) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.int16)
            # Detect pure green square in RGB (green dominates red and blue; ignores spinner/decoy)
            ys, xs = np.where((arr[:, :, 1] > 170) & (arr[:, :, 1] - arr[:, :, 0] > 80) & (arr[:, :, 1] - arr[:, :, 2] > 80))
            if len(xs) == 0:
                return ModelIntent(
                    scene_id=payload.scene_id,
                    intent_id=payload.intent_id,
                    coarse_point=None,
                    tokens=120,
                )
            return ModelIntent(
                scene_id=payload.scene_id,
                intent_id=payload.intent_id,
                coarse_point=(int(xs.mean()), int(ys.mean())),
                point_space="image",
                tokens=250,
            )

        for busy in (False, True):
            for arm in ("ordered_jpeg", "change_crop_overview"):
                pipeline = LivePerceptionPipeline(
                    transport=FakeTransport(synthetic_green_transport),
                    arm=arm,
                )

                async def _run_all() -> list[dict]:
                    return [
                        row
                        async for row in revealbench.run(
                            pipeline.decide,
                            seed=42,
                            count=6,
                            delay_ms=(1, 5),
                            busy=busy,
                        )
                    ]

                rows = asyncio.run(_run_all())
                self.assertEqual(len(rows), 6)
                for row in rows:
                    self.assertFalse(row["premature"], f"Premature click on arm={arm}, busy={busy}: {row}")
                    self.assertEqual(row["status"], "correct", f"Failed on arm={arm}, busy={busy}: {row}")
                    self.assertIsNotNone(row["sent_ns"])
                    self.assertEqual(row["tokens"], 250)

    def test_window_scope_and_ambient_mask_filter_busy_desktop(self) -> None:
        clock = FakeClock()
        received: list[FramePayload] = []

        async def handler(payload: FramePayload) -> ModelIntent:
            received.append(payload)
            # Return center of the scoped overview image in image space
            cx = payload.image_size[0] // 2
            cy = payload.image_size[1] // 2
            return ModelIntent(
                scene_id=payload.scene_id,
                intent_id=payload.intent_id,
                coarse_point=(cx, cy),
                point_space="image",
                tokens=200,
            )

        pipeline = LivePerceptionPipeline(
            transport=FakeTransport(handler),
            arm="change_crop_overview",
            clock_ns=clock,
        )
        # Scope to target window (400, 200, 760, 500) and mask a ticking 94x22 ambient widget
        pipeline.set_window_scope((400, 200, 760, 500))
        pipeline.add_ambient_mask((410, 210, 504, 232))

        # Feed busy-desktop dirty rects: one outside window, one inside ambient mask, one real change
        pipeline.apply_event(
            SceneEvent(
                timestamp_ns=clock(),
                kind="dirty",
                scene_id=self.obs.scene_id,
                intent_id=self.obs.intent_id,
                rects=(
                    (10, 10, 100, 60),       # outside target window -> dropped
                    (412, 212, 500, 230),    # inside ambient mask -> dropped
                    (520, 310, 600, 350),    # inside target window -> kept
                ),
            )
        )

        decision = asyncio.run(pipeline.decide(self.obs))
        self.assertEqual(len(received), 1)
        payload = received[0]
        self.assertEqual(payload.bounds, (400, 200, 760, 500))
        # Only the real in-window dirty rect survives (padded and clamped to window scope)
        self.assertEqual(len(payload.changed_rects), 1)
        self.assertEqual(len(payload.images), 2)
        # Center of window scope (400..760, 200..500) maps back to primary-screen (580, 350)
        self.assertIsNotNone(decision.point)
        assert decision.point is not None
        self.assertAlmostEqual(decision.point[0], 580, delta=3)
        self.assertAlmostEqual(decision.point[1], 350, delta=3)

    def test_window_scope_outside_obs_bounds_abstains(self) -> None:
        async def handler(_payload: FramePayload) -> ModelIntent:
            raise AssertionError("Transport must not be called when window_scope is outside obs.bounds")

        pipeline = LivePerceptionPipeline(
            transport=FakeTransport(handler),
            arm="change_crop_overview",
        )
        pipeline.set_window_scope((2000, 0, 2600, 400))
        decision = asyncio.run(pipeline.decide(self.obs))
        self.assertIsNone(decision.point)
        self.assertEqual(pipeline.last_reason, "window_out_of_bounds")

    def test_large_dirty_union_falls_back_to_single_frame(self) -> None:
        packager = FramePackager(overview_max_px=256, crop_pad_px=10, max_crop_area_ratio=0.55)
        # Two opposite-corner dirty rects whose union covers almost the whole 800x600 frame
        payload = packager.pack_change_crop_overview(
            self.obs,
            dirty_rects=((10, 10, 60, 60), (740, 540, 790, 590)),
        )
        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual(len(payload.images), 1)
        self.assertEqual(payload.image_size, (800, 600))

    def test_unmetered_calls_tracked(self) -> None:
        clock = FakeClock()
        meter = TokenBudgetMeter(budget_tpm=65_000, clock_ns=clock)
        self.assertEqual(meter.unmetered_calls, 0)
        meter.record(None)
        meter.record(None)
        meter.record(300)
        self.assertEqual(meter.unmetered_calls, 2)
        self.assertEqual(meter.tpm(), 300)


if __name__ == "__main__":
    unittest.main()
