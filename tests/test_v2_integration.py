"""Step (b) of Decision #83: End-to-end offline integration tests for Slipstream V2.

Wires together:
- v2_contract (Observation, Decision, SceneEvent)
- os_events (SceneBus)
- live_perception (LivePerceptionPipeline, FramePackager, TargetGrounder, TokenBudgetMeter)
- v2_live_adapter (GeminiLiveTransport)
- v2_executor (Executor, Step)
- vad_halt (halt_on_speech)
- revealbench (plain and busy=True arms)

100% offline: no network, no Gemini API calls, no real desktop input, no mic.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]

import asyncio
import io
import itertools
import threading
import types
import unittest

import numpy as np
from PIL import Image

import revealbench
from live_perception import ControlCandidate, FramePayload, LivePerceptionPipeline, ModelIntent
from os_events import SceneBus
from target_identity import LiveTargetView, TargetGuard, TargetKey
from v2_contract import Decision, Observation, Rect
from v2_executor import Executor, Step
from v2_live_adapter import GeminiLiveTransport
from vad_halt import halt_on_speech


_CALL_IDS = itertools.count(1)   # the real server never reuses a call id


def _ns(**kwargs):
    return types.SimpleNamespace(**kwargs)


class SyntheticGreenLiveSession:
    """Duck-typed offline Gemini Live session that detects the revealbench green square."""

    def __init__(self, *, commit_barrier: bool = False) -> None:
        self._last_jpeg: bytes | None = None
        self._commit_barrier = commit_barrier

    async def send_client_content(self, *, turns, turn_complete=True):
        parts = turns.get("parts", [])
        for part in parts:
            inline = part.get("inline_data")
            if inline and inline.get("mime_type") == "image/jpeg":
                self._last_jpeg = inline["data"]
                break

    async def send_realtime_input(self, **kwargs):
        vid = kwargs.get("video")
        if vid and vid.get("mime_type") == "image/jpeg":
            self._last_jpeg = vid["data"]

    async def receive(self):
        assert self._last_jpeg is not None
        with Image.open(io.BytesIO(self._last_jpeg)) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.int16)
        h, w = arr.shape[:2]
        # Pure green dominates both red and blue (ignores grey spinner & near-green decoy)
        ys, xs = np.where(
            (arr[:, :, 1] > 170)
            & (arr[:, :, 1] - arr[:, :, 0] > 80)
            & (arr[:, :, 1] - arr[:, :, 2] > 80)
        )
        if len(xs) == 0:
            yield _ns(
                server_content=None,
                tool_call=_ns(
                    function_calls=[
                        _ns(id=f"call-abstain-{next(_CALL_IDS)}", name="act", args={"abstain": True})
                    ]
                ),
                usage_metadata=_ns(total_token_count=140),
            )
            return

        nx = int(round((float(xs.mean()) / max(1, w - 1)) * 1000))
        ny = int(round((float(ys.mean()) / max(1, h - 1)) * 1000))
        yield _ns(
            server_content=None,
            tool_call=_ns(
                function_calls=[
                    _ns(
                        id=f"call-click-{next(_CALL_IDS)}",
                        name="act",
                        args={
                            "x": nx,
                            "y": ny,
                            "point_space": "image",
                            "commit_barrier": self._commit_barrier,
                        },
                    )
                ]
            ),
            usage_metadata=_ns(total_token_count=260),
        )


def _tone_block(amp: float, samples: int = 320) -> bytes:
    t = np.arange(samples, dtype=np.float64)
    pcm = (amp * np.sin(2 * np.pi * 440 * t / 16000.0)).astype(np.int16)
    return pcm.tobytes()


class TestV2EndToEndIntegration(unittest.TestCase):
    def test_revealbench_plain_and_busy_through_bus_pipeline_and_executor(self) -> None:
        for busy in (False, True):
            for arm in ("ordered_jpeg", "change_crop_overview"):
                bus = SceneBus()
                bus.set_capturing(True)
                session = SyntheticGreenLiveSession()
                transport = GeminiLiveTransport(session)
                pipeline = LivePerceptionPipeline(transport=transport, arm=arm)
                bus.subscribe(pipeline.apply_event)
                executor = Executor(bus)

                async def decide_and_execute(obs: Observation) -> Decision:
                    # Sync SceneBus stamp with observation and run perception
                    stamp = bus.stamp()
                    aligned_obs = Observation(
                        timestamp_ns=obs.timestamp_ns,
                        scene_id=stamp.scene_id,
                        intent_id=stamp.intent_id,
                        bounds=obs.bounds,
                        jpeg=obs.jpeg,
                        instruction=obs.instruction,
                    )
                    dec = await pipeline.decide(aligned_obs)
                    if dec.point is None:
                        return Decision(
                            scene_id=obs.scene_id,
                            intent_id=obs.intent_id,
                            point=None,
                            sent_ns=dec.sent_ns,
                            first_output_ns=dec.first_output_ns,
                            tool_ns=dec.tool_ns,
                            tokens=dec.tokens,
                        )

                    px, py = dec.point
                    expected: Rect = (
                        max(0, px - 30),
                        max(0, py - 30),
                        min(obs.bounds[2], px + 30),
                        min(obs.bounds[3], py + 30),
                    )
                    dispatched: list[tuple[int, int]] = []

                    def fake_click() -> None:
                        dispatched.append((px, py))
                        # Post expected in-region dirty rect shortly after dispatch lands
                        def _emit() -> None:
                            bus.feed_dirty([expected])

                        timer = threading.Timer(0.005, _emit)
                        timer.daemon = True
                        timer.start()

                    res = await executor.aexecute(
                        Step(
                            name=f"click_{obs.scene_id}",
                            action=fake_click,
                            stamp=stamp,
                            expected_region=expected,
                            evidence_timeout_ms=250.0,
                        )
                    )
                    point = dispatched[0] if res.status == "advanced" else None
                    return Decision(
                        scene_id=obs.scene_id,
                        intent_id=obs.intent_id,
                        point=point,
                        sent_ns=dec.sent_ns,
                        first_output_ns=dec.first_output_ns,
                        tool_ns=dec.tool_ns,
                        tokens=dec.tokens,
                    )

                async def _run() -> list[dict]:
                    return [
                        row
                        async for row in revealbench.run(
                            decide_and_execute,
                            seed=42,
                            count=6,
                            delay_ms=(1, 5),
                            busy=busy,
                        )
                    ]

                rows = asyncio.run(_run())
                self.assertEqual(len(rows), 6)
                for row in rows:
                    self.assertFalse(row["premature"], f"Premature click arm={arm} busy={busy}: {row}")
                    self.assertEqual(row["status"], "correct", f"Failed arm={arm} busy={busy}: {row}")
                    self.assertEqual(row["pre_tokens"], 140)
                    self.assertEqual(row["tokens"], 260)
                self.assertEqual(pipeline.meter.unmetered_calls, 0)
                self.assertGreater(pipeline.meter.total_tokens, 0)

    def test_speech_onset_vad_freezes_executor_and_invalidates_pipeline(self) -> None:
        bus = SceneBus()
        bus.set_capturing(True)
        session = SyntheticGreenLiveSession()
        pipeline = LivePerceptionPipeline(transport=GeminiLiveTransport(session), arm="ordered_jpeg")
        bus.subscribe(pipeline.apply_event)
        executor = Executor(bus)
        det = halt_on_speech(bus, onset_ms=60)

        stamp = bus.stamp()
        executed: list[str] = []
        steps = [
            Step("s1", lambda: executed.append("s1"), stamp=stamp, expected_region=(10, 10, 50, 50)),
            Step("s2", lambda: executed.append("s2"), stamp=stamp, expected_region=(60, 60, 100, 100)),
        ]

        # Feed 4 loud 20 ms speech blocks (80 ms >= 60 ms onset_ms) -> triggers bus.halt("speech")
        t = bus.clock()
        fired = False
        for i in range(4):
            if det.mic(_tone_block(4000.0), ts=t + i * 20_000_000):
                fired = True
        self.assertTrue(fired)

        results = executor.run_queue(steps)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].status, "refused")
        self.assertEqual(results[0].reason, "intent")
        self.assertEqual(executed, [])

        # Pipeline must also reject an observation stamped before the speech halt
        buf = io.BytesIO()
        Image.new("RGB", (200, 150), (30, 30, 30)).save(buf, format="JPEG")
        stale_obs = Observation(
            timestamp_ns=stamp.timestamp_ns,
            scene_id=stamp.scene_id,
            intent_id=stamp.intent_id,
            bounds=(0, 0, 200, 150),
            jpeg=buf.getvalue(),
            instruction="Click",
        )
        dec = asyncio.run(pipeline.decide(stale_obs))
        self.assertIsNone(dec.point)
        self.assertEqual(pipeline.last_reason, "stale_observation")

    def test_surprise_dirty_rect_outside_region_halts_queue(self) -> None:
        # Contract change (review #210, MuseEmber): the post-evidence recheck
        # is intent-only. A scene bump after dispatch is the click's own
        # consequence (e.g. a result display outside the evidence region
        # racing the in-region paint); it must not negate a landed click.
        # The queue still freezes: step 2 carries the old stamp and refuses
        # on the full pre-dispatch scene check.
        bus = SceneBus()
        bus.set_capturing(True)
        executor = Executor(bus)
        stamp = bus.stamp()
        executed: list[str] = []

        def action_with_surprise_dialog() -> None:
            executed.append("s1")
            def _emit() -> None:
                # Expected region changes AND a surprise dialog appears outside it
                bus.feed_dirty([(110, 110, 150, 150), (700, 400, 820, 460)])

            timer = threading.Timer(0.005, _emit)
            timer.daemon = True
            timer.start()

        steps = [
            Step(
                "s1",
                action_with_surprise_dialog,
                stamp=stamp,
                expected_region=(100, 100, 160, 160),
                evidence_timeout_ms=200.0,
            ),
            Step("s2", lambda: executed.append("s2"), stamp=stamp, expected_region=(200, 200, 260, 260)),
        ]
        results = executor.run_queue(steps)
        # s1 landed with in-region evidence and unchanged intent: advanced.
        # s2's pre-dispatch full check sees the bumped scene: refused.
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].status, "advanced")
        self.assertEqual(results[1].status, "refused")
        self.assertEqual(results[1].reason, "scene")
        self.assertEqual(executed, ["s1"])

    def test_hover_only_repaint_during_approach_does_not_count_as_click_evidence(self) -> None:
        bus = SceneBus()
        bus.set_capturing(True)
        executor = Executor(bus)
        region: Rect = (100, 100, 160, 160)
        events: list[str] = []

        def hover_move() -> None:
            events.append("approach")
            # Moving pointer over button triggers hover highlight inside expected_region
            bus.feed_dirty([region])

        def ignored_click() -> None:
            events.append("click")
            # App ignores click -> zero dirty rects after click

        stamp = bus.stamp()
        res = executor.execute(
            Step(
                name="click_ignored_after_hover",
                approach=hover_move,
                action=ignored_click,
                stamp=stamp,
                expected_region=region,
                approach_settle_ms=30.0,
                approach_ceiling_ms=80.0,
                evidence_timeout_ms=40.0,
            )
        )
        self.assertEqual(events, ["approach", "click"])
        self.assertEqual(res.status, "no_evidence")
        self.assertEqual(res.reason, "timeout")

    def test_commit_barrier_blocks_before_executor_until_authorized(self) -> None:
        bus = SceneBus()
        bus.set_capturing(True)
        session = SyntheticGreenLiveSession(commit_barrier=True)
        pipeline = LivePerceptionPipeline(transport=GeminiLiveTransport(session), arm="ordered_jpeg")
        bus.subscribe(pipeline.apply_event)
        executor = Executor(bus)

        # Render a green square so the synthetic Live session returns a point + commit_barrier=True
        img = Image.new("RGB", (200, 150), (30, 30, 30))
        arr = np.asarray(img).copy()
        arr[50:90, 80:120] = (20, 220, 20)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG")

        stamp = bus.stamp()
        obs = Observation(
            timestamp_ns=stamp.timestamp_ns,
            scene_id=stamp.scene_id,
            intent_id=stamp.intent_id,
            bounds=(0, 0, 200, 150),
            jpeg=buf.getvalue(),
            instruction="Delete file",
        )
        dispatched: list[tuple[int, int]] = []
        d_blocked = asyncio.run(pipeline.decide(obs))
        self.assertIsNone(d_blocked.point)
        self.assertEqual(pipeline.last_reason, "commit_barrier_unauthorized")
        self.assertEqual(dispatched, [])

        pipeline.authorize_commit_barrier(stamp.intent_id)
        d_allowed = asyncio.run(pipeline.decide(obs))
        self.assertIsNotNone(d_allowed.point)
        assert d_allowed.point is not None

        region: Rect = (70, 40, 130, 100)

        def _dispatch() -> None:
            dispatched.append(d_allowed.point)
            t = threading.Timer(0.005, lambda: bus.feed_dirty([region]))
            t.daemon = True
            t.start()

        res = executor.execute(
            Step(
                name="authorized_delete",
                action=_dispatch,
                stamp=stamp,
                expected_region=region,
                evidence_timeout_ms=200.0,
            )
        )
        self.assertEqual(res.status, "advanced")
        self.assertEqual(len(dispatched), 1)

    def test_pre_dispatch_staleness_from_surprise_dirty_dialog_and_halt(self) -> None:
        bus = SceneBus()
        bus.set_capturing(True)
        session = SyntheticGreenLiveSession()
        pipeline = LivePerceptionPipeline(transport=GeminiLiveTransport(session), arm="ordered_jpeg")
        bus.subscribe(pipeline.apply_event)
        executor = Executor(bus)

        img = Image.new("RGB", (200, 150), (30, 30, 30))
        arr = np.asarray(img).copy()
        arr[50:90, 80:120] = (20, 220, 20)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG")
        jpeg = buf.getvalue()

        # Case A: surprise dirty rect arrives between decide() and execute()
        stamp_a = bus.stamp()
        dec_a = asyncio.run(
            pipeline.decide(
                Observation(stamp_a.timestamp_ns, stamp_a.scene_id, stamp_a.intent_id, (0, 0, 200, 150), jpeg, "Click")
            )
        )
        self.assertIsNotNone(dec_a.point)
        bus.feed_dirty([(0, 0, 40, 40)])  # unexpected change before dispatch
        ran_a = []
        res_a = executor.execute(
            Step("a", lambda: ran_a.append(1), stamp=stamp_a, expected_region=(70, 40, 130, 100))
        )
        self.assertEqual(res_a.status, "refused")
        self.assertEqual(res_a.reason, "scene")
        self.assertEqual(ran_a, [])

        # Case B: delayed top-level dialog (feed_window) arrives after step 1, invalidating queued step 2
        stamp_b = bus.stamp()
        ran_b = []

        def _step1() -> None:
            ran_b.append("s1")
            t = threading.Timer(0.005, lambda: bus.feed_dirty([(70, 40, 130, 100)]))
            t.daemon = True
            t.start()

        r1 = executor.execute(
            Step("s1", _step1, stamp=stamp_b, expected_region=(70, 40, 130, 100), root=101, evidence_timeout_ms=200.0)
        )
        self.assertEqual(r1.status, "advanced")
        bus.feed_window(hwnd=999, root=999, foreground=True)  # delayed dialog pops up
        r2 = executor.execute(
            Step("s2", lambda: ran_b.append("s2"), stamp=stamp_b, expected_region=(70, 40, 130, 100), root=101)
        )
        self.assertEqual(r2.status, "refused")
        self.assertEqual(r2.reason, "scene")
        self.assertEqual(ran_b, ["s1"])

        # Case C: bus.halt() arrives between decide() and execute()
        stamp_c = bus.stamp()
        dec_c = asyncio.run(
            pipeline.decide(
                Observation(stamp_c.timestamp_ns, stamp_c.scene_id, stamp_c.intent_id, (0, 0, 200, 150), jpeg, "Click")
            )
        )
        self.assertIsNotNone(dec_c.point)
        bus.halt("speech")
        ran_c = []
        res_c = executor.execute(
            Step("c", lambda: ran_c.append(1), stamp=stamp_c, expected_region=(70, 40, 130, 100))
        )
        self.assertEqual(res_c.status, "refused")
        self.assertEqual(res_c.reason, "intent")
        self.assertEqual(ran_c, [])

    def test_target_guard_end_to_end_positive_and_negative_seam(self) -> None:
        bus = SceneBus()
        bus.set_capturing(True)
        session = SyntheticGreenLiveSession()
        save_box: Rect = (80, 50, 120, 90)
        save_cand = ControlCandidate(label="Save", bounds=save_box, source="uia")
        pipeline = LivePerceptionPipeline(
            transport=GeminiLiveTransport(session),
            arm="ordered_jpeg",
            candidate_provider=lambda _obs: (save_cand,),
        )
        bus.subscribe(pipeline.apply_event)
        executor = Executor(bus)

        img = Image.new("RGB", (200, 150), (30, 30, 30))
        arr = np.asarray(img).copy()
        arr[50:90, 80:120] = (20, 220, 20)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG")

        stamp = bus.stamp()
        obs = Observation(
            timestamp_ns=stamp.timestamp_ns,
            scene_id=stamp.scene_id,
            intent_id=stamp.intent_id,
            bounds=(0, 0, 200, 150),
            jpeg=buf.getvalue(),
            instruction="Click Save",
        )
        dec = asyncio.run(pipeline.decide(obs))
        self.assertEqual(dec.point, (100, 70))

        # Live view starts unique (passes), then becomes duplicated (must fail closed)
        current_cands: list[ControlCandidate] = [save_cand]
        guard = TargetGuard(
            sampler=lambda: LiveTargetView(
                timestamp_ns=bus.clock(),
                candidates=tuple(current_cands),
                root=101,
            )
        )
        guard.bind(TargetKey(point=dec.point, label="Save", bounds=save_box, root=101))

        dispatched: list[str] = []

        def _ok_dispatch() -> None:
            dispatched.append("ok")
            t = threading.Timer(0.005, lambda: bus.feed_dirty([save_box]))
            t.daemon = True
            t.start()

        res_ok = executor.execute(
            Step(
                name="save_ok",
                action=_ok_dispatch,
                stamp=stamp,
                expected_region=save_box,
                root=101,
                target_ok=guard.check_ok,
                evidence_timeout_ms=200.0,
            )
        )
        self.assertEqual(res_ok.status, "advanced")
        self.assertEqual(dispatched, ["ok"])

        # Now duplicate "Save" appears in fresh view -> TargetGuard refuses, action never runs
        current_cands.append(ControlCandidate(label="Save", bounds=(130, 50, 170, 90), source="uia"))
        stamp2 = bus.stamp()
        res_dup = executor.execute(
            Step(
                name="save_dup",
                action=lambda: dispatched.append("should_not_run"),
                stamp=stamp2,
                expected_region=save_box,
                root=101,
                target_ok=guard.check_ok,
            )
        )
        self.assertEqual(res_dup.status, "refused")
        self.assertEqual(res_dup.reason, "target")
        self.assertEqual(dispatched, ["ok"])


if __name__ == "__main__":
    unittest.main()
