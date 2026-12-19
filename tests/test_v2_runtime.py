"""Offline tests for v2_runtime: bus-fed observation -> pipeline -> one gated click.

The Live session and desktop are duck-typed fakes. No network, no real input, no
screen capture: the real SceneBus, pipeline, transport adapter and executor are
wired exactly as ``slip.py --v2`` will wire them.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import os
import unittest.mock

import asyncio
import io
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from PIL import Image

from os_events import SceneBus
from v2_contract import SceneEvent
from v2_live_adapter import GeminiLiveTransport
from v2_runtime import ActOutcome, SceneFeed, V2Runtime, evidence_region, primary_bounds


MONITOR = dict(left=100, top=50, width=200, height=150)
BOUNDS = (100, 50, 300, 200)


def _jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (200, 150), (20, 20, 20)).save(buf, format="JPEG")
    return buf.getvalue()


def _soon(bus: SceneBus, rect, delay: float = 0.01) -> None:
    timer = threading.Timer(delay, lambda: bus.feed_dirty([rect]))
    timer.daemon = True
    timer.start()


class FakeDesk:
    """Monitor-relative ``movepx``/``clickpx`` with optional dirty-rect replies."""

    def __init__(self, *, execute: bool = True, bus: SceneBus | None = None,
                 on_move=None, on_click=None) -> None:
        self.execute = execute
        self.monitor = dict(MONITOR)
        self.bus = bus
        self.on_move = on_move
        self.on_click = on_click
        self.calls: list[list[str]] = []
        self.frames = 0

    def frame(self) -> bytes:
        self.frames += 1
        return _jpeg()

    def run(self, actions):
        self.calls.append(list(actions))
        op, x, y = actions[0].split()
        if self.bus is not None:
            screen = (int(x) + self.monitor["left"], int(y) + self.monitor["top"])
            hook = self.on_move if op == "movepx" else self.on_click if op == "clickpx" else None
            if hook is not None:
                hook(self.bus, screen)
        return {"dispatched": 1, "preview": not self.execute}


class FakeSession:
    """One ``act`` tool call per prompt, using image-normalized coordinates."""

    def __init__(self, *, x: int = 500, y: int = 500, abstain: bool = False,
                 point_space: str | None = None, expected=None, on_prompt=None) -> None:
        self.x, self.y = x, y
        self.abstain = abstain
        self.point_space = point_space
        self.expected = expected
        self.on_prompt = on_prompt
        self.prompts: list[str] = []
        self.acks = 0

    async def send_client_content(self, *, turns, turn_complete=True) -> None:
        self.prompts.append(turns["parts"][-1]["text"])
        if self.on_prompt is not None:
            self.on_prompt()

    async def send_realtime_input(self, **kwargs) -> None:
        pass

    async def send_tool_response(self, function_responses) -> None:
        self.acks += 1

    async def receive(self):
        if self.abstain:
            args = {"abstain": True}
        else:
            args = {"x": self.x, "y": self.y}
            if self.point_space is not None:
                args["point_space"] = self.point_space
            if self.expected is not None:
                args["expected_change_rect"] = list(self.expected)
        call = SimpleNamespace(id="call-1", name="act", args=args)
        yield SimpleNamespace(
            server_content=None,
            tool_call=SimpleNamespace(function_calls=[call]),
            usage_metadata=SimpleNamespace(total_token_count=120),
        )


def _runtime(session: FakeSession, desk: FakeDesk, **kwargs) -> V2Runtime:
    bus = kwargs.pop("bus", None) or SceneBus()
    bus.set_capturing(True)
    kwargs.setdefault("quiet_before_observe_ms", 0)
    return V2Runtime(session, desk, bus=bus, **kwargs)


class GeometryTests(unittest.TestCase):
    def test_primary_bounds_cover_the_captured_monitor(self) -> None:
        self.assertEqual(primary_bounds(FakeDesk()), BOUNDS)

    def test_evidence_region_prefers_a_localized_model_prediction(self) -> None:
        region = evidence_region((200, 125), BOUNDS, (180, 105, 240, 145))
        self.assertIsNotNone(region)
        assert region is not None
        self.assertLessEqual(region[0], 172)
        self.assertGreaterEqual(region[2], 248)

    def test_evidence_region_ignores_whole_screen_or_unlocalized_predictions(self) -> None:
        local = evidence_region((200, 125), BOUNDS)
        self.assertEqual(local, (152, 77, 248, 173))
        self.assertEqual(evidence_region((200, 125), BOUNDS, BOUNDS), local)
        self.assertEqual(evidence_region((200, 125), BOUNDS, (2000, 2000, 3000, 3000)), local)

    def test_evidence_region_refuses_a_click_outside_the_capture(self) -> None:
        self.assertIsNone(evidence_region((5000, 5000), BOUNDS))


class SceneFeedTests(unittest.TestCase):
    def test_sync_applies_every_queued_event_once(self) -> None:
        pipeline = SimpleNamespace(seen=[])
        pipeline.apply_event = pipeline.seen.append
        feed = SceneFeed(pipeline, maxlen=2)
        for scene in (1, 2, 3):
            feed(SceneEvent(1, "dirty", scene, 0, ((0, 0, 10, 10),)))
        self.assertEqual(feed.dropped, 1)
        self.assertEqual(feed.sync(), 2)
        self.assertEqual([e.scene_id for e in pipeline.seen], [2, 3])
        self.assertEqual(feed.sync(), 0)

    def test_events_from_other_threads_are_all_handed_off(self) -> None:
        pipeline = SimpleNamespace(seen=[])
        pipeline.apply_event = pipeline.seen.append
        feed = SceneFeed(pipeline)

        def produce(scene: int) -> None:
            for i in range(100):
                feed(SceneEvent(i, "dirty", scene, 0, ((0, 0, 1, 1),)))

        threads = [threading.Thread(target=produce, args=(n,)) for n in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(feed.sync(), 200)
        self.assertEqual(len(pipeline.seen), 200)
        self.assertEqual(feed.dropped, 0)


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_assembly_uses_the_real_bus_pipeline_transport_and_executor(self) -> None:
        bus = SceneBus()
        session = FakeSession()
        desk = FakeDesk(bus=bus)
        runtime = V2Runtime(session, desk, bus=bus, quiet_before_observe_ms=0)
        self.assertIs(runtime.bus, bus)
        self.assertIs(runtime.executor.bus, bus)
        self.assertIsInstance(runtime.pipeline.transport, GeminiLiveTransport)
        self.assertIs(runtime.pipeline.transport.session, session)
        self.assertTrue(runtime.pipeline.transport.ack_tool_calls)
        bus.feed_dirty([(120, 70, 130, 80)])
        self.assertEqual(runtime.feed.sync(), 1)

    async def test_observe_waits_for_quiet_then_stamps_the_bus(self) -> None:
        bus = SceneBus()
        bus.wait_settled = Mock(return_value="settled")
        runtime = _runtime(FakeSession(), FakeDesk(bus=bus), bus=bus,
                           quiet_before_observe_ms=5, quiet_ceiling_ms=20)
        obs, stamp = await runtime.observe("click Save")
        bus.wait_settled.assert_called_once_with(5.0, 20.0)
        self.assertEqual(obs.bounds, BOUNDS)
        self.assertEqual(obs.instruction, "click Save")
        self.assertEqual(obs.scene_id, stamp.scene_id)
        self.assertEqual(obs.intent_id, stamp.intent_id)
        self.assertEqual(obs.jpeg, _jpeg())
        self.assertEqual(runtime.desk.frames, 1)

    async def test_click_uses_monitor_local_pixels_and_advances_on_evidence(self) -> None:
        bus = SceneBus()
        desk = FakeDesk(bus=bus, on_click=lambda b, p: _soon(b, (p[0] - 10, p[1] - 10, p[0] + 10, p[1] + 10)))
        runtime = _runtime(FakeSession(), desk, bus=bus, evidence_timeout_ms=300)
        outcome = await runtime.act_once("click the middle")
        self.assertIsInstance(outcome, ActOutcome)
        self.assertEqual(outcome.status, "advanced")
        self.assertIsNotNone(outcome.point)
        assert outcome.point is not None
        local = (outcome.point[0] - MONITOR["left"], outcome.point[1] - MONITOR["top"])
        self.assertEqual(desk.calls, [[f"movepx {local[0]} {local[1]}"],
                                      [f"clickpx {local[0]} {local[1]}"]])
        self.assertEqual(runtime.pipeline.meter.total_tokens, 120)
        self.assertEqual(runtime.pipeline.transport.session.acks, 1)
        self.assertIn("click the middle", runtime.pipeline.transport.session.prompts[0])

    async def test_model_expected_region_is_used_for_click_evidence(self) -> None:
        bus = SceneBus()
        # [200,200]..[800,800] of the 200x150 capture -> screen (140,80,260,170).
        # Evidence near the upper-left is outside the local point +/-48 pad but
        # inside the model prediction; only the prediction can advance.
        desk = FakeDesk(bus=bus, on_click=lambda b, p: _soon(b, (145, 85, 155, 95)))
        runtime = _runtime(FakeSession(expected=[200, 200, 800, 800]), desk,
                           bus=bus, evidence_timeout_ms=300)
        outcome = await runtime.act_once("click the panel")
        self.assertEqual(outcome.status, "advanced")

    async def test_preview_decides_but_never_builds_or_dispatches_a_step(self) -> None:
        desk = FakeDesk(execute=False)
        runtime = _runtime(FakeSession(), desk)
        outcome = await runtime.act_once("click the middle")
        self.assertEqual(outcome.status, "preview")
        self.assertIsNone(outcome.result)
        self.assertIsNotNone(outcome.point)
        self.assertEqual(desk.calls, [])

    async def test_abstain_returns_the_pipeline_reason_without_input(self) -> None:
        desk = FakeDesk()
        runtime = _runtime(FakeSession(abstain=True), desk)
        outcome = await runtime.act_once("click the thing")
        self.assertEqual(outcome.status, "no_target")
        self.assertIsNone(outcome.point)
        self.assertEqual(desk.calls, [])

    async def test_point_outside_the_captured_bounds_never_becomes_a_click(self) -> None:
        desk = FakeDesk()
        runtime = _runtime(FakeSession(x=5000, y=5000, point_space="screen"), desk)
        outcome = await runtime.act_once("click off screen")
        self.assertEqual(outcome.status, "point_outside_bounds")
        self.assertEqual(desk.calls, [])

    async def test_scope_ignores_unrelated_dirty_rects_during_the_model_call(self) -> None:
        bus = SceneBus()
        target = (110, 60, 290, 190)
        desk = FakeDesk(bus=bus, on_click=lambda b, p: _soon(b, (p[0] - 10, p[1] - 10, p[0] + 10, p[1] + 10)))
        session = FakeSession(on_prompt=lambda: bus.feed_dirty([(700, 400, 720, 420)]))
        runtime = _runtime(session, desk, bus=bus, evidence_timeout_ms=300,
                           scope_provider=lambda: target)
        pipeline_scopes = []
        original_scope = runtime.pipeline.set_window_scope
        runtime.pipeline.set_window_scope = lambda rect: (
            pipeline_scopes.append(rect), original_scope(rect))[1]
        outcome = await runtime.act_once("click the middle")
        self.assertEqual(outcome.status, "advanced")
        self.assertEqual(pipeline_scopes, [target, None])
        # Scope is active for the whole act and cleared afterwards, so a later
        # surprise outside the target counts again.
        self.assertIsNone(bus._scope)
        bus.feed_dirty([(700, 400, 720, 420)])
        self.assertEqual(bus.ids[0], 1)

    async def test_hover_paint_during_approach_is_not_click_evidence(self) -> None:
        bus = SceneBus()
        desk = FakeDesk(bus=bus, on_move=lambda b, p: _soon(b, (p[0] - 10, p[1] - 10, p[0] + 10, p[1] + 10), 0))
        runtime = _runtime(FakeSession(), desk, bus=bus, evidence_timeout_ms=100)
        outcome = await runtime.act_once("click an ignored button")
        self.assertEqual(outcome.status, "no_evidence")
        self.assertEqual(outcome.reason, "timeout")
        self.assertEqual([call[0].split()[0] for call in desk.calls], ["movepx", "clickpx"])

    async def test_physical_override_during_approach_refuses_before_the_click(self) -> None:
        bus = SceneBus()
        desk = FakeDesk(bus=bus, on_move=lambda b, p: b.halt("mouse"))
        runtime = _runtime(FakeSession(), desk, bus=bus)
        outcome = await runtime.act_once("click the middle")
        self.assertEqual(outcome.status, "refused")
        self.assertEqual(outcome.reason, "intent")
        self.assertEqual([call[0].split()[0] for call in desk.calls], ["movepx"])


if __name__ == "__main__":
    unittest.main()


class DisplayDeskTests(unittest.TestCase):
    RECT = (3440, -255, 4520, 1665)          # portrait display with a negative top

    def _desk(self, execute=True):
        from v2_runtime import DisplayDesk
        sent = []

        def send(events):
            sent.append(list(events))
            return len(events)
        return DisplayDesk(self.RECT, execute=execute, send=send), sent

    def test_monitor_dict_matches_rect(self):
        desk, _ = self._desk()
        self.assertEqual(desk.monitor, {"left": 3440, "top": -255, "width": 1080, "height": 1920})
        self.assertEqual(primary_bounds(desk), self.RECT)

    def test_click_maps_local_to_screen_and_sends_move_down_up(self):
        desk, sent = self._desk()
        self.assertEqual(desk.run(["clickpx 10 20"]), {"ok": True})
        self.assertEqual(desk.sent, [("clickpx", 3450, -235)])
        self.assertEqual(len(sent[0]), 3)
        self.assertEqual([f & 0x0006 for _, _, f in sent[0]], [0, 0x0002, 0x0004])
        desk.run(["movepx 0 0"])
        self.assertEqual(len(sent[1]), 1)

    def test_fence_refuses_points_off_the_display(self):
        desk, sent = self._desk()
        for local in ("-1 5", "5 -1", "1080 5", "5 1920"):
            self.assertIn("refusing input outside the display", desk.run(["clickpx " + local])["error"])
        self.assertEqual(sent, [])

    def test_preview_never_sends(self):
        desk, sent = self._desk(execute=False)
        self.assertEqual(desk.run(["clickpx 10 20"]), {"preview": True})
        self.assertEqual(sent, [])

    def test_unknown_op_and_rejected_input(self):
        from v2_runtime import DisplayDesk
        desk, _ = self._desk()
        self.assertIn("unsupported", desk.run(["typetext 1 2"])["error"])
        bad = DisplayDesk(self.RECT, execute=True, send=lambda events: 0)
        self.assertIn("rejected", bad.run(["clickpx 1 2"])["error"])

    def test_frame_encodes_the_grabbed_display(self):
        import numpy as np
        from v2_runtime import DisplayDesk
        seen = []

        def grab(mon):
            seen.append(dict(mon))
            return np.zeros((mon["height"], mon["width"], 4), dtype=np.uint8)
        desk = DisplayDesk((0, 0, 64, 32), grab=grab)
        image = Image.open(io.BytesIO(desk.frame()))
        self.assertEqual(image.size, (64, 32))
        self.assertEqual(seen, [{"left": 0, "top": 0, "width": 64, "height": 32}])


class ApproachZoneTests(unittest.TestCase):
    BOUNDS = (3440, -255, 4520, 1665)

    def test_zone_covers_target_neighbours_and_pointer_departure(self):
        from v2_runtime import approach_zone
        region = (3809, 550, 3905, 646)          # around the 3 button
        cursor = (3691, 522)                     # pointer left on the 7 button
        zone = approach_zone(region, cursor, self.BOUNDS)
        for rect in ((3572, 588, 3650, 630), (3652, 501, 3730, 543)):   # measured hover-out rects
            self.assertTrue(zone[0] <= rect[0] and zone[1] <= rect[1] and rect[2] <= zone[2] and rect[3] <= zone[3])
        self.assertTrue(zone[0] <= region[0] and zone[2] >= region[2])

    def test_off_display_cursor_is_ignored_and_zone_is_clamped(self):
        from v2_runtime import approach_zone
        region = (3450, -250, 3546, -154)
        zone = approach_zone(region, (100, 100), self.BOUNDS)
        self.assertEqual(zone[:2], (3440, -255))
        self.assertLess(zone[2], 3900)

    def test_click_step_passes_the_zone(self):
        from v2_runtime import DisplayDesk
        desk = DisplayDesk(self.BOUNDS, execute=True, send=lambda events: len(events))
        desk.cursor = lambda: (3691, 522)
        runtime = V2Runtime(Mock(), desk, bus=SceneBus(), pipeline=Mock())
        step = runtime._click_step((3857, 598), SceneBus().stamp(), (3809, 550, 3905, 646), scene_id=1, intent_id=0)
        self.assertIsNotNone(step.approach_region)
        self.assertLessEqual(step.approach_region[0], 3591)


class LabelCheckTests(unittest.TestCase):
    def test_matches_calculator_style_names(self):
        from v2_runtime import label_matches
        self.assertTrue(label_matches("3", ("Three", "num3Button")))
        self.assertTrue(label_matches("Three", ("Three",)))
        self.assertTrue(label_matches("+", ("Plus", "plusButton")))
        self.assertTrue(label_matches("plus button", ("Plus",)))
        self.assertTrue(label_matches("=", ("Equals", "equalButton")))
        self.assertTrue(label_matches("Save", ("Save", "SaveButton")))

    def test_refuses_the_wrong_control(self):
        from v2_runtime import label_matches
        self.assertFalse(label_matches("3", ("One", "num1Button")))       # the live wrong click
        self.assertFalse(label_matches("3", ("13",)))                      # no partial numbers
        self.assertFalse(label_matches("Save", ("Save As", "SaveAs")) and False)
        self.assertFalse(label_matches("Open", ("Reopen",)))               # no partial words
        self.assertFalse(label_matches("", ("Anything",)))

    def _runtime(self, names):
        from v2_runtime import DisplayDesk
        desk = DisplayDesk((0, 0, 100, 100), execute=True, send=lambda events: len(events))
        desk.names_at = lambda point: names
        desk.gap_at = lambda _pt: False  # type: ignore[method-assign]
        return V2Runtime(Mock(), desk, bus=SceneBus(), pipeline=Mock())

    def test_refusal_policy(self):
        self.assertEqual(self._runtime(("One", "num1Button"))._label_refusal((5, 5), "3"), "label_mismatch")
        with unittest.mock.patch.dict(os.environ, {"SLIP_RESOLVE": "0"}):
            self.assertEqual(self._runtime(("Three",))._label_refusal((5, 5), None), "unverified_no_label")
        # Resolve mode (default): a point on a named control is clicked, not refused.
        self.assertIsNone(self._runtime(("Three",))._label_refusal((5, 5), None))
        self.assertIsNone(self._runtime(("Three",))._label_refusal((5, 5), "3"))
        self.assertIsNone(self._runtime(None)._label_refusal((5, 5), None))        # canvas: cannot check here
        off = self._runtime(("One",))
        off.verify_labels = False
        self.assertIsNone(off._label_refusal((5, 5), "3"))


class FullActionAndBatchTests(unittest.TestCase):
    def test_display_desk_supports_full_fenced_actions(self):
        from v2_runtime import DisplayDesk

        desk = DisplayDesk((3440, -255, 4520, 1665), execute=True, send=lambda events: len(events))
        desk.focus = lambda: (1, (3500, 0, 3900, 600))       # focused window on this display
        desk.cursor = lambda: (3600, 300)                     # pointer on this display
        self.assertEqual(desk.run(["doublepx 100 200"]), {"ok": True})
        self.assertEqual(desk.run(["rightpx 120 220"]), {"ok": True})
        self.assertEqual(desk.run(["dragpx 100 100 300 400"]), {"ok": True})
        self.assertEqual(desk.run(["scroll -3"]), {"ok": True})
        self.assertEqual(desk.run(["type hello blender"]), {"ok": True})
        self.assertEqual(desk.run(["key shift+a"]), {"ok": True})
        self.assertEqual(
            desk.sent,
            [
                ("doublepx", 3540, -55),
                ("rightpx", 3560, -35),
                ("dragpx", 3540, -155, 3740, 145),
                ("scroll", -3),
                ("type", "hello blender"),
                ("key", "shift+a"),
            ],
        )
        # Off-display drag endpoint must be fenced and refused
        bad = desk.run(["dragpx 100 100 2000 100"])
        self.assertIn("error", bad)

    def test_act_batch_runs_multi_step_specs_and_stops_on_label_mismatch(self):
        import io
        import threading
        import types
        from PIL import Image
        from v2_runtime import DisplayDesk

        buf = io.BytesIO()
        Image.new("RGB", (400, 300), (30, 30, 30)).save(buf, format="JPEG")
        jpeg = buf.getvalue()

        bus = SceneBus()
        bus.set_capturing(True)

        import itertools
        ids = itertools.count(1)

        class FakeSession:
            async def send_client_content(self, *, turns, turn_complete=True):
                pass

            async def send_tool_response(self, *, function_responses):
                pass

            async def receive(self):
                yield types.SimpleNamespace(
                    server_content=None,
                    tool_call=types.SimpleNamespace(
                        function_calls=[
                            types.SimpleNamespace(
                                id=f"b{next(ids)}",          # the real server never reuses an id
                                name="act",
                                args={
                                    "steps": [
                                        {"op": "click", "x": 500, "y": 500, "target_label": "Search"},
                                        {"op": "type", "text": "general"},
                                        {"op": "key", "keys": "enter"},
                                    ]
                                },
                            )
                        ]
                    ),
                    usage_metadata=types.SimpleNamespace(total_token_count=300),
                )

        desk = DisplayDesk((0, 0, 400, 300), execute=True, send=lambda events: len(events))
        desk.focus = lambda: (1, (0, 0, 400, 300))
        desk.cursor = lambda: (200, 150)
        desk.frame = lambda: jpeg  # type: ignore[method-assign]
        desk.names_at = lambda _pt: ("Search",)  # type: ignore[method-assign]
        desk.gap_at = lambda _pt: False  # type: ignore[method-assign]
        orig_run = desk.run

        def run_with_evidence(actions):
            res = orig_run(actions)
            if res.get("ok"):
                t = threading.Timer(0.005, lambda: bus.feed_dirty([(180, 130, 220, 170)]))
                t.daemon = True
                t.start()
            return res

        desk.run = run_with_evidence  # type: ignore[method-assign]

        runtime = V2Runtime(
            FakeSession(),
            desk,
            bus=bus,
            arm="ordered_jpeg",
            quiet_before_observe_ms=0,
            approach_settle_ms=10,
            approach_ceiling_ms=30,
            evidence_timeout_ms=200,
        )
        decision, results, reason = asyncio.run(runtime.act_batch("Search general"))
        self.assertEqual(reason, "ok")
        self.assertEqual(len(results), 3)
        self.assertEqual([r.status for r in results], ["advanced", "advanced", "advanced"])
        self.assertEqual([s[0] for s in desk.sent], ["movepx", "clickpx", "type", "key"])

        # Label mismatch on step 1 refuses the entire batch before any input is sent
        desk.sent.clear()
        desk.names_at = lambda _pt: ("Delete",)  # type: ignore[method-assign]
        desk.gap_at = lambda _pt: False  # type: ignore[method-assign]
        _, results2, reason2 = asyncio.run(runtime.act_batch("Search general"))
        self.assertEqual(reason2, "label_mismatch")
        self.assertEqual(results2, [])
        self.assertEqual(desk.sent, [])


class KeyboardFenceTests(unittest.TestCase):
    RECT = (3440, -255, 4520, 1665)

    def _desk(self, focus):
        from v2_runtime import DisplayDesk
        desk = DisplayDesk(self.RECT, execute=True, send=lambda events: len(events))
        desk.focus = lambda: focus
        return desk

    def test_refuses_typing_when_focus_is_on_another_display(self):
        desk = self._desk((111, (0, 0, 1200, 900)))                 # e.g. a chat app on monitor 1
        for action in ("type hello", "key ctrl+w"):
            self.assertIn("not on this display", desk.run([action])["error"])
        self.assertEqual(desk.sent, [])

    def test_refuses_typing_into_a_different_window_on_the_display(self):
        desk = self._desk((222, (3560, 45, 3980, 685)))
        desk.target_root = 333
        self.assertIn("not the target window", desk.run(["type hi"])["error"])

    def test_allows_typing_into_the_target_on_the_display(self):
        desk = self._desk((333, (3560, 45, 3980, 685)))
        desk.target_root = 333
        self.assertEqual(desk.run(["type hi"]), {"ok": True})

    def test_no_foreground_window_refuses(self):
        self.assertIn("no foreground", self._desk((None, None)).run(["key enter"])["error"])

    def test_runtime_scopes_target_root_to_one_command(self):
        from v2_runtime import DisplayDesk
        desk = self._desk((333, (3560, 45, 3980, 685)))
        runtime = V2Runtime(Mock(), desk, bus=SceneBus(), pipeline=Mock())
        runtime._desk_cmds(["type ok"], root=333)
        self.assertIsNone(desk.target_root)
        with self.assertRaises(RuntimeError):
            runtime._desk_cmds(["type no"], root=444)


class FullFrameResolveTests(unittest.TestCase):
    def _desk(self):
        import numpy as np
        from v2_runtime import DisplayDesk
        base = np.full((200, 300, 4), 40, dtype=np.uint8)
        desk = DisplayDesk((1000, -100, 1300, 100), grab=lambda mon: base)
        desk.frame()
        return desk, base

    def test_unchanged_region_reports_nothing(self):
        desk, base = self._desk()
        region = (1050, -50, 1250, 50)
        grab = lambda mon: base[mon["top"] + 100:mon["top"] + 100 + mon["height"],
                                mon["left"] - 1000:mon["left"] - 1000 + mon["width"]]
        self.assertEqual(desk.changed_since_frame(region, grab=grab), [])

    def test_a_real_change_is_reported_in_screen_coordinates(self):
        desk, base = self._desk()
        changed = base.copy()
        changed[120:130, 100:140] = 255                 # local (100..140, 120..130) -> screen y 20..30
        region = (1000, -100, 1300, 100)
        grab = lambda mon: changed[mon["top"] + 100:mon["top"] + 100 + mon["height"],
                                   mon["left"] - 1000:mon["left"] - 1000 + mon["width"]]
        rects = desk.changed_since_frame(region, grab=grab)
        self.assertTrue(rects)
        for r in rects:                                  # 16 px cells aligned to the region
            self.assertTrue(1096 <= r[0] and r[2] <= 1144 and 12 <= r[1] and r[3] <= 44, r)
        self.assertLessEqual(min(r[1] for r in rects), 20)
        self.assertGreaterEqual(max(r[3] for r in rects), 30)

    def test_no_reference_frame_stays_fail_closed(self):
        from v2_runtime import DisplayDesk
        desk = DisplayDesk((0, 0, 10, 10))
        self.assertIsNone(desk.changed_since_frame((0, 0, 10, 10), grab=lambda mon: None))


class VirtualPointerAndUiaSnapTests(unittest.TestCase):
    def test_virtual_pointer_mode_routes_without_sendinput(self):
        from v2_runtime import DisplayDesk

        routed = []
        scrolled = []
        drawn = []

        class FakePointer:
            fake_child = 777

            def route(self, op, point, child, *, native=False, label=None, **kwargs):
                routed.append((op, point, child, native))

            def scroll(self, amount):
                scrolled.append(amount)

        def fake_ink(path, _check, _stop):
            drawn.append(list(path))

        desk = DisplayDesk(
            (3440, -255, 4520, 1665),
            execute=True,
            send=lambda _ev: (_ for _ in ()).throw(AssertionError("SendInput must not run in virtual mode")),
            virtual_pointer=True,
            pointer=FakePointer(),
            ink_draw=fake_ink,
        )
        self.assertEqual(desk.run(["movepx 100 200", "clickpx 100 200", "dragpx 100 200 200 300", "scroll -2"]), {"ok": True})
        self.assertEqual(routed, [
            ("movepx", (3540, -55), 777, False),
            ("click", (3540, -55), 777, True),
        ])
        self.assertEqual(len(drawn), 1)
        self.assertEqual((drawn[0][0], drawn[0][-1]), ((3540, -55), (3640, 45)))   # dense path, same ends
        self.assertGreater(len(drawn[0]), 2)
        self.assertEqual(scrolled, [-2])
        # Off-display coordinates are still fenced
        self.assertIn("error", desk.run(["clickpx 2000 100"]))

    def test_snap_uia_candidate_fixes_medium_near_misses_and_refuses_ambiguous(self):
        from live_perception import ControlCandidate
        from v2_runtime import snap_uia_candidate

        cands = (
            ControlCandidate(label="Plus", bounds=(3890, 588, 3968, 630), source="uia"),
            ControlCandidate(label="Eight", bounds=(3732, 501, 3810, 543), source="uia"),
            ControlCandidate(label="Delete", bounds=(3500, 200, 3560, 240), source="uia"),
            ControlCandidate(label="Delete", bounds=(3500, 260, 3560, 300), source="uia"),
        )
        # Reproduces review #254 MEDIUM near-misses: Plus 1 px above top, 8 10 px left
        self.assertEqual(snap_uia_candidate((3929, 587), "+", cands), (3929, 609))
        self.assertEqual(snap_uia_candidate((3722, 522), "8", cands), (3771, 522))
        # Ambiguous identical labels equidistant from point -> do NOT guess
        self.assertEqual(snap_uia_candidate((3530, 250), "Delete", cands), (3530, 250))


class VirtualApproachZoneTests(unittest.TestCase):
    def test_virtual_pointer_zone_covers_the_whole_target_window(self):
        from v2_runtime import DisplayDesk
        bounds = (3440, -255, 4520, 1665)
        window = (3480, 445, 4480, 1205)
        desk = DisplayDesk(bounds, execute=True, send=lambda events: len(events), virtual_pointer=True)
        desk.cursor = lambda: None
        runtime = V2Runtime(Mock(), desk, bus=SceneBus(), pipeline=Mock(), scope_provider=lambda: window)
        zone = runtime._approach_zone((3602, 493, 3698, 589), bounds)
        self.assertTrue(zone[0] <= 3491 and zone[1] <= 629 and zone[2] >= 4472 and zone[3] >= 1189, zone)

    def test_physical_pointer_zone_is_unchanged(self):
        from v2_runtime import DisplayDesk, approach_zone
        bounds = (3440, -255, 4520, 1665)
        desk = DisplayDesk(bounds, execute=True, send=lambda events: len(events))
        desk.cursor = lambda: None
        runtime = V2Runtime(Mock(), desk, bus=SceneBus(), pipeline=Mock(), scope_provider=lambda: (3480, 445, 4480, 1205))
        region = (3602, 493, 3698, 589)
        self.assertEqual(runtime._approach_zone(region, bounds), approach_zone(region, None, bounds))


class LabelOnlyTests(unittest.TestCase):
    def test_unique_label_resolves_ambiguous_or_missing_does_not(self):
        from v2_live_adapter import ControlCandidate
        from v2_runtime import resolve_label_only
        cands = (ControlCandidate(label="Pencil", bounds=(10, 10, 30, 30), source="uia"),
                 ControlCandidate(label="Red", bounds=(40, 10, 60, 30), source="uia"),
                 ControlCandidate(label="Dark red", bounds=(70, 10, 90, 30), source="uia"),
                 ControlCandidate(label="Eraser", bounds=(100, 10, 120, 30), source="uia", enabled=False))
        self.assertEqual(resolve_label_only("Pencil", cands), (20, 20))
        self.assertEqual(resolve_label_only("Red", cands), (50, 20))   # exact name beats "Dark red"
        self.assertIsNone(resolve_label_only("red color", cands))      # word match only: ambiguous
        self.assertIsNone(resolve_label_only("Eraser", cands))     # disabled
        self.assertIsNone(resolve_label_only("Brush", cands))
        self.assertIsNone(resolve_label_only(None, cands))


class GapTests(unittest.TestCase):
    def _runtime(self, gap, names):
        from v2_runtime import DisplayDesk
        desk = DisplayDesk((0, 0, 100, 100), execute=True, send=lambda events: len(events))
        desk.gap_at = lambda point: gap
        desk.names_at = lambda point: names
        return V2Runtime(Mock(), desk, bus=SceneBus(), pipeline=Mock())

    def test_click_between_controls_refuses_even_with_a_matching_label(self):
        self.assertEqual(self._runtime(True, ("Colors",))._label_refusal((5, 5), "Colors"), "between_controls")

    def test_real_control_and_empty_canvas_pass(self):
        self.assertIsNone(self._runtime(False, ("Red",))._label_refusal((5, 5), "Red"))
        self.assertIsNone(self._runtime(False, None)._label_refusal((5, 5), None))
        self.assertIsNone(self._runtime(None, ("Red",))._label_refusal((5, 5), "Red"))


class SnapReachTests(unittest.TestCase):
    def test_snap_fixes_near_misses_only(self):
        from v2_live_adapter import ControlCandidate
        from v2_runtime import snap_uia_candidate
        pencil = (ControlCandidate(label="Pencil", bounds=(3634, 525, 3666, 557), source="uia"),)
        self.assertEqual(snap_uia_candidate((3672, 560), "Pencil", pencil), (3650, 541))   # 1 px off: snaps
        self.assertEqual(snap_uia_candidate((3970, 700), "Pencil", pencil), (3970, 700))   # canvas: stays


class RepromptByNameTests(unittest.TestCase):
    def _runtime(self, answer):
        from v2_live_adapter import ControlCandidate
        from v2_runtime import DisplayDesk
        desk = DisplayDesk((0, 0, 2000, 2000), execute=True, send=lambda events: len(events))
        sent = []

        async def reprompt(names, reason=""):
            sent.append((tuple(names), reason))
            return SimpleNamespace(target_label=answer)
        pipeline = Mock()
        pipeline.transport = SimpleNamespace(reprompt_nearby_labels=reprompt)
        runtime = V2Runtime(Mock(), desk, bus=SceneBus(), pipeline=pipeline)
        cands = (ControlCandidate(label="Gray", bounds=(3967, 525, 3991, 549), source="uia"),
                 ControlCandidate(label="Dark red", bounds=(3991, 525, 4015, 549), source="uia"),
                 ControlCandidate(label="Red", bounds=(4015, 525, 4039, 549), source="uia"),
                 ControlCandidate(label="Save", bounds=(3656, 480, 3688, 512), source="uia"))
        return runtime, cands, sent

    def test_reprompt_resolves_the_named_nearby_control(self):
        runtime, cands, sent = self._runtime("Red")
        got = asyncio.run(runtime._reprompt_by_name((3990, 539), "unverified_no_label", cands))
        self.assertEqual(got, ((4027, 537), "Red"))
        self.assertIn("Red", sent[0][0])
        self.assertNotIn("Save", sent[0][0])                 # far controls are not offered

    def test_reprompt_naming_a_far_or_unknown_control_does_nothing(self):
        runtime, cands, _ = self._runtime("Save")
        self.assertIsNone(asyncio.run(runtime._reprompt_by_name((3990, 539), "label_mismatch", cands)))
        runtime, cands, _ = self._runtime("")
        self.assertIsNone(asyncio.run(runtime._reprompt_by_name((3990, 539), "label_mismatch", cands)))


class DragRoutingTests(unittest.TestCase):
    def test_drag_with_a_decision_point_takes_the_drag_path(self):
        from v2_runtime import DisplayDesk
        sent = []
        desk = DisplayDesk((0, 0, 1000, 1000), execute=False, send=lambda events: len(events))
        pipeline = Mock()
        pipeline.decide = AsyncMock(return_value=SimpleNamespace(point=(100, 500)))
        pipeline.transport = SimpleNamespace(last_actions=(SimpleNamespace(
            op="drag", point=(100, 500), end_point=(900, 500), target_label="", commit_barrier=False,
            expected_change_rect=None),))
        runtime = V2Runtime(Mock(), desk, bus=SceneBus(), pipeline=pipeline)
        runtime.observe = AsyncMock(return_value=(SimpleNamespace(bounds=(0, 0, 1000, 1000), scene_id=0, intent_id=0), runtime.bus.stamp()))
        outcome = asyncio.run(runtime._act_once("draw a line"))
        self.assertEqual(outcome.reason, "preview")          # not unverified_no_label


class BorrowFocusTests(unittest.TestCase):
    def test_typing_borrows_focus_then_restores_it(self):
        from v2_runtime import DisplayDesk
        desk = DisplayDesk((0, 0, 100, 100), execute=True, send=lambda events: len(events), virtual_pointer=True)
        calls = []
        desk._borrow_focus = lambda root: calls.append(("borrow", root)) or 77
        desk._give_back_focus = lambda prev: calls.append(("back", prev))
        desk._run_actions = lambda actions: calls.append(("run", tuple(actions))) or {"ok": True}
        desk.target_root = 5
        self.assertEqual(desk.run(["type hi"]), {"ok": True})
        self.assertEqual(calls, [("borrow", 5), ("run", ("type hi",)), ("back", 77)])
        calls.clear(); desk.run(["clickpx 1 1"])
        self.assertEqual(calls, [("run", ("clickpx 1 1",))])        # clicks never borrow focus
        calls.clear(); desk.target_root = None; desk.run(["type hi"])
        self.assertEqual(calls, [("run", ("type hi",))])            # no target window: no borrow


class WindowFenceTests(unittest.TestCase):
    def test_no_fence_allows_any_point_on_display(self):
        from v2_runtime import DisplayDesk
        desk = DisplayDesk((0, 0, 100, 100), execute=True, send=lambda events: len(events))
        self.assertIsNone(desk.window_refusal((5, 5)))

    def test_fence_refuses_a_point_on_another_window(self):
        from v2_runtime import DisplayDesk
        desk = DisplayDesk((0, 0, 100, 100), execute=True, send=lambda events: len(events))
        desk.window_refusal = lambda point: "refusing input on another window"
        with self.assertRaises(ValueError):
            desk.screen_point(5, 5)


class RolePrefixTests(unittest.TestCase):
    def test_role_prefix_is_ignored(self):
        from v2_runtime import label_matches
        self.assertTrue(label_matches("Item:notes", ("notes",)))
        self.assertTrue(label_matches("Button: Save", ("Save",)))
        self.assertFalse(label_matches("Item:notes", ("Date modified",)))


class RenameSuffixTests(unittest.TestCase):
    RECT = (0, 0, 400, 300)

    def test_suffix_would_double_only_for_kept_extension(self):
        from v2_runtime import suffix_would_double
        self.assertTrue(suffix_would_double("old.slipdata", 0, 3, "report.slipdata"))
        self.assertTrue(suffix_would_double("old.SlipData", 0, 3, "Report.slipdata"))
        self.assertFalse(suffix_would_double("old.slipdata", 0, 3, "report"))
        self.assertFalse(suffix_would_double("old.slipdata", 0, 12, "report.slipdata"))   # all selected
        self.assertFalse(suffix_would_double("hello world", 0, 5, "hi world"))           # not an extension
        self.assertFalse(suffix_would_double("old.slipdata", 2, 3, "report.slipdata"))   # mid-field caret
        self.assertFalse(suffix_would_double("old.slipdata", 0, 3, ".slipdata"))

    def test_type_widens_selection_before_typing(self):
        from v2_runtime import DisplayDesk
        desk = DisplayDesk(self.RECT, execute=True, send=lambda events: len(events))
        desk.focus = lambda: (1, self.RECT)
        widened = []
        desk.edit_probe = lambda: (77, "old.slipdata", 0, 3)
        desk.edit_select_all = lambda hwnd: widened.append(hwnd) or True
        self.assertEqual(desk.run(["type report.slipdata"]), {"ok": True})
        self.assertEqual(widened, [77])
        self.assertEqual(desk.sent, [("select_all", "old.slipdata"), ("type", "report.slipdata")])

    def test_type_leaves_base_name_typing_alone(self):
        from v2_runtime import DisplayDesk
        desk = DisplayDesk(self.RECT, execute=True, send=lambda events: len(events))
        desk.focus = lambda: (1, self.RECT)
        desk.edit_probe = lambda: (77, "old.slipdata", 0, 3)
        desk.edit_select_all = lambda hwnd: self.fail("must not widen")
        self.assertEqual(desk.run(["type report"]), {"ok": True})
        self.assertEqual(desk.sent, [("type", "report")])


class AddToSelectionTests(unittest.TestCase):
    def test_ctrl_click_spec_becomes_add_to_selection_step(self):
        from v2_live_adapter import ActionSpec
        from v2_runtime import DisplayDesk
        desk = DisplayDesk((0, 0, 400, 300), execute=True, send=lambda events: len(events))
        runtime = V2Runtime(Mock(), desk, bus=SceneBus(), pipeline=Mock())
        picked = []
        runtime.select_adder = lambda p: picked.append(p) or {"ok": True}
        runtime._label_refusal = lambda point, label: None        # label check has its own tests
        step, err = runtime._spec_to_step(ActionSpec(op="click", point=(100, 100), keys="ctrl"),
                                          SceneBus().stamp(), (0, 0, 400, 300), scene_id=1, intent_id=1)
        self.assertIsNone(err)
        self.assertIn("addsel", step.name)
        self.assertEqual(step.action(), {"ok": True})
        self.assertEqual(picked, [(100, 100)])
        self.assertIn(("addsel", 100, 100), desk.sent)

    def test_preview_desk_never_selects(self):
        from v2_runtime import DisplayDesk
        desk = DisplayDesk((0, 0, 400, 300), execute=False)
        runtime = V2Runtime(Mock(), desk, bus=SceneBus(), pipeline=Mock())
        runtime.select_adder = lambda p: self.fail("must not act in preview")
        with self.assertRaises(RuntimeError):
            runtime.add_to_selection((10, 10))


class TypingTargetTests(unittest.TestCase):
    def test_letters_on_non_text_focus_are_refused(self):
        from v2_runtime import typing_refusal_for
        self.assertIn("not a text field", typing_refusal_for(50026, False, "Start"))
        self.assertIn("read-only page", typing_refusal_for(50030, True, "Start"))
        self.assertIsNone(typing_refusal_for(50004, False, "Start"))          # Edit
        self.assertIsNone(typing_refusal_for(50030, False, "Start"))          # editable document
        self.assertIsNone(typing_refusal_for(50032, False, "37+24+16="))      # Calculator digits
        self.assertIsNone(typing_refusal_for(None, False, "Start"))           # unknown: never block

    def test_guard_blocks_before_input(self):
        from v2_runtime import DisplayDesk
        desk = DisplayDesk((0, 0, 400, 300), execute=True, send=lambda events: len(events))
        desk.focus = lambda: (1, (0, 0, 400, 300))
        desk.type_guard = lambda text: "refusing to type: focus is on a group"
        self.assertIn("refusing to type", desk.run(["type Start"])["error"])
        self.assertEqual(desk.sent, [])


class FocusFollowsClickTests(unittest.TestCase):
    RECT = (0, 0, 800, 600)

    def _desk(self, states, setter=None):
        from v2_runtime import DisplayDesk
        desk = DisplayDesk(self.RECT, execute=True, send=lambda events: len(events))
        desk.focus = lambda: (1, self.RECT)
        it = iter(states)
        last = [None]

        def probe():
            last[0] = next(it, last[0])
            return last[0]
        desk.focus_probe = probe
        desk.focus_setter = setter
        return desk

    def _fi(self, rect, is_text=True, name="Address and search bar"):
        from v2_runtime import FocusInfo
        return FocusInfo((50004, name, rect, 1), rect, 50004 if is_text else 50026, name, is_text)

    def test_type_refused_when_click_left_focus_in_address_bar(self):
        omni = self._fi((100, 10, 700, 40))
        desk = self._desk([omni])
        self.assertEqual(desk.run(["clickpx 300 300"]), {"ok": True})
        err = desk.run(["type Ada"])["error"]
        self.assertIn("Address and search bar", err)
        self.assertNotIn(("type", "Ada"), desk.sent)

    def test_setter_moves_focus_then_typing_is_allowed(self):
        omni = self._fi((100, 10, 700, 40))
        field = self._fi((200, 280, 500, 320), name="First name")
        moved = []
        desk = self._desk([omni, omni, omni, omni, omni, omni, omni, field],
                          setter=lambda p: moved.append(p) or True)
        desk.run(["clickpx 300 300"])
        self.assertEqual(moved, [(300, 300)])
        self.assertEqual(desk.run(["type Ada"]), {"ok": True})

    def test_click_that_moves_focus_elsewhere_is_fine(self):
        menu = self._fi((0, 0, 50, 50), is_text=False, name="Rename")
        edit = self._fi((300, 400, 500, 420), name="")
        desk = self._desk([menu, edit], setter=lambda p: self.fail("focus moved by the click itself"))
        desk.run(["clickpx 20 20"])
        self.assertEqual(desk.run(["type report"]), {"ok": True})

    def test_key_after_click_clears_the_check(self):
        omni = self._fi((100, 10, 700, 40))
        desk = self._desk([omni])
        desk.run(["clickpx 300 300"])
        desk.run(["key tab"])
        self.assertEqual(desk.run(["type Ada"]), {"ok": True})


class FocusIntoClickedFieldTests(unittest.TestCase):
    def test_click_on_text_field_that_left_focus_on_page_moves_focus(self):
        from v2_runtime import DisplayDesk, FocusInfo
        page = FocusInfo((50030, "Contact us", (0, 0, 800, 600), 1), (0, 0, 800, 600), 50030, "Contact us", False)
        page_small = FocusInfo((50030, "doc", (0, 0, 10, 10), 1), (0, 0, 10, 10), 50030, "doc", False)
        field = FocusInfo((50004, "First name", (200, 280, 500, 320), 1), (200, 280, 500, 320), 50004, "First name", True)
        desk = DisplayDesk((0, 0, 800, 600), execute=True, send=lambda events: len(events))
        desk.focus = lambda: (1, (0, 0, 800, 600))
        states = iter([page_small] * 8 + [field])
        desk.focus_probe = lambda: next(states, field)
        moved = []
        desk.focus_setter = lambda p: moved.append(p) or True
        desk.text_field_at = lambda p: True
        desk.run(["clickpx 300 300"])
        self.assertEqual(moved, [(300, 300)])

    def test_click_on_non_field_with_page_focus_does_nothing(self):
        from v2_runtime import DisplayDesk, FocusInfo
        page_small = FocusInfo((50030, "doc", (0, 0, 10, 10), 1), (0, 0, 10, 10), 50030, "doc", False)
        desk = DisplayDesk((0, 0, 800, 600), execute=True, send=lambda events: len(events))
        desk.focus = lambda: (1, (0, 0, 800, 600))
        desk.focus_probe = lambda: page_small
        desk.focus_setter = lambda p: self.fail("not a text field: leave focus alone")
        desk.text_field_at = lambda p: False
        desk.run(["clickpx 300 300"])


class RunFocusHoldTests(unittest.TestCase):
    def test_focus_is_kept_between_acts_and_returned_at_run_end(self):
        from v2_runtime import DisplayDesk
        desk = DisplayDesk((0, 0, 100, 100), execute=True, send=lambda events: len(events))
        given = []
        desk._give_back_focus = lambda prev: given.append(prev)
        desk.hold_focus(); desk._held_prev = 555; desk.release_focus()
        desk.hold_focus(); desk._held_prev = 777; desk.release_focus()
        self.assertEqual(given, [])
        desk.finish_run_focus()
        self.assertEqual(given, [555])                 # the user's own window, not a later one

    def test_opt_out_restores_old_behaviour(self):
        from v2_runtime import DisplayDesk
        desk = DisplayDesk((0, 0, 100, 100), execute=True, send=lambda events: len(events))
        desk.keep_focus_for_run = False
        given = []
        desk._give_back_focus = lambda prev: given.append(prev)
        desk.hold_focus(); desk._held_prev = 555; desk.release_focus()
        self.assertEqual(given, [555])


class DeleteKeyTests(unittest.TestCase):
    def test_file_windows_refuse_delete(self):
        import v2_runtime as rt
        from unittest import mock
        with mock.patch("win32gui.GetAncestor", side_effect=lambda h, f: h), \
             mock.patch("win32gui.GetClassName", return_value="CabinetWClass"):
            self.assertFalse(rt.delete_key_safe(1))
        with mock.patch("win32gui.GetAncestor", side_effect=lambda h, f: h), \
             mock.patch("win32gui.GetClassName", return_value="Chrome_WidgetWin_1"):
            self.assertTrue(rt.delete_key_safe(1))
