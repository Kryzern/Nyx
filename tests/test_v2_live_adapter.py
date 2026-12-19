"""Offline unit tests for v2_live_adapter.py (duck-typed fake Live session, zero API calls)."""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]

import asyncio
import io
import types
import unittest

from PIL import Image

from live_perception import LivePerceptionPipeline
from v2_contract import Observation
from v2_live_adapter import (
    ActionSpec,
    GeminiLiveTransport,
    action_spec_to_desktop_commands,
    build_ocr_candidate_provider,
    build_uia_candidate_provider,
    extract_sdk_tokens,
    ocr_lines_to_candidates,
    parse_tool_call_to_actions,
    uia_controls_to_candidates,
    v2_live_config,
)


def _blank_jpeg(width: int = 800, height: int = 600) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (30, 30, 30)).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


class FakeClock:
    def __init__(self, start_ns: int = 10_000_000) -> None:
        self.now = start_ns

    def __call__(self) -> int:
        val = self.now
        self.now += 1_000_000
        return val


class FakeLiveSession:
    def __init__(self, messages: list[object]) -> None:
        self._messages = messages
        self.client_turns: list[dict] = []
        self.realtime_inputs: list[dict] = []
        self.tool_responses: list[list[dict]] = []

    async def send_client_content(self, *, turns, turn_complete=True):
        self.client_turns.append({"turns": turns, "turn_complete": turn_complete})

    async def send_realtime_input(self, **kwargs):
        self.realtime_inputs.append(kwargs)

    async def send_tool_response(self, *, function_responses):
        self.tool_responses.append(function_responses)

    async def receive(self):
        for msg in self._messages:
            yield msg


def _ns(**kwargs):
    return types.SimpleNamespace(**kwargs)


class TestV2LiveAdapter(unittest.TestCase):
    def test_extract_sdk_tokens_variants(self) -> None:
        self.assertEqual(
            extract_sdk_tokens(_ns(usage_metadata=_ns(total_token_count=412))),
            412,
        )
        self.assertEqual(
            extract_sdk_tokens(
                {"usage_metadata": {"prompt_token_count": 300, "candidates_token_count": 45}}
            ),
            345,
        )
        self.assertIsNone(extract_sdk_tokens(_ns(usage_metadata=None)))

    def test_v2_live_config_uses_non_blocking_act_tool(self) -> None:
        from google.genai import types as genai_types

        # Default uses MEDIA_RESOLUTION_MEDIUM (260 image tokens/frame, paired with snap_uia)
        default_cfg = v2_live_config()
        self.assertEqual(default_cfg["media_resolution"], "MEDIA_RESOLUTION_MEDIUM")
        parsed_default = genai_types.LiveConnectConfig(
            **{k: v for k, v in default_cfg.items() if k != "http_options"}
        )
        self.assertEqual(str(parsed_default.media_resolution), "MediaResolution.MEDIA_RESOLUTION_MEDIUM")

        cfg = v2_live_config(low_resolution=True)
        self.assertEqual(cfg["media_resolution"], "MEDIA_RESOLUTION_LOW")
        self.assertEqual(cfg["context_window_compression"]["trigger_tokens"], 2500)
        self.assertEqual(cfg["context_window_compression"]["sliding_window"]["target_tokens"], 1000)
        decl = cfg["tools"][0]["function_declarations"][0]
        self.assertEqual(decl["name"], "act")
        self.assertEqual(decl["behavior"], "NON_BLOCKING")
        self.assertIn("target_label", decl["parameters"]["required"])
        self.assertIn("target_label", cfg["system_instruction"])
        # Validate directly against the installed google.genai LiveConnectConfig schema
        parsed = genai_types.LiveConnectConfig(
            **{k: v for k, v in cfg.items() if k != "http_options"}
        )
        self.assertEqual(parsed.context_window_compression.trigger_tokens, 2500)
        self.assertEqual(parsed.context_window_compression.sliding_window.target_tokens, 1000)

    def test_ordered_turn_parses_act_tool_and_sdk_tokens(self) -> None:
        clock = FakeClock()
        messages = [
            _ns(
                server_content=_ns(output_transcription=_ns(text=""), interrupted=False, turn_complete=False),
                tool_call=None,
                usage_metadata=_ns(prompt_token_count=260, candidates_token_count=12),
            ),
            _ns(
                server_content=None,
                tool_call=_ns(
                    function_calls=[
                        _ns(
                            id="call-1",
                            name="act",
                            args={
                                "x": 500,
                                "y": 500,
                                "target_label": "Submit",
                                "expected_change_rect": [400, 400, 600, 600],
                                "commit_barrier": False,
                            },
                        )
                    ]
                ),
                usage_metadata=_ns(total_token_count=38),
            ),
        ]
        session = FakeLiveSession(messages)
        transport = GeminiLiveTransport(session, clock_ns=clock, ack_tool_calls=True)
        candidates = uia_controls_to_candidates(
            [{"name": "Submit", "bounds": (380, 280, 440, 320), "enabled": True}]
        )
        pipeline = LivePerceptionPipeline(
            transport=transport,
            arm="ordered_jpeg",
            candidate_provider=lambda _obs: candidates,
            clock_ns=clock,
        )
        obs = Observation(
            timestamp_ns=clock(),
            scene_id=3,
            intent_id=1,
            bounds=(0, 0, 800, 600),
            jpeg=_blank_jpeg(800, 600),
            instruction="Click Submit",
        )
        decision = asyncio.run(pipeline.decide(obs))
        self.assertEqual(len(session.client_turns), 1)
        self.assertEqual(len(session.tool_responses), 1)
        self.assertEqual(decision.scene_id, 3)
        self.assertEqual(decision.intent_id, 1)
        self.assertEqual(decision.point, (410, 300))  # snapped to unique UIA control center
        self.assertEqual(decision.tokens, 310)
        self.assertIsNotNone(decision.sent_ns)
        self.assertIsNotNone(decision.first_output_ns)
        self.assertIsNotNone(decision.tool_ns)
        assert decision.sent_ns is not None and decision.first_output_ns is not None and decision.tool_ns is not None
        self.assertLessEqual(decision.sent_ns, decision.first_output_ns)
        self.assertLessEqual(decision.first_output_ns, decision.tool_ns)

    def test_persistent_video_uses_realtime_input_and_legacy_desktop_click(self) -> None:
        clock = FakeClock()
        messages = [
            _ns(
                server_content=None,
                tool_call=_ns(
                    function_calls=[
                        _ns(id="call-2", name="desktop", args={"actions": ["click 250 500"]})
                    ]
                ),
                usage_metadata=_ns(total_token_count=200),
            )
        ]
        session = FakeLiveSession(messages)
        transport = GeminiLiveTransport(session, clock_ns=clock)
        transport.min_reply_ns = 0     # fake model answers in ~1 ms
        pipeline = LivePerceptionPipeline(
            transport=transport,
            arm="persistent_video",
            clock_ns=clock,
        )
        obs = Observation(
            timestamp_ns=2_000_000_000,
            scene_id=4,
            intent_id=1,
            bounds=(0, 0, 800, 600),
            jpeg=_blank_jpeg(800, 600),
            instruction="Click left button",
        )
        decision = asyncio.run(pipeline.decide(obs))
        self.assertEqual(len(session.client_turns), 0)
        self.assertEqual(len(session.realtime_inputs), 2)  # video + text
        self.assertIsNotNone(decision.point)
        assert decision.point is not None
        self.assertAlmostEqual(decision.point[0], 200, delta=2)
        self.assertAlmostEqual(decision.point[1], 300, delta=2)

    def test_interrupted_server_content_abstains(self) -> None:
        clock = FakeClock()
        messages = [
            _ns(
                server_content=_ns(interrupted=True, turn_complete=False),
                tool_call=None,
                usage_metadata=_ns(total_token_count=150),
            )
        ]
        session = FakeLiveSession(messages)
        transport = GeminiLiveTransport(session, clock_ns=clock)
        pipeline = LivePerceptionPipeline(transport=transport, arm="ordered_jpeg", clock_ns=clock)
        obs = Observation(
            timestamp_ns=clock(),
            scene_id=1,
            intent_id=1,
            bounds=(0, 0, 800, 600),
            jpeg=_blank_jpeg(800, 600),
            instruction="Stop!",
        )
        decision = asyncio.run(pipeline.decide(obs))
        self.assertIsNone(decision.point)
        self.assertEqual(decision.tokens, 150)

    def test_ocr_and_uia_candidate_converters(self) -> None:
        ocr = ocr_lines_to_candidates(
            [{"text": "OK", "box": (10, 20, 50, 40)}, {"text": "", "box": (0, 0, 10, 10)}],
            offset=(100, 200),
        )
        self.assertEqual(len(ocr), 1)
        self.assertEqual(ocr[0].bounds, (110, 220, 150, 240))
        self.assertEqual(ocr[0].source, "ocr")

    def test_micro_step_batch_and_full_action_vocabulary(self) -> None:
        clock = FakeClock()
        messages = [
            _ns(
                server_content=None,
                tool_call=_ns(
                    function_calls=[
                        _ns(
                            id="call-batch",
                            name="act",
                            args={
                                "steps": [
                                    {"op": "click", "x": 500, "y": 500, "expected_change_rect": [450, 450, 550, 550]},
                                    {"op": "type", "text": "hello world"},
                                    {"op": "key", "keys": "enter"},
                                    {"op": "scroll", "x": 500, "y": 500, "scroll_delta": -3},
                                ]
                            },
                        )
                    ]
                ),
                usage_metadata=_ns(total_token_count=320),
            )
        ]
        session = FakeLiveSession(messages)
        transport = GeminiLiveTransport(session, clock_ns=clock)
        pipeline = LivePerceptionPipeline(transport=transport, arm="ordered_jpeg", clock_ns=clock)
        obs = Observation(
            timestamp_ns=clock(),
            scene_id=10,
            intent_id=2,
            bounds=(3440, -255, 4520, 1665),  # DISPLAY2 portrait negative-top
            jpeg=_blank_jpeg(1080, 1920),
            instruction="Click search, type hello world, press enter, scroll down",
        )
        decision = asyncio.run(pipeline.decide(obs))
        self.assertIsNotNone(decision.point)
        self.assertEqual(len(transport.last_actions), 4)
        self.assertEqual([a.op for a in transport.last_actions], ["click", "type", "key", "scroll"])
        self.assertEqual(transport.last_actions[1].text, "hello world")
        self.assertEqual(transport.last_actions[2].keys, "enter")
        self.assertEqual(transport.last_actions[3].scroll_delta, -3)

        # Verify desktop command mapping on DISPLAY2 negative-top bounds
        cmds_click = action_spec_to_desktop_commands(transport.last_actions[0], obs.bounds)
        self.assertTrue(cmds_click[0].startswith("clickpx "))
        cmds_type = action_spec_to_desktop_commands(transport.last_actions[1], obs.bounds)
        self.assertEqual(cmds_type, ["type hello world"])
        cmds_key = action_spec_to_desktop_commands(transport.last_actions[2], obs.bounds)
        self.assertEqual(cmds_key, ["key enter"])
        cmds_scroll = action_spec_to_desktop_commands(transport.last_actions[3], obs.bounds)
        self.assertEqual(len(cmds_scroll), 2)
        self.assertTrue(cmds_scroll[0].startswith("movepx "))
        self.assertEqual(cmds_scroll[1], "scroll -3")

    def test_build_ocr_candidate_provider_snaps_target(self) -> None:
        clock = FakeClock()

        def fake_ocr(_bgr, origin):
            ox, oy = origin
            return [{"text": "Apply", "box": (ox + 100, oy + 200, ox + 180, oy + 240)}]

        messages = [
            _ns(
                server_content=None,
                tool_call=_ns(
                    function_calls=[
                        _ns(id="call-ocr", name="act", args={"target_label": "Apply"})
                    ]
                ),
                usage_metadata=_ns(total_token_count=190),
            )
        ]
        pipeline = LivePerceptionPipeline(
            transport=GeminiLiveTransport(FakeLiveSession(messages), clock_ns=clock),
            arm="ordered_jpeg",
            candidate_provider=build_ocr_candidate_provider(fake_ocr),
            clock_ns=clock,
        )
        obs = Observation(
            timestamp_ns=clock(),
            scene_id=1,
            intent_id=1,
            bounds=(3440, -255, 4520, 1665),
            jpeg=_blank_jpeg(1080, 1920),
            instruction="Click Apply",
        )
        dec = asyncio.run(pipeline.decide(obs))
        self.assertEqual(dec.point, (3580, -35))

    def test_consecutive_turns_drain_trailing_turn_complete_without_desync(self) -> None:
        """Regression for #177: trailing turn_complete+usage_metadata after tool_call."""
        clock = FakeClock()

        # Simulate real google.genai Live stream: a single shared queue of messages
        # where each receive() call yields until turn_complete (or caller breaks).
        stream = [
            # Turn 1: tool_call, then trailing turn_complete + usage_metadata
            _ns(
                server_content=None,
                tool_call=_ns(function_calls=[_ns(id="c1", name="act", args={"x": 200, "y": 300, "target_label": "A"})]),
                usage_metadata=None,
            ),
            _ns(
                server_content=_ns(turn_complete=True, interrupted=False),
                tool_call=None,
                usage_metadata=_ns(total_token_count=1853),
            ),
            # Turn 2: tool_call, then trailing turn_complete + usage_metadata
            _ns(
                server_content=None,
                tool_call=_ns(function_calls=[_ns(id="c2", name="act", args={"x": 400, "y": 500, "target_label": "B"})]),
                usage_metadata=None,
            ),
            _ns(
                server_content=_ns(turn_complete=True, interrupted=False),
                tool_call=None,
                usage_metadata=_ns(total_token_count=2100),
            ),
            # Turn 3: tool_call, then trailing turn_complete + usage_metadata
            _ns(
                server_content=None,
                tool_call=_ns(function_calls=[_ns(id="c3", name="act", args={"x": 600, "y": 700, "target_label": "C"})]),
                usage_metadata=None,
            ),
            _ns(
                server_content=_ns(turn_complete=True, interrupted=False),
                tool_call=None,
                usage_metadata=_ns(total_token_count=4125),
            ),
            # Turn 4: tool_call
            _ns(
                server_content=None,
                tool_call=_ns(function_calls=[_ns(id="c4", name="act", args={"x": 800, "y": 900, "target_label": "D"})]),
                usage_metadata=_ns(total_token_count=900),
            ),
        ]

        class StreamingLiveSession:
            def __init__(self) -> None:
                self.idx = 0
                self.sent = 0
                self.acks = 0

            async def send_client_content(self, *, turns, turn_complete=True):
                self.sent += 1

            async def send_tool_response(self, *, function_responses):
                self.acks += 1

            async def receive(self):
                while self.idx < len(stream):
                    msg = stream[self.idx]
                    self.idx += 1
                    yield msg
                    sc = getattr(msg, "server_content", None)
                    if sc and getattr(sc, "turn_complete", False):
                        return

        trailing_seen: list[int] = []
        session = StreamingLiveSession()
        transport = GeminiLiveTransport(
            session,
            clock_ns=clock,
            ack_tool_calls=True,
            on_trailing_tokens=trailing_seen.append,
        )
        pipeline = LivePerceptionPipeline(transport=transport, arm="ordered_jpeg", clock_ns=clock)
        jpeg = _blank_jpeg(800, 600)

        points = []
        for i in range(1, 5):
            obs = Observation(clock(), i, i, (0, 0, 800, 600), jpeg, f"Step {i}")
            dec = asyncio.run(pipeline.decide(obs))
            self.assertIsNotNone(dec.point, f"Turn {i} unexpectedly abstained (desync!)")
            points.append(dec.point)

        self.assertEqual(session.sent, 4)
        self.assertEqual(session.acks, 4)
        self.assertEqual(len(points), 4)
        # All 3 trailing turn_complete token counts were credited as trailing, not misattributed
        self.assertEqual(trailing_seen, [1853, 2100, 4125])
        self.assertEqual(transport.trailing_tokens, 1853 + 2100 + 4125)

    def test_build_uia_candidate_provider_snaps_low_res_drift_and_fences_monitor(self) -> None:
        clock = FakeClock()

        def fake_uia(_hwnd: int, _limit: int):
            return [
                # Monitor 1 control (outside DISPLAY2 bounds) -> must be filtered out
                {"name": "Seven", "bounds": (100, 100, 180, 140), "enabled": True},
                # Monitor 2 control inside DISPLAY2 portrait negative-top bounds
                {"name": "Seven", "bounds": (3652, 501, 3730, 543), "enabled": True},
                {"name": "Eight", "bounds": (3732, 501, 3810, 543), "enabled": True},
            ]

        # Simulate --low-resolution coarse point off by one row (y=476 instead of 522)
        # while target_label is right ("Seven") -> snaps to exact UIA center (3691, 522)!
        messages = [
            _ns(
                server_content=None,
                tool_call=_ns(
                    function_calls=[
                        _ns(
                            id="c-low",
                            name="act",
                            args={"x": 230, "y": 380, "target_label": "Seven"},
                        )
                    ]
                ),
                usage_metadata=_ns(total_token_count=980),
            )
        ]
        pipeline = LivePerceptionPipeline(
            transport=GeminiLiveTransport(FakeLiveSession(messages), clock_ns=clock),
            arm="ordered_jpeg",
            candidate_provider=build_uia_candidate_provider(lambda: 42, reader=fake_uia),
            clock_ns=clock,
        )
        obs = Observation(
            timestamp_ns=clock(),
            scene_id=1,
            intent_id=1,
            bounds=(3440, -255, 4520, 1665),
            jpeg=_blank_jpeg(1080, 1920),
            instruction="Click 7",
        )
        dec = asyncio.run(pipeline.decide(obs))
        self.assertEqual(dec.point, (3691, 522))

    def test_reprompt_missing_label_once_text_only(self) -> None:
        """Regression for #283: click omitting target_label triggers one text-only reprompt."""
        clock = FakeClock()
        stream = [
            # First reply omits target_label
            _ns(
                server_content=None,
                tool_call=_ns(function_calls=[_ns(id="c1", name="act", args={"x": 500, "y": 100})]),
                usage_metadata=_ns(total_token_count=300),
            ),
            _ns(
                server_content=_ns(turn_complete=True, interrupted=False),
                tool_call=None,
                usage_metadata=None,
            ),
            # Reprompt reply includes target_label="Red"
            _ns(
                server_content=None,
                tool_call=_ns(function_calls=[_ns(id="c2", name="act", args={"x": 520, "y": 100, "target_label": "Red"})]),
                usage_metadata=_ns(total_token_count=80),
            ),
        ]

        class TwoTurnSession:
            def __init__(self) -> None:
                self.idx = 0
                self.turns: list[dict] = []

            async def send_client_content(self, *, turns, turn_complete=True):
                self.turns.append(turns)

            async def send_tool_response(self, *, function_responses):
                pass

            async def receive(self):
                while self.idx < len(stream):
                    msg = stream[self.idx]
                    self.idx += 1
                    yield msg
                    sc = getattr(msg, "server_content", None)
                    if sc and getattr(sc, "turn_complete", False):
                        return

        session = TwoTurnSession()
        transport = GeminiLiveTransport(
            session,
            clock_ns=clock,
            ack_tool_calls=True,
            reprompt_missing_label=True,
        )
        pipeline = LivePerceptionPipeline(transport=transport, arm="ordered_jpeg", clock_ns=clock)
        obs = Observation(clock(), 1, 1, (0, 0, 800, 600), _blank_jpeg(800, 600), "Click Red")
        dec = asyncio.run(pipeline.decide(obs))
        # First turn had image+text; second turn was text-only reprompt (no inline_data!)
        self.assertEqual(len(session.turns), 2)
        self.assertTrue(all("inline_data" not in p for p in session.turns[1]["parts"]))
        self.assertIsNotNone(pipeline.last_intent)
        assert pipeline.last_intent is not None
        self.assertEqual(pipeline.last_intent.target_label, "Red")
        self.assertEqual(dec.tokens, 380)

    def test_reprompt_nearby_labels_text_only(self) -> None:
        """Regression for #289: nearby UIA candidate names reprompt returns exact label, 0 images."""
        clock = FakeClock()
        stream = [
            _ns(
                server_content=None,
                tool_call=_ns(function_calls=[_ns(id="c1", name="act", args={"x": 500, "y": 100, "target_label": ""})]),
                usage_metadata=_ns(total_token_count=260),
            ),
            _ns(
                server_content=_ns(turn_complete=True, interrupted=False),
                tool_call=None,
                usage_metadata=None,
            ),
            _ns(
                server_content=None,
                tool_call=_ns(function_calls=[_ns(id="c2", name="act", args={"target_label": "Red"})]),
                usage_metadata=_ns(total_token_count=65),
            ),
        ]

        class NearbySession:
            def __init__(self) -> None:
                self.idx = 0
                self.turns: list[dict] = []

            async def send_client_content(self, *, turns, turn_complete=True):
                self.turns.append(turns)

            async def send_tool_response(self, *, function_responses):
                pass

            async def receive(self):
                while self.idx < len(stream):
                    msg = stream[self.idx]
                    self.idx += 1
                    yield msg
                    sc = getattr(msg, "server_content", None)
                    if sc and getattr(sc, "turn_complete", False):
                        return

        session = NearbySession()
        transport = GeminiLiveTransport(session, clock_ns=clock, ack_tool_calls=True)
        pipeline = LivePerceptionPipeline(transport=transport, arm="ordered_jpeg", clock_ns=clock)
        obs = Observation(clock(), 1, 1, (0, 0, 800, 600), _blank_jpeg(800, 600), "Click Red")
        asyncio.run(pipeline.decide(obs))

        retry = asyncio.run(
            transport.reprompt_nearby_labels(
                ["Gray", "Dark red", "Red", "Orange"],
                reason="unverified_no_label",
            )
        )
        self.assertEqual(len(session.turns), 2)
        self.assertTrue(all("inline_data" not in p for p in session.turns[1]["parts"]))
        self.assertIn("Gray, Dark red, Red, Orange", session.turns[1]["parts"][0]["text"])
        self.assertEqual(retry.target_label, "Red")
        self.assertEqual(retry.tokens, 65)

    def test_uia_candidate_provider_scans_open_popup_menus_before_main_window(self) -> None:
        from v2_live_adapter import build_uia_candidate_provider

        main_hwnd = 1001
        popup_hwnd = 2002
        visited: list[int] = []

        def fake_reader(hwnd: int, limit: int):
            visited.append(hwnd)
            if hwnd == popup_hwnd:
                return [
                    {"name": "Folder", "bounds": (3500, 100, 3680, 130), "enabled": True, "control_type": "50011"},
                    {"name": "Shortcut", "bounds": (3500, 132, 3680, 162), "enabled": True, "control_type": "50011"},
                ][:limit]
            return [
                {"name": "Documents", "bounds": (3460, 300, 3600, 330), "enabled": True, "control_type": "50024"},
                # Monitor 1 control must be filtered out by obs.bounds
                {"name": "OffDisplay", "bounds": (100, 100, 200, 140), "enabled": True, "control_type": "50000"},
            ][:limit]

        provider = build_uia_candidate_provider(
            hwnd_provider=lambda: main_hwnd,
            max_controls=3,
            reader=fake_reader,
            popup_provider=lambda h, bounds: [popup_hwnd],
        )
        obs = Observation(
            timestamp_ns=1,
            scene_id=1,
            intent_id=1,
            bounds=(3440, -255, 4520, 1665),
            jpeg=_blank_jpeg(400, 300),
            instruction="Click Folder",
        )
        cands = provider(obs)
        # Popup scanned FIRST before main window
        self.assertEqual(visited, [popup_hwnd, main_hwnd])
        labels = [c.label for c in cands]
        self.assertEqual(labels, ["Folder", "Shortcut", "Documents"])

    def test_format_uia_control_list_compact_and_prioritizes_actionable(self) -> None:
        from v2_live_adapter import format_uia_control_list
        from live_perception import ControlCandidate

        cands = (
            ControlCandidate(label="PaneContainer", bounds=(0, 0, 100, 100), control_type="50033", enabled=True),
            ControlCandidate(label="Folder", bounds=(10, 10, 80, 30), control_type="50011", enabled=True),
            ControlCandidate(label="New", bounds=(10, 40, 80, 70), control_type="50031", enabled=True),
            ControlCandidate(label="New", bounds=(10, 40, 80, 70), control_type="50031", enabled=True),  # dup
            ControlCandidate(label="DisabledBtn", bounds=(10, 80, 80, 100), control_type="50000", enabled=False),
            ControlCandidate(label="A very long button label that exceeds thirty two characters", bounds=(10, 110, 80, 130), control_type="50000", enabled=True),
        )
        text = format_uia_control_list(cands, max_items=4)
        self.assertTrue(text.startswith("Visible controls: Menu:Folder, Split:New, Btn:A very long"))
        self.assertNotIn("DisabledBtn", text)
        self.assertEqual(text.count("Split:New"), 1)
        self.assertIn("PaneContainer", text)

    def test_parallel_function_calls_all_preserved_and_acked(self) -> None:
        clock = FakeClock()
        acked: list[list[dict]] = []

        class ParallelSession:
            async def send_client_content(self, *, turns, turn_complete=True):
                pass

            async def send_tool_response(self, *, function_responses):
                acked.append(list(function_responses))

            async def receive(self):
                yield _ns(
                    server_content=_ns(turn_complete=True, interrupted=False),
                    tool_call=_ns(
                        function_calls=[
                            _ns(id="p1", name="act", args={"op": "click", "x": 100, "y": 200, "target_label": "One"}),
                            _ns(id="p2", name="act", args={"op": "click", "x": 300, "y": 200, "target_label": "Plus"}),
                            _ns(id="p3", name="act", args={"op": "type", "text": "2"}),
                        ]
                    ),
                    usage_metadata=_ns(total_token_count=310),
                )

        transport = GeminiLiveTransport(ParallelSession(), clock_ns=clock, ack_tool_calls=True)
        pipeline = LivePerceptionPipeline(transport=transport, arm="ordered_jpeg", clock_ns=clock)
        obs = Observation(clock(), 1, 1, (0, 0, 800, 600), _blank_jpeg(800, 600), "Compute 1+2")
        asyncio.run(pipeline.decide(obs))
        self.assertEqual([a.op for a in transport.last_actions], ["click", "click", "type"])
        self.assertEqual([a.target_label for a in transport.last_actions[:2]], ["One", "Plus"])
        self.assertEqual(len(acked), 1)
        self.assertEqual([r["id"] for r in acked[0]], ["p1", "p2", "p3"])


if __name__ == "__main__":
    unittest.main()


class EarlyCallTests(unittest.TestCase):
    def test_video_arm_drops_a_call_too_soon_to_answer_the_request(self) -> None:
        early = _ns(tool_call=_ns(function_calls=[_ns(id="e1", name="act", args={"op": "click", "target_label": "Two"})]),
                    server_content=None)
        done = _ns(tool_call=None, server_content=_ns(turn_complete=True, interrupted=False))
        real = _ns(tool_call=_ns(function_calls=[_ns(id="r1", name="act", args={"op": "click", "target_label": "Plus"})]),
                   server_content=None)
        stream = iter([early, done, real])
        times = iter([100_000_000, 110_000_000, 600_000_000])

        class Session(FakeLiveSession):
            async def receive(self):
                for msg in stream:
                    yield msg

        session = Session([])
        transport = GeminiLiveTransport(session, clock_ns=lambda: next(times), ack_tool_calls=True)
        call, *_ = asyncio.run(transport._receive_turn(drain_stale_calls=True, not_before_ns=250_000_000))
        self.assertEqual(call.id, "r1")
        self.assertEqual(transport.early_calls_dropped, 1)
        stale_ack = session.tool_responses[0][0]
        self.assertEqual((stale_ack["id"], stale_ack["response"]["ok"]), ("e1", False))


class DuplicateCandidateTests(unittest.TestCase):
    def test_same_element_read_twice_is_listed_once(self):
        import types
        item = {"name": "Rename", "bounds": [10, 10, 50, 40], "control_type": "50011", "enabled": True}
        prov = build_uia_candidate_provider(lambda: 1, reader=lambda h, n: [item], popup_provider=lambda h, b: [2])
        cands = prov(types.SimpleNamespace(bounds=(0, 0, 100, 100)))
        self.assertEqual([c.label for c in cands], ["Rename"])


class KeyWordCoercionTests(unittest.TestCase):
    def _payload(self):
        from live_perception import FramePayload
        return FramePayload(arm="persistent_video", scene_id=1, intent_id=1, bounds=(0, 0, 1000, 1000),
                            images=(b"x",), image_size=(1000, 1000))

    def test_word_sent_as_key_is_typed(self):
        from v2_live_adapter import _parse_single_act_dict
        spec = _parse_single_act_dict({"op": "key", "keys": "Archives", "target_label": "Btn:New"}, self._payload())
        self.assertEqual((spec.op, spec.text, spec.keys, spec.target_label), ("type", "Archives", "", None))

    def test_real_keys_stay_keys(self):
        from v2_live_adapter import _parse_single_act_dict, looks_like_text_not_keys
        for keys in ("enter", "Escape", "F2", "ctrl+shift+n", "a", "Page Down", "delete", "ctrl+click", "Tab"):
            self.assertFalse(looks_like_text_not_keys(keys), keys)
            self.assertEqual(_parse_single_act_dict({"op": "key", "keys": keys}, self._payload()).op, "key")


class CtrlClickTests(unittest.TestCase):
    def test_ctrl_click_key_becomes_click_with_ctrl(self):
        from live_perception import FramePayload
        from v2_live_adapter import _parse_single_act_dict
        payload = FramePayload(arm="persistent_video", scene_id=1, intent_id=1, bounds=(0, 0, 1000, 1000),
                               images=(b"x",), image_size=(1000, 1000))
        spec = _parse_single_act_dict({"op": "key", "keys": "ctrl+click", "target_label": "Item:a.slipdata"}, payload)
        self.assertEqual((spec.op, spec.keys, spec.target_label), ("click", "ctrl", "Item:a.slipdata"))
        plain = _parse_single_act_dict({"op": "key", "keys": "ctrl+click"}, payload)
        self.assertEqual(plain.op, "key")                  # no target: left as-is


class KeyWithTextTests(unittest.TestCase):
    def test_key_op_with_text_only_types(self):
        from live_perception import FramePayload
        from v2_live_adapter import _parse_single_act_dict
        payload = FramePayload(arm="persistent_video", scene_id=1, intent_id=1, bounds=(0, 0, 1000, 1000),
                               images=(b"x",), image_size=(1000, 1000))
        spec = _parse_single_act_dict({"op": "key", "text": "Start"}, payload)
        self.assertEqual((spec.op, spec.text), ("type", "Start"))


class DragAliasTests(unittest.TestCase):
    def _payload(self):
        from live_perception import FramePayload
        return FramePayload(arm="persistent_video", scene_id=1, intent_id=1, bounds=(0, 0, 1000, 1000),
                            images=(b"x",), image_size=(1000, 1000))

    def _drag(self, step):
        acts = parse_tool_call_to_actions({"name": "act", "args": {"steps": [step]}}, self._payload())
        return acts[0].point, acts[0].end_point

    def test_aliases(self):
        self.assertEqual(self._drag({"op": "drag", "x": 100, "y": 250, "x2": 300, "y2": 350}), ((100, 250), (300, 350)))
        self.assertEqual(self._drag({"op": "drag", "x": 100, "y": 250, "end_x": 300, "end_y": 350}), ((100, 250), (300, 350)))
        self.assertEqual(self._drag({"op": "drag", "from": [100, 250], "to": [300, 350]}), ((100, 250), (300, 350)))
        self.assertEqual(self._drag({"op": "drag", "x": 100, "y": 250, "width": 200, "height": 100}), ((100, 250), (300, 350)))
        self.assertEqual(self._drag({"op": "drag", "x": 100, "y": 250, "x2": 300}), ((100, 250), (300, 250)))

    def test_long_act_runs_first_eight(self):
        steps = [{"op": "key", "keys": "a"}] * 11
        acts = parse_tool_call_to_actions({"name": "act", "args": {"steps": steps}}, self._payload())
        self.assertEqual(len(acts), 8)

    def test_act_problem_names_the_step(self):
        from v2_live_adapter import act_problem
        self.assertIn("step 2 has op 'select'", act_problem({"steps": [{"op": "click"}, {"op": "select"}]}))


class KeyTextCoercionTests(unittest.TestCase):
    def test_type_delete_and_ctrl_a_are_keys(self):
        from live_perception import FramePayload
        pl = FramePayload(arm="persistent_video", scene_id=1, intent_id=1, bounds=(0, 0, 1000, 1000),
                          images=(b"x",), image_size=(1000, 1000))
        for t, k in (("Delete", "delete"), ("ctrl+a", "ctrl+a")):
            a = parse_tool_call_to_actions({"name": "act", "args": {"op": "type", "text": t}}, pl)[0]
            self.assertEqual((a.op, a.keys), ("key", k))


class TypeWithKeysTests(unittest.TestCase):
    def test_type_with_only_keys_is_a_key(self):
        from live_perception import FramePayload
        pl = FramePayload(arm="persistent_video", scene_id=1, intent_id=1, bounds=(0, 0, 1000, 1000),
                          images=(b"x",), image_size=(1000, 1000))
        a = parse_tool_call_to_actions({"name": "act", "args": {"op": "type", "keys": "Delete"}}, pl)[0]
        self.assertEqual((a.op, a.keys), ("key", "Delete"))


class WordChordTests(unittest.TestCase):
    def test_letters_joined_by_plus_are_a_word(self):
        from live_perception import FramePayload
        pl = FramePayload(arm="persistent_video", scene_id=1, intent_id=1, bounds=(0, 0, 1000, 1000),
                          images=(b"x",), image_size=(1000, 1000))
        a = parse_tool_call_to_actions({"name": "act", "args": {"op": "key", "keys": "p+a+r+t+y"}}, pl)[0]
        self.assertEqual((a.op, a.text), ("type", "party"))
        b = parse_tool_call_to_actions({"name": "act", "args": {"op": "key", "keys": "ctrl+shift+t"}}, pl)[0]
        self.assertEqual(b.op, "key")


class WordChordTests(unittest.TestCase):
    def test_letters_joined_by_plus_are_a_word(self):
        from live_perception import FramePayload
        pl = FramePayload(arm="persistent_video", scene_id=1, intent_id=1, bounds=(0, 0, 1000, 1000),
                          images=(b"x",), image_size=(1000, 1000))
        a = parse_tool_call_to_actions({"name": "act", "args": {"op": "key", "keys": "p+a+r+t+y"}}, pl)[0]
        self.assertEqual((a.op, a.text), ("type", "party"))
        b = parse_tool_call_to_actions({"name": "act", "args": {"op": "key", "keys": "ctrl+shift+t"}}, pl)[0]
        self.assertEqual(b.op, "key")
