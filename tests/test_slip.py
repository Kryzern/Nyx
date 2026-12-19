import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import asyncio
import io
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import cv2
import numpy as np
from google import genai

import blender_ui
import desktop
import pointer
import slip
from streaming import StreamCapture


class BlenderTests(unittest.TestCase):
    def test_mesh_result_is_not_surface_or_second_choice(self):
        row = ("Add (Shift A) Mesh @ Torus", (1, 10, 150, 26))
        surface = ("Add (Shift A) Surface Nurbs Torus", (1, 35, 220, 49))
        self.assertTrue(blender_ui.first_mesh([row, surface], "torus"))
        self.assertFalse(blender_ui.first_mesh([surface], "torus"))
        self.assertFalse(blender_ui.first_mesh([("Add Mesh Cone", (1, 0, 100, 7)), row], "torus"))
        self.assertFalse(blender_ui.active_object([("(1) Collection I Cone", None)], "torus"))
        self.assertTrue(blender_ui.active_object([("(1) Collection I Torus.001", None)], "torus"))

    def test_logged_blender_attempts(self):
        desk = desktop.Desktop(True)
        desk.dispatch = Mock()
        with patch("desktop.win32gui.GetForegroundWindow", return_value=55), \
                patch("desktop.win32gui.IsWindow", return_value=True), \
                patch("desktop.win32gui.GetClassName", return_value="GHOST_WindowClass"), \
                patch("desktop.executable", return_value="blender.exe"), \
                patch("desktop.window", return_value="Blender"), \
                patch("blender_ui.add_mesh", return_value="Collection I Torus") as add:
            bad = desk.run(["key esc", "key shift+a", "key m", "key e", "key s", "key t"])
            self.assertEqual(bad["dispatched"], 0)
            result = desk.run(["key f3", "type Torus", "key enter"])
            self.assertIn("Torus", result["verified_object"])
            add.assert_called_once_with(desk, 55, "torus", 0)
            desk.dispatch.assert_not_called()
            self.assertEqual(desk.run(["key x", "key enter"])["dispatched"], 2)
            self.assertEqual(desk.run(["key escape", "key x", "key enter"])["dispatched"], 0)
            add.side_effect = ValueError("Wrong result")
            failed = desk.run(["addmesh Torus"])
            guard = slip.TurnGuard()
            guard.record(["addmesh Torus"], failed)
            self.assertTrue(guard.paused)
            self.assertNotIn("verified_object", failed)

    def test_search_keys_and_invalid_names(self):
        self.assertEqual(desktop.parse("key f3"), ("key", ["f3"]))
        self.assertEqual(desktop.parse("keyboard escape"), ("key", ["esc"]))
        with self.assertRaises(ValueError):
            desktop.parse("addmesh Torus extra")


class StreamTests(unittest.TestCase):
    def test_heartbeat_and_unconditional_native_detail(self):
        desk = Mock()
        frame = np.zeros((400, 2000, 4), np.uint8)
        desk.pixels.return_value = frame
        stream = StreamCapture()
        def width(payload):
            return cv2.imdecode(np.frombuffer(payload, np.uint8), 1).shape[1]
        self.assertEqual(width(stream.capture(desk, 0)), 1720)
        self.assertIsNone(stream.capture(desk, 1))
        self.assertEqual(width(stream.capture(desk, 5)), 1720)
        frame[:8, :8] = 255
        self.assertIsNone(stream.capture(desk, 6))
        jpeg = stream.capture(desk, 6.1, detail=True)
        self.assertEqual(width(jpeg), 2000)
        self.assertEqual(jpeg, desktop.Desktop.jpeg(frame))
        frame[40:120, 100:500] = 255
        self.assertIsNotNone(stream.capture(desk, 7))

    def test_early_release_requires_a_stable_transition(self):
        desk = Mock()
        desk.stop.is_set.return_value = False
        a = np.zeros((100, 200, 3), np.uint8)
        b = a.copy()
        b[:50] = 255
        c = b.copy()
        c[50:] = 255
        desk.pixels.side_effect = [a, b, c, c]
        stream = StreamCapture()
        stream.capture(desk, 0, detail=True)
        with patch("streaming.time.perf_counter", return_value=1):
            jpeg = stream.capture(desk, 1, detail=True, follow=True, deadline=1.08)
        self.assertEqual(jpeg, desktop.Desktop.jpeg(c))
        self.assertEqual(desk.stop.wait.call_count, 2)

    def test_direct_bgra_encode_preserves_channels(self):
        frame = np.random.default_rng(34).integers(0, 256, (128, 128, 4), dtype=np.uint8)
        self.assertEqual(desktop.Desktop.jpeg(frame), desktop.Desktop.jpeg(frame[:, :, :3].copy()))


class ControllerTests(unittest.TestCase):
    def test_via_only_proceeds_when_previous_disappears_and_next_appears(self):
        desk = desktop.Desktop(True)
        desk.dispatch = Mock()
        missing = desktop.MissingButton("missing")
        with patch("desktop.win32gui.GetForegroundWindow", return_value=12), \
                patch("desktop.win32process.GetWindowThreadProcessId", return_value=(1, 2)), \
                patch("desktop.window", return_value="Fixture"), \
                patch("desktop.button_center", side_effect=[
                    (10, 20), missing, (10, 20), missing, missing, missing, (30, 40)
                ]):
            result = desk.run(["via A", "via B"])
        self.assertEqual(result["dispatched"], 2, result)
        self.assertEqual(result["pixels"], [(10, 20), (30, 40)])

    def test_via_rejects_overlapping_targets_and_mixed_actions(self):
        desk = desktop.Desktop(True)
        desk.dispatch = Mock()
        with patch("desktop.win32gui.GetForegroundWindow", return_value=12), \
                patch("desktop.win32process.GetWindowThreadProcessId", return_value=(1, 2)), \
                patch("desktop.window", return_value="Fixture"), \
                patch("desktop.button_center", return_value=(1, 1)):
            for commands in (["via A", "via B"], ["via A", "button B"], ["via A", "via a"]):
                result = desk.run(commands)
                self.assertTrue(result["route_failed"])
                guard = slip.TurnGuard()
                guard.record(commands, result)
                self.assertTrue(guard.paused)
        desk.dispatch.assert_not_called()

    def test_via_stops_when_superseded(self):
        desk = desktop.Desktop(True)
        def dispatch(*args):
            desk.instruction_id += 1
        desk.dispatch = dispatch
        with patch("desktop.win32gui.GetForegroundWindow", return_value=12), \
                patch("desktop.win32process.GetWindowThreadProcessId", return_value=(1, 2)), \
                patch("desktop.window", return_value="Fixture"), \
                patch("desktop.button_center", side_effect=[(1, 1), desktop.MissingButton("absent")]):
            result = desk.run(["via A", "via B"])
        self.assertEqual(result["dispatched"], 1)
        self.assertIn("interrupted", result["error"])

    def test_named_button_preflight_and_no_screen(self):
        desk = desktop.Desktop(True)
        desk.dispatch = Mock()
        with patch("desktop.win32gui.GetForegroundWindow", return_value=12), \
                patch("desktop.window", return_value="Fixture"), \
                patch("desktop.button_center", side_effect=[(100, 200), ValueError("ambiguous")]) as resolve:
            desk.allow_ocr = False
            self.assertIn("error", desk.run(["button 4"]))
            resolve.assert_not_called()
            desk.allow_ocr = True
            self.assertIn("ambiguous", desk.run(["button 4", "button 4", "button 9"])["error"])
            desk.dispatch.assert_not_called()

    def test_named_button_invoke_refusal_never_falls_back(self):
        cursor = pointer.Pointer()
        cursor.overlay = Mock()
        with patch("pointer.gui.WindowFromPoint", return_value=12), \
                patch("pointer.gui.GetAncestor", return_value=5), \
                patch("pointer.gui.GetForegroundWindow", return_value=5), \
                patch("pointer.invoke_button", return_value=False), \
                patch("pointer.gui.PostMessage") as post:
            with self.assertRaises(ValueError):
                cursor.route("button", (300, 400), 12, label="Save")
            post.assert_not_called()

    def test_native_invoke_does_not_also_post_mouse_click(self):
        cursor = pointer.Pointer()
        cursor.overlay = Mock()
        with patch("pointer.gui.WindowFromPoint", return_value=12), \
                patch("pointer.gui.GetAncestor", return_value=5), \
                patch("pointer.gui.GetForegroundWindow", return_value=5), \
                patch("pointer.invoke_button", return_value=True) as invoke, \
                patch("pointer.gui.PostMessage") as post:
            cursor.route("clickpx", (300, 400), 12, native=True)
            invoke.assert_called_once_with((300, 400), 12)
            post.assert_not_called()
            invoke.side_effect = InterruptedError("changed")
            with self.assertRaises(InterruptedError):
                cursor.route("clickpx", (300, 400), 12, native=True)
            post.assert_not_called()

    def test_quoted_labels_and_literal_typing(self):
        self.assertEqual(desktop.parse('clicktext "Advanced display"'), ("clicktext", "Advanced display"))
        self.assertEqual(desktop.parse('type "Advanced display"'), ("type", '"Advanced display"'))

    def test_pick_rechecks_pixels_and_window_before_click(self):
        desk = desktop.Desktop()
        desk.monitor = dict(left=0, top=0, width=1600, height=900)
        desk.capture = Mock()
        image = np.zeros((300, 500, 4), np.uint8)
        desk.capture.grab.side_effect = [image, image[20:40, 30:90], np.ones((20, 60, 4), np.uint8)]
        with patch("desktop.win32gui.GetWindowRect", return_value=(900, 100, 1400, 400)), \
                patch("desktop.win32gui.GetForegroundWindow", return_value=123), \
                patch("desktop.window", return_value="test"), \
                patch("desktop.read_lines", return_value=[("Details", (30, 20, 90, 40))]):
            row = desk.run(["inspect"])["rows"][0][0]
            self.assertEqual(desk.run(["clickwin 500 500"])["pixels"], [(1150, 250)])
            self.assertEqual(desk.run([f"pick {row}"])["pixels"], [(960, 130)])
            self.assertIn("Row changed", desk.run([f"pick {row}"])["error"])

    def test_settings_prefers_host_frame_and_routes_win_i(self):
        self.assertEqual(desktop.parse("key win+i"), ("open", "settings"))
        with patch("desktop.win32gui.EnumWindows", lambda fn, _: [fn(i, None) for i in (1, 2, 3)]), \
                patch("desktop.win32gui.IsWindowVisible", return_value=True), \
                patch("desktop.win32gui.GetWindowText", return_value="Settings"), \
                patch("desktop.executable", side_effect=["systemsettings.exe", "chrome.exe", "applicationframehost.exe"]):
            self.assertEqual(desktop.resolve_window("Settings"), 3)

    def test_snap_does_not_guess_between_adjacent_controls(self):
        desk = desktop.Desktop()
        desk.monitor = dict(width=1001, height=1001, left=0, top=0)
        image = np.zeros((129, 129, 4), np.uint8)
        image[59:70, 48:59, :3] = (190, 200, 120)
        image[59:70, 70:81, :3] = (190, 120, 200)
        desk.capture = Mock()
        desk.capture.grab.return_value = image
        self.assertIn("error", desk.run(["snap 500 500"]))
        self.assertEqual(desk.run(["snap 500 500 #c578be"])["pixels"], [(511, 500)])

    def test_server_requires_stable_name_not_icon_position(self):
        desk = desktop.Desktop(True)
        desk.focused = 42
        desk.monitor = dict(left=0, top=0)
        desk.servers = Mock(return_value=[dict(x=36, y=109), dict(x=36, y=157)])
        desk.stop.wait = Mock(return_value=False)
        desk.dispatch = Mock(side_effect=lambda op, point: setattr(desk.pointer, "position", point))
        with patch("desktop.win32gui.GetForegroundWindow", return_value=42), \
                patch("desktop.executable", return_value="discord.exe"), \
                patch("desktop.window", side_effect=["Discord", "@tempest - Discord",
                      "#general | Hugging Face - Discord", "#general | Hugging Face - Discord",
                      "Discord", "Discord"]):
            desk.hover_text = Mock(side_effect=["Green", "Hugging Face", "Hugging Face"])
            result = desk.run(["server huggingface"])
            self.assertEqual(result["verified_server"], "Hugging Face")
            self.assertEqual([c.args for c in desk.dispatch.call_args_list if c.args[0] == "server"],
                             [("server", (36, 157))])
            desk.dispatch.reset_mock()
            desk.hover_text = Mock(side_effect=["Green", "Hugging Face", "Other"])
            self.assertIn("error", desk.run(["server huggingface"]))
            self.assertTrue(all(c.args[0] == "movepx" for c in desk.dispatch.call_args_list))

    def test_channel_selection_is_verified_and_not_repeated(self):
        desk = desktop.Desktop(True)
        desk.focused = 42
        desk.dispatch = Mock()
        desk.channel_point = Mock(return_value=(142, 300))
        before = "#rules | Hugging Face - Discord"
        after = "#general | Hugging Face - Discord"
        with patch("desktop.win32gui.GetForegroundWindow", return_value=42), \
                patch("desktop.executable", return_value="discord.exe"), \
                patch("desktop.window", side_effect=[before, before, after, after, after, after]):
            self.assertEqual(desk.run(["channel general"])["verified_channel"], "general")
            self.assertTrue(desk.run(["channel #general"])["already_selected"])
            desk.dispatch.assert_called_once_with("channel", (142, 300))

    def test_server_rail_uses_window_offset_and_rejects_badges(self):
        image = np.zeros((320, 72, 4), np.uint8)
        cv2.circle(image, (36, 157), 20, (30, 203, 255, 255), -1)
        cv2.circle(image, (2, 157), 5, (255, 255, 255, 255), -1)
        desk = desktop.Desktop()
        desk.capture = Mock()
        desk.capture.grab.return_value = image
        with patch("desktop.executable", return_value="discord.exe"), \
                patch("desktop.win32gui.GetForegroundWindow", return_value=123), \
                patch("desktop.win32gui.GetWindowText", return_value="Discord"), \
                patch("desktop.win32gui.GetWindowRect", return_value=(200, 100, 1000, 420)), \
                patch("desktop.user.GetDpiForWindow", return_value=96):
            icons = desk.run(["servers"])["icon_centers_px"]
            self.assertEqual(icons, [{"x": 236, "y": 257, "color": "#ffcb1e"}])
            self.assertEqual(desk.run(["movepx 236 257"])["pixels"], [(236, 257)])

    def test_resume_only_from_terminal(self):
        desk = desktop.Desktop(True)
        desk.focused = 42
        with patch("desktop.win32gui.GetForegroundWindow", return_value=1), \
                patch("desktop.win32gui.IsWindow", return_value=True), \
                patch("desktop.win32gui.GetClassName", side_effect=["ConsoleWindowClass", "Other"]), \
                patch("desktop.activate") as activate:
            self.assertTrue(desk.resume_target())
            self.assertFalse(desk.resume_target())
            activate.assert_called_once_with(42)

    def test_pixel_spaces_and_virtual_target_change(self):
        desk = desktop.Desktop()
        desk.monitor = dict(width=3440, height=1440, left=0, top=0)
        preview = desk.run(["click 208 97", "clickpx 208 97", "movepx 3439 1439"])
        self.assertEqual(preview["pixels"], [(715, 140), (208, 97), (3439, 1439)])
        desk.execute = True
        desk.pointer.overlay = Mock()
        with patch("desktop.win32api.SetCursorPos") as move, \
                patch("desktop.win32gui.GetForegroundWindow", return_value=2), \
                patch("desktop.window", return_value="test"), \
                patch("desktop.win32gui.GetAncestor", return_value=2), \
                patch("desktop.win32gui.GetClassName", return_value="Button"), \
                patch("desktop.executable", return_value="test.exe"), \
                patch("desktop.win32gui.GetWindowRect", return_value=(0, 0, 600, 600)), \
                patch("desktop.win32gui.WindowFromPoint", side_effect=[1, 1, 3]), \
                patch("desktop.win32gui.PostMessage") as post:
            self.assertIn("error", desk.run(["clickpx 3440 0"]))
            self.assertIn("Target changed", desk.run(["clickpx 208 97"])["error"])
            post.assert_not_called()
            move.assert_not_called()

    def test_virtual_click_and_wheel_do_not_move_system_pointer(self):
        cursor = pointer.Pointer()
        cursor.overlay = Mock()
        with patch("pointer.gui.WindowFromPoint", return_value=12), \
                patch("pointer.gui.GetAncestor", return_value=5), \
                patch("pointer.gui.GetForegroundWindow", return_value=5), \
                patch("pointer.gui.ScreenToClient", return_value=(40, 60)), \
                patch("pointer.win32api.SetCursorPos") as move, \
                patch("pointer.win32api.mouse_event") as mouse, \
                patch("pointer.gui.PostMessage") as post:
            cursor.route("click", (300, 400), 12)
            cursor.scroll(-1)
            self.assertEqual([c.args[1] for c in post.call_args_list], [512, 513, 514, 522])
            self.assertEqual(post.call_args_list[1].args[3], 40 | (60 << 16))
            self.assertEqual(post.call_args_list[-1].args[3], 300 | (400 << 16))
            move.assert_not_called()
            mouse.assert_not_called()

    def test_native_label_offset_and_ambiguity(self):
        desk = desktop.Desktop()
        desk.monitor = dict(width=3440, height=1440, left=0, top=0)
        desk.capture = Mock()
        image = np.zeros((640, 500, 4), np.uint8)
        desk.capture.grab.return_value = image
        with patch("desktop.win32gui.GetWindowRect", return_value=(300, 200, 1800, 840)):
            for y in (150, 420):
                cv2.putText(image, "Tempest", (122, y), 0, .7, (255, 255, 255, 255), 1, cv2.LINE_AA)
                result = desk.run(["clicktext-left Tempest"])
                if y == 150:
                    desk.capture.grab.assert_called_with((300, 200, 800, 840))
                    x, y_center = result["pixels"][0]
                    self.assertAlmostEqual(x, 462, delta=3)
                    self.assertAlmostEqual(y_center, 344, delta=3)
                else:
                    self.assertIn("2 exact OCR matches", result["error"])

    def test_focus_recovery_and_later_focus_loss(self):
        desk = desktop.Desktop(True)
        denied = desktop.win32gui.error(0, "SetForegroundWindow", "No error message is available")
        with patch("desktop.resolve_window", return_value=42), \
                patch("desktop.win32gui.GetForegroundWindow", return_value=1) as fg, \
                patch("desktop.win32gui.GetWindowText", return_value="test"), \
                patch("desktop.win32gui.IsWindow", return_value=True), \
                patch("desktop.win32gui.IsIconic", return_value=False), \
                patch("desktop.win32api.GetAsyncKeyState", return_value=0), \
                patch("desktop.send") as send, \
                patch("desktop.win32gui.SetForegroundWindow") as activate:
            activate.side_effect = [denied, None]
            send.side_effect = lambda events: setattr(fg, "return_value", 42)
            result = desk.run(["open discord", "wait 2000"])
            self.assertEqual(result["dispatched"], 1, result)
            self.assertEqual(activate.call_count, 2)
            fg.return_value = 1
            self.assertIn("Focused app changed", desk.run(["type hello"])["error"])
            send.assert_called_once()

    def test_discord_is_not_a_matching_title_in_claude(self):
        self.assertEqual(desktop.parse("open Discord"), ("focus", "discord"))
        with patch("desktop.win32gui.EnumWindows", lambda fn, _: [fn(i, None) for i in (1, 2)]), \
                patch("desktop.win32gui.IsWindowVisible", return_value=True), \
                patch("desktop.win32gui.GetWindowText", return_value="Discord"), \
                patch("desktop.executable", side_effect=["claude.exe", "discord.exe", "claude.exe", "chrome.exe"]):
            self.assertEqual(desktop.resolve_window("discord"), 2)
            with self.assertRaises(ValueError):
                desktop.resolve_window("discord")

    def test_no_partial_dispatch_on_invalid_batch(self):
        desk = slip.Desktop(True)
        desk.dispatch = Mock()
        for commands in (["click 100 100", "click -1 100"],
                         ["open browser", "type wrong window"], ["key ctrl+unknown"]):
            self.assertIn("error", desk.run(commands))
        desk.dispatch.assert_not_called()

    def test_focus_change_stops_batch(self):
        desk = slip.Desktop(True)
        desk.dispatch = Mock()
        with patch("desktop.win32gui.GetForegroundWindow", side_effect=[1, 1, 2, 2]), \
                patch("desktop.win32gui.GetWindowText", return_value="test"):
            result = desk.run(["click 10 20", "type text"])
        self.assertEqual(result["dispatched"], 1)
        self.assertIn("Foreground changed", result["error"])

    def test_local_model(self):
        args = SimpleNamespace(task="launch calculator", text_only=True, port=8080, model="test")
        desk = slip.Desktop(True)
        desk.dispatch = Mock()
        with patch("requests.Session.post") as post, patch("model_policy.Audit.record") as record:
            post.return_value.json.side_effect = [
                {"choices": [{"message": {"content": json.dumps(obj)}}]}
                for obj in [{"actions": ["open calculator"]}, {"done": "ok"}]]
            slip.local(desk, args)
            self.assertEqual(record.call_count, 2)
        desk.dispatch.assert_called_once_with("open", "calculator")


class LiveTests(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_route_does_not_start_a_model_turn(self):
        session = AsyncMock()
        desk = Mock(instruction_id=0)
        desk.run.return_value = {"preview": True, "dispatched": 0}
        with patch("slip.sys.stdin", ["/via Project list > Weekly reports\n"]):
            await slip.terminal(session, desk, slip.TurnGuard(), slip.Frames())
        desk.run.assert_called_once_with(["via Project list", "via Weekly reports"])
        session.send_client_content.assert_not_awaited()
        session.send_realtime_input.assert_not_awaited()

    async def test_taps_use_desktop_and_validate_entire_batch(self):
        session = AsyncMock()
        desk = Mock()
        desk.run.return_value = {"dispatched": 2}
        async def messages():
            for xy in ([1, 2, 3], [1, 2, 3, 1001], [1, 2, 3, 4]):
                call = SimpleNamespace(name="tap", id="x", args={"xy": xy})
                yield SimpleNamespace(server_content=None, tool_call=SimpleNamespace(function_calls=[call]))
            raise asyncio.CancelledError
        session.receive = messages
        with self.assertRaises(asyncio.CancelledError):
            await slip.receive(session, desk, fast=True)
        desk.run.assert_called_once_with(["click 1 2", "click 3 4"])
        self.assertEqual(session.send_tool_response.await_count, 3)

    async def test_click_feedback_uses_fresh_turn_not_background_tick(self):
        desk = Mock()
        desk.run.return_value = {"visual_change": "click", "dispatched": 1, "preview": False}
        desk.stop.is_set.return_value = False
        frames = slip.Frames()
        frames.instruction = "Select the result"
        frames.after = AsyncMock()
        frames.prompt = AsyncMock()
        call = SimpleNamespace(name="desktop", id="a", args={"actions": ["click 300 120"]})
        turns = iter([call])

        async def messages():
            action = next(turns, None)
            if action is None:
                raise asyncio.CancelledError
            yield SimpleNamespace(server_content=None, tool_call=SimpleNamespace(function_calls=[action]))

        session = SimpleNamespace(receive=messages, send_tool_response=AsyncMock())
        with self.assertRaises(asyncio.CancelledError):
            await slip.receive(session, desk, frames=frames, fast=True)
        frames.after.assert_not_awaited()
        frames.prompt.assert_awaited_once()
        self.assertIn(frames.instruction, frames.prompt.await_args.args[2])
        reply = session.send_tool_response.await_args.kwargs["function_responses"][0]
        self.assertEqual(reply["scheduling"], "SILENT")
        self.assertEqual(reply["id"], "a")

    async def test_superseded_follow_up_never_sends(self):
        frames = slip.Frames()
        frames.instruction = "new request"
        frames.revision = 2
        session = AsyncMock()
        await frames.prompt(session, Mock(), "old request", revision=1)
        session.send_client_content.assert_not_awaited()

    def test_feedback_guard(self):
        frames = slip.Frames()
        frames.instruction = "test"
        for fields in ({"preview": True}, {"error": "missed"}, {"visual_change": "move"}):
            self.assertFalse(frames.can_follow({"visual_change": "click"} | fields))
        frames.steps = 6
        self.assertFalse(frames.can_follow({"visual_change": "scroll"}))

    async def test_prompt_binds_current_frame_and_instruction_in_one_turn(self):
        frames = slip.Frames()
        session = AsyncMock()
        desk = Mock()
        desk.frame.side_effect = [b"before", b"current"]
        stream = asyncio.create_task(slip.video(session, desk, frames))
        try:
            await asyncio.wait_for(frames.sent.wait(), 1)
            await frames.prompt(session, desk, "click the circle")
            parts = session.send_client_content.await_args.kwargs["turns"]["parts"]
            self.assertEqual(parts[0]["inline_data"]["data"], b"current")
            self.assertEqual(parts[1], {"text": "click the circle"})
            self.assertTrue(session.send_client_content.await_args.kwargs["turn_complete"])
            session.send_realtime_input.assert_awaited_once()
        finally:
            stream.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await stream

    def test_retries_reset_on_new_turn(self):
        guard = slip.TurnGuard()
        for _ in range(3):
            guard.record(["click 123 456"], {"error": "focus lost"})
        self.assertTrue(guard.paused)
        guard.clear()
        self.assertFalse(guard.paused)
        guard.record(["open explorer"], {"dispatched": 1})
        self.assertEqual(guard.last_open, "open explorer")
        guard.clear()
        self.assertIsNone(guard.last_open)

    async def test_frame_started_before_focus_is_not_fresh(self):
        frames = slip.Frames()
        waiting = asyncio.create_task(frames.after(10))
        frames.captured = 9
        frames.sent.set()
        await asyncio.sleep(0)
        self.assertFalse(waiting.done())
        frames.captured = 11
        frames.sent.set()
        self.assertTrue(await waiting)

    async def test_focus_failure_blocks_retries_and_typing(self):
        desk = Mock()
        desk.run.return_value = {"focus_failed": True, "error": "denied"}
        async def messages():
            for command in ("open discord", "focus discord", "type hello"):
                call = SimpleNamespace(name="desktop", id=command, args={"actions": [command]})
                yield SimpleNamespace(server_content=None, tool_call=SimpleNamespace(function_calls=[call]))
            raise asyncio.CancelledError
        session = SimpleNamespace(receive=messages, send_tool_response=AsyncMock())
        with self.assertRaises(asyncio.CancelledError):
            await slip.receive(session, desk)
        desk.run.assert_called_once_with(["open discord"])
        self.assertEqual(session.send_tool_response.await_count, 3)

    async def test_sdk_wire_format(self):
        desk = slip.Desktop()
        desk.dispatch = Mock()
        ws = AsyncMock()
        ws.recv.side_effect = [
            b'{"setupComplete":{}}',
            b'{"toolCall":{"functionCalls":[{"name":"desktop","id":"1","args":{"actions":["open calculator"]}}]}}',
            asyncio.CancelledError()]
        with patch("google.genai.live.ws_connect") as connect:
            connect.return_value.__aenter__.return_value = ws
            async with genai.Client(api_key="offline-test").aio as client:
                async with client.live.connect(model="gemini-4-live", config=slip.CONFIG) as session:
                    await session.send_realtime_input(video={"data": b"test", "mime_type": "image/jpeg"})
                    with self.assertRaises(asyncio.CancelledError):
                        await slip.receive(session, desk, slip.Audio())
        self.assertIn(".v1beta.GenerativeService.BidiGenerateContent", connect.call_args.args[0])
        messages = [json.loads(call.args[0]) for call in ws.send.await_args_list]
        self.assertEqual(messages[0]["setup"]["model"], "models/gemini-4-live")
        self.assertIn("video", messages[1]["realtime_input"])
        response = messages[2]["tool_response"]["functionResponses"][0]
        self.assertEqual(response["id"], "1")
        self.assertTrue(response["response"]["preview"])
        self.assertNotIn("error", response["response"])
        desk.dispatch.assert_not_called()


class V2ParserTests(unittest.TestCase):
    def test_v2_is_off_by_default(self):
        args = slip.build_parser().parse_args(["live"])
        self.assertFalse(args.v2)
        self.assertFalse(args.chat)

    def test_v2_requires_chat_live_and_screen(self):
        parser = slip.build_parser()
        valid = parser.parse_args(["live", "--v2", "--chat", "--display", "0,0,800,600"])
        slip.check_args(parser, valid)
        self.assertEqual(valid.display, (0, 0, 800, 600))
        for argv in (["live", "--v2"],
                     ["live", "--v2", "--chat", "--no-screen"],
                     ["bench", "--v2", "--chat"]):
            with self.subTest(argv=argv), patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    slip.check_args(parser, parser.parse_args(argv))
                self.assertEqual(raised.exception.code, 2)


class PointerOverlayTests(unittest.TestCase):
    """How long the black cursor stays on screen (#272)."""

    def test_show_defaults_to_the_existing_hold_and_accepts_a_longer_one(self):
        overlay = pointer.Overlay.__new__(pointer.Overlay)
        overlay.failure = None
        overlay.arrived = threading.Event()
        overlay.wake = threading.Event()
        overlay.show((10, 20), True)
        self.assertEqual(overlay.command[3], pointer.Overlay.HOLD_S)
        self.assertTrue(overlay.wake.is_set())  # show signalled the animation thread
        overlay.show((30, 40), True, linger=8)
        self.assertEqual(overlay.command[:2], ((30, 40), True))
        self.assertEqual(overlay.command[3], 8.0)

    def test_route_passes_the_linger_through_to_the_overlay(self):
        cursor = pointer.Pointer()
        seen = {}

        class FakeOverlay:
            def show(self, point, click, linger=None):
                seen["args"] = (point, click, linger)

        cursor.overlay = FakeOverlay()
        with patch("pointer.gui.WindowFromPoint", return_value=12), \
                patch("pointer.gui.GetAncestor", return_value=5), \
                patch("pointer.gui.GetForegroundWindow", return_value=5), \
                patch("pointer.gui.ScreenToClient", return_value=(1, 2)), \
                patch("pointer.gui.PostMessage"):
            cursor.route("movepx", (300, 400), 12, linger=9)
        self.assertEqual(seen["args"], ((300, 400), False, 9))

    def test_route_without_linger_keeps_the_old_call(self):
        cursor = pointer.Pointer()
        seen = {}

        class FakeOverlay:
            def show(self, point, click, linger=None):
                seen["args"] = (point, click, linger)

        cursor.overlay = FakeOverlay()
        with patch("pointer.gui.WindowFromPoint", return_value=12), \
                patch("pointer.gui.GetAncestor", return_value=5), \
                patch("pointer.gui.GetForegroundWindow", return_value=5), \
                patch("pointer.gui.ScreenToClient", return_value=(1, 2)), \
                patch("pointer.gui.PostMessage"):
            cursor.route("clickpx", (300, 400), 12, native=True)
        self.assertEqual(seen["args"], ((300, 400), True, None))


class V2DisplayTests(unittest.TestCase):
    """The --display lane: one exact display rect, never an index or an order."""

    PORTRAIT = {"left": 3440, "top": -255, "width": 1080, "height": 1920}
    RECT = (3440, -255, 4520, 1665)

    def desk(self):
        return SimpleNamespace(monitor=dict(self.PORTRAIT))

    def test_display_flag_parses_one_exact_rect(self):
        args = slip.build_parser().parse_args(
            ["live", "--v2", "--chat", "--display", "3440,-255,4520,1665"])
        self.assertEqual(args.display, self.RECT)

    def test_display_flag_rejects_anything_that_is_not_a_positive_rect(self):
        parser = slip.build_parser()
        for text in ("3440,-255,4520", "1,2,3,4,5", "4520,1665,3440,-255",
                     "0,0,0,100", "a,b,c,d"):
            with self.subTest(text=text), patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    parser.parse_args(["live", "--v2", "--chat", "--display", text])
                self.assertEqual(raised.exception.code, 2)

    def test_display_without_v2_is_refused(self):
        parser = slip.build_parser()
        with patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                slip.check_args(parser, parser.parse_args(
                    ["live", "--chat", "--display", "0,0,100,100"]))
        self.assertEqual(raised.exception.code, 2)

    def test_display_rect_is_the_captured_monitor(self):
        self.assertEqual(slip.v2_display_rect(self.desk()), self.RECT)

    def test_events_start_on_the_centre_of_the_selected_display(self):
        created = []

        class FakeEvents:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.dirty = SimpleNamespace(origin=(3440, -255), size=(1080, 1920))
                self.stopped = False
                created.append(self)

            def start(self):
                return self

            def stop(self):
                self.stopped = True

        with patch("os_events.OsEvents", FakeEvents):
            events = slip.v2_events(self.desk())
        self.assertEqual(created[0].kwargs, {"monitor": (3980, 705)})  # rect centre, not an index
        self.assertIs(events, created[0])
        self.assertFalse(events.stopped)

    def test_events_refuse_an_output_that_is_not_the_selected_display(self):
        # A rotated or wrongly picked output would stamp events from one
        # display against frames from another: refuse instead of running.
        created = []

        class WrongEvents:
            def __init__(self, **kwargs):
                self.dirty = SimpleNamespace(origin=(0, 0), size=(3440, 1440))
                self.stopped = False
                created.append(self)

            def start(self):
                return self

            def stop(self):
                self.stopped = True

        with patch("os_events.OsEvents", WrongEvents):
            with self.assertRaises(OSError) as raised:
                slip.v2_events(self.desk())
        self.assertIn("expected display", str(raised.exception))
        self.assertTrue(created[0].stopped)  # no capture left running


class V2TerminalTests(unittest.IsolatedAsyncioTestCase):
    async def test_audio_feeds_the_onset_detector_from_mic_and_playback(self):
        class Detector:
            def __init__(self):
                self.mic_calls = []
                self.playback_calls = []

            def mic(self, data):
                self.mic_calls.append(data)

            def playback(self, data):
                self.playback_calls.append(data)

        detector = Detector()
        audio = slip.Audio(detector)
        audio.record(b"\x00\x01", 1, None, None)
        self.assertEqual(detector.mic_calls, [b"\x00\x01"])
        self.assertEqual(await audio.mic.get(), b"\x00\x01")

        audio.play.append(b"\x02\x03")
        buf = bytearray(4)
        audio.output(buf, 2, None, None)
        self.assertEqual(bytes(buf), b"\x02\x03\x00\x00")
        self.assertEqual(detector.playback_calls, [b"\x02\x03"])

    async def test_audio_without_onset_still_streams(self):
        audio = slip.Audio()
        audio.record(b"\x04\x05", 1, None, None)
        self.assertEqual(await audio.mic.get(), b"\x04\x05")
        buf = bytearray(2)
        audio.output(buf, 1, None, None)
        self.assertEqual(bytes(buf), b"\x00\x00")

    def test_focused_rect_is_none_without_a_target(self):
        desk = SimpleNamespace(focused=None)
        self.assertIsNone(slip.focused_rect(desk))
        desk.focused = 42
        with patch("slip.win32gui.GetWindowRect", return_value=(1, 2, 700, 500)):
            self.assertEqual(slip.focused_rect(desk), (1, 2, 700, 500))

    async def test_typed_lines_stops_after_quit(self):
        lines = slip.typed_lines(iter(["click Save\n", "/quit\n", "never\n"]))
        self.assertEqual(await lines.__anext__(), "click Save\n")
        self.assertEqual(await lines.__anext__(), "/quit\n")
        with self.assertRaises(StopAsyncIteration):
            await lines.__anext__()

    async def test_v2_lines_acts_once_and_focuses_the_selected_target(self):
        acted = []

        class Runtime:
            async def act_once(self, line):
                acted.append(line)
                return SimpleNamespace(status="preview", reason="preview")

        desk = Mock()
        desk.run.return_value = {"focused": True}

        async def lines():
            for line in ("", "/focus notepad", "click Save", "/quit", "never"):
                yield line

        with patch("slip.log") as logged:
            await slip.v2_lines(Runtime(), lines(), desk)
        self.assertEqual(acted, ["click Save"])
        desk.run.assert_called_once_with(["focus notepad"])
        desk.resume_target.assert_called_once()
        logged.assert_any_call("v2 preview: preview")
