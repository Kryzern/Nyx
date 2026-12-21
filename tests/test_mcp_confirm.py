"""Offline MCP approval tests. Never open a real dialog or dispatch input."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("nyx", "bench", "tests")]

import mcp_confirm
from test_v2_stream import EIGHT, FakeSession, _agent, _call


class DirectApprovalTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.agent = _agent(FakeSession([]))
        self.agent._direct = True
        await self.agent.run("test", max_calls=4, timeout_s=2)
        self.agent.confirm = "ask"
        self.agent.ask_once = AsyncMock(return_value=True)
        self.step = dict(EIGHT, commit_barrier=True)

    async def act(self, *steps):
        result, _ = await self.agent.handle_act(_call("m1", "act", {"steps": list(steps)}))
        return result

    async def test_block_reports_operator_policy_even_with_live_bypass(self):
        self.agent.confirm = "block"
        with patch("perms.bypass", return_value=True):
            result = await self.act(self.step)
        self.assertEqual(result["policy"], "block")
        self.assertIn("no pending approval", result["message"])
        self.assertEqual(self.agent.agent.executed, [])
        self.agent.ask_once.assert_not_awaited()

    async def test_batch_refused_before_typing(self):
        result = await self.act({"op": "type", "text": "hello"}, self.step)
        self.assertEqual(result["status"], "commit_barrier")
        self.agent.ask_once.assert_not_awaited()
        self.assertEqual(self.agent.agent.executed, [])

    async def test_read_only_run_is_not_treated_as_submit(self):
        self.agent.confirm = "block"
        result = await self.act(dict(EIGHT, target_label="Btn:Run cell"))
        self.assertTrue(result["ok"])
        self.assertEqual(self.agent.agent.executed, [1])
        self.agent.ask_once.assert_not_awaited()

    async def test_yes_does_not_grant_a_second_action(self):
        self.agent.ask_once.side_effect = [True, False]
        self.assertTrue((await self.act(self.step))["ok"])
        result = await self.act(dict(self.step, target_label="Nine"))
        self.assertEqual(result["status"], "commit_barrier")
        self.assertEqual(self.agent.agent.executed, [1])
        self.assertEqual(self.agent.ask_once.await_count, 2)

    async def test_user_prohibition_precedes_prompt(self):
        self.agent.goal = "Do not submit"
        result = await self.act(dict(self.step, target_label="Btn:Submit"))
        self.assertEqual(result["status"], "refused_before_input")
        self.agent.ask_once.assert_not_awaited()
        self.assertEqual(self.agent.agent.executed, [])

    async def test_dialog_requires_stable_target_and_intent(self):
        agent = self.agent
        hooks = SimpleNamespace(only_while=None)
        active = Mock(return_value=True)
        with (patch.object(mcp_confirm.win32gui, "GetForegroundWindow", return_value=agent.root),
              patch.object(mcp_confirm.win32gui, "GetWindowText", return_value="Fixture"),
              patch.object(mcp_confirm, "_prompt", return_value=True) as prompt):
            async def ask():
                return await mcp_confirm.ask_once(agent, hooks, active, "click[Eight]")

            self.assertTrue(await ask())
            with patch.object(agent.desk, "frame", side_effect=[agent.desk.frame(), b"changed"]):
                self.assertFalse(await ask())
            await agent.send_frame()
            prompt.side_effect = lambda *_: agent.bus.feed_override("stop") or True
            self.assertFalse(await ask())

    async def test_timeout_and_error_restore_takeover_hook(self):
        previous = Mock(return_value=True)
        hooks = SimpleNamespace(only_while=previous)
        with patch.object(mcp_confirm.ctypes.windll.user32, "MessageBoxTimeoutW",
                          side_effect=[32000, OSError("no dialog")]):
            self.assertFalse(mcp_confirm._prompt(hooks, "test"))
            self.assertIs(hooks.only_while, previous)
            with self.assertRaises(OSError):
                mcp_confirm._prompt(hooks, "test")
            self.assertIs(hooks.only_while, previous)
