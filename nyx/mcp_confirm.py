"""One local, operator-only confirmation for a direct MCP action."""
from __future__ import annotations

import asyncio
import ctypes
import threading
from typing import Any, Callable

import win32con
import win32gui
import win32process

from v2_stream import _near_same


def _prompt(hooks: Any, message: str) -> bool:
    # Input answering our own dialog isn't a takeover. The stop keys are always
    # checked by HookThread, independently of only_while.
    thread = threading.get_native_id()
    previous = hooks.only_while

    def watching() -> bool:
        hwnd = win32gui.GetForegroundWindow()
        if hwnd and win32process.GetWindowThreadProcessId(hwnd)[0] == thread:
            return False
        return previous is None or previous()

    hooks.only_while = watching
    try:
        flags = (win32con.MB_YESNO | win32con.MB_DEFBUTTON2 | win32con.MB_ICONWARNING
                 | win32con.MB_SETFOREGROUND | win32con.MB_TOPMOST)
        result = ctypes.windll.user32.MessageBoxTimeoutW(
            None, message, "Nyx - approve one action?", flags, 0, 30_000)
        return result == win32con.IDYES
    finally:
        hooks.only_while = previous


async def ask_once(agent: Any, hooks: Any, attached: Callable[[], bool], what: str) -> bool:
    """Fail closed if the user switched windows, the screen changed or the prompt failed."""
    if not hooks or hooks.only_while is not None or not what or len(what) > 512 or not attached():
        return False

    def current() -> bool:
        return (attached() and agent.bus.stamp().intent_id == agent._intent
                and win32gui.GetForegroundWindow() == agent.root)

    try:
        if not current():
            return False
        title = win32gui.GetWindowText(agent.root)
        before = agent.payload
        if (not title or before.intent_id != agent._intent or not before.images[0]
                or not _near_same(before.images[0], await asyncio.to_thread(agent.desk.frame))):
            return False
        message = (f"Window: {title!r}\nAction: {what!r}\n\n"
                   "Check the target and its contents. Allow this action once?")
        if (not current() or win32gui.GetWindowText(agent.root) != title
                or not await asyncio.to_thread(_prompt, hooks, message)):
            return False
        # Let Windows restore focus and repaint after closing the dialog.
        await asyncio.sleep(0.15)
        if not current() or agent.payload is not before:
            return False
        # The dialog itself invalidated the old scene stamp. Keep strict dispatch
        # checks anchored to a new observation, not a relabelled old frame.
        await agent.send_frame()
        after = agent.payload
        return (current() and win32gui.GetWindowText(agent.root) == title
                and after.bounds == before.bounds and _near_same(before.images[0], after.images[0]))
    except Exception as exc:
        agent.log(f"[mcp] confirmation unavailable: {type(exc).__name__}")
        return False
