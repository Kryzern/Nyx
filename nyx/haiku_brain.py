"""Haiku as a Slipstream brain: Claude Code (Haiku, effort medium) drives the target window
through Slipstream's own MCP tools (slip_mcp.py). No Gemini Live in the loop.

Picked per request with a prefix ("haiku: fill in this form") or as the default in the bar's
/settings (Brain: Haiku). "live: ..." or "gemini: ..." forces Gemini Live for one request.

Haiku only gets the attach/act/observe/done/instant tools: no shell, no files, no other
window (slip_attach fences input to the bar's target), and no slip_run_task (no hand-off
back to Live). Risky steps follow the bar's own confirm setting.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]   # the repo (code in nyx/)
SETTINGS = ROOT / "results" / "settings.json"
WORK = ROOT / "results" / "haiku_brain"
TOOLS = ["slip_attach", "slip_act", "slip_observe", "slip_done", "slip_instant", "slip_open", "slip_windows",
         "slip_find", "slip_wait", "slip_paste_diagram"]

PROMPT = """You control one Windows app window through the slipstream tools. The user typed this request
into Slipstream's bar:

  {goal}

1. Call slip_attach with window="{window}" and the request as goal. Read the controls and the frame.
   That is the window the user was in. If the request is for a different app (a website when
   this window is not a browser, a file task when it is not File Explorer, ...), call slip_open
   with that app's name (e.g. "Chrome"); it switches to an open window or starts the app.
2. Call slip_act with the steps. Put the whole known sequence in one act (click a field, type,
   click the next field, type ...). Read each result; a refusal says why and nothing ran.
3. When the screen shows the request is done, call slip_done. If the user asked a question,
   put the answer in slip_done's answer, short and plain.
Only work in the attached window (or the one slip_open gave you). Do not ask the user anything;
do your best and finish."""


def pick(goal: str, use_settings: bool = True) -> tuple[str, str]:
    """(brain, goal without its prefix). brain is 'haiku' or 'live'. The saved setting counts only
    for requests from the bar (use_settings), never for benchmark runs."""
    m = re.match(r"^\s*/?(haiku|live|gemini)\s*[:,]\s*(.+)$", goal or "", re.I | re.S)
    if m:
        return ("haiku" if m.group(1).lower() == "haiku" else "live"), m.group(2).strip()
    if not use_settings:
        return "live", goal
    try:
        brain = json.loads(SETTINGS.read_text(encoding="utf-8")).get("brain", "")
    except (OSError, ValueError):
        brain = ""
    return ("haiku" if str(brain).lower() == "haiku" else "live"), goal


def _caption(steps: list[dict[str, Any]]) -> str:
    parts = []
    for s in steps or []:
        op = s.get("op", "")
        label = str(s.get("target_label") or "").split(":", 1)[-1]
        if op == "type":
            parts.append(f"Typing {str(s.get('text', ''))[:30]}")
        elif op == "key":
            parts.append(f"Pressing {s.get('keys', '')}")
        elif op in ("click", "double", "right"):
            parts.append(f"Clicking {label}" if label else "Clicking")
        elif op == "scroll":
            parts.append("Scrolling")
        elif op == "drag":
            parts.append("Dragging")
    return " · ".join(dict.fromkeys(parts))[:120] or "Working"


def run(goal: str, window: int, *, confirm: str = "block",
        status: Callable[[str, str], None] | None = None, timeout_s: float = 300,
        context: str = "", sandbox: str = "") -> dict[str, Any]:
    WORK.mkdir(parents=True, exist_ok=True)
    cfg = WORK / "mcp.json"
    cfg.write_text(json.dumps({"mcpServers": {"slipstream": {
        "command": sys.executable, "args": [str(ROOT / "nyx" / "slip_mcp.py")],
        "env": {"SLIP_MCP_CONFIRM": "auto" if confirm == "auto" else "block"}}}}), encoding="utf-8")
    prompt = PROMPT.format(goal=goal, window=window) + (("\n" + context.strip()) if context else "")
    if sandbox:
        prompt += (f'\nThis is a File Explorer task: pass sandbox="{sandbox}" to slip_attach. Every file and '
                   "folder you touch must stay inside that folder.")
    cmd = ["claude", "-p", prompt, "--model", "haiku", "--effort", "medium",
           "--mcp-config", str(cfg), "--strict-mcp-config", "--tools", "",
           "--allowedTools", ",".join(f"mcp__slipstream__{t}" for t in TOOLS),
           "--output-format", "stream-json", "--verbose"]
    say = status or (lambda state, caption: None)
    say("working", "Haiku is looking")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=WORK, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            text=True, encoding="utf-8", errors="replace",
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    stopped = threading.Event()

    def kill() -> None:
        stopped.set()
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)

    def watch_stop() -> None:                     # the bar sends "stop" on stdin
        for line in sys.stdin:
            if line.strip() == "stop":
                kill()
                return
    threading.Thread(target=watch_stop, daemon=True).start()
    timer = threading.Timer(timeout_s, kill)
    timer.start()
    final: dict[str, Any] = {}
    done_answer, acts, steps = None, 0, []
    try:
        for line in proc.stdout:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("type") == "assistant":
                for part in (ev.get("message") or {}).get("content") or []:
                    if part.get("type") != "tool_use":
                        continue
                    name = str(part.get("name", "")).rsplit("__", 1)[-1]
                    args = part.get("input") or {}
                    if name == "slip_act":
                        acts += 1
                        cap = _caption(args.get("steps") or [])
                        steps.append(cap)
                        say("working", cap)
                    elif name == "slip_done":
                        done_answer = str(args.get("answer") or "")
                    elif name == "slip_open":
                        say("working", f"Opening {args.get('app', '')}")
                    elif name == "slip_observe":
                        say("working", "Looking again")
            elif ev.get("type") == "result":
                final = ev
        proc.wait(timeout=10)
    finally:
        timer.cancel()
    wall = round(time.perf_counter() - t0, 1)
    if stopped.is_set() and not final:
        return {"status": "halted" if wall < timeout_s else "timeout", "answer": "", "brain": "haiku",
                "calls": acts, "total_tokens": 0, "seconds": wall, "steps": steps}
    usage = final.get("usage") or {}
    tokens = sum(int(usage.get(k) or 0) for k in ("input_tokens", "output_tokens",
                                                  "cache_read_input_tokens", "cache_creation_input_tokens"))
    ok = done_answer is not None and not final.get("is_error")
    answer = done_answer or str(final.get("result") or "")
    return {"status": "done" if ok else "unverified" if final else "error", "answer": answer[:800],
            "brain": "haiku", "calls": acts, "turns": final.get("num_turns"), "total_tokens": tokens,
            "cost_usd": final.get("total_cost_usd"), "seconds": wall, "steps": steps}
