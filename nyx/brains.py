"""Which model(s) do a Slipstream request. Gemini Live is the default and always works alone.

brains.json (next to this file) lists what else can be picked in the bar's /settings (Brain row)
or with a prefix ("haiku: ..."). Anyone can add their own:

  drivers   a coding-agent CLI that drives the window itself through Slipstream's MCP tools
            (slip_attach / slip_act / slip_done ...). cmd is the argument list; placeholders:
              {prompt}        the task prompt
              {mcp_config}    path of an MCP config JSON for this run (clients that take one)
              {claude_tools}  comma list of mcp__slipstream__* tool names (Claude Code)
              {agy_settings}  JSON that pre-approves only the Slipstream tools (agy)
              {python} {root} this Python and Slipstream's folder (api_brain.py: any
                              OpenAI-compatible API, e.g. DeepSeek on Fireworks)
              {goal} {window} {sandbox} {context} {confirm}   the request's own fields
            Clients without a per-run MCP config need Slipstream registered once:
              python slip_connect.py <client>
  planners  a model that plans for Live and checks its "done" (Live still acts and talks).
            {"claude_model": "haiku"}, or {"cmd": [..., "{prompt}"]} for any CLI that prints
            the reply (plain text or a JSON envelope with response/result/text).

Status in the bar comes from Slipstream's own MCP event log (results/mcp_events.jsonl), so it
works the same whichever client drives.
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
CONFIG = Path(__file__).resolve().parent / "brains.json"
SETTINGS = ROOT / "results" / "settings.json"
EVENTS = ROOT / "results" / "mcp_events.jsonl"
WORK = ROOT / "results" / "brain_runs"
TOOLS = ["slip_windows", "slip_attach", "slip_act", "slip_observe", "slip_open", "slip_done", "slip_instant"]
LIVE, LIVE1 = "Gemini Live", "Gemini Live 1 (preview)"

DEFAULT = {
    "drivers": {
        "Haiku": {"prefix": "haiku", "cmd": [
            "claude", "-p", "{prompt}", "--model", "haiku", "--effort", "medium", "--mcp-config", "{mcp_config}",
            "--strict-mcp-config", "--tools", "", "--allowedTools", "{claude_tools}",
            "--output-format", "stream-json", "--verbose"]},
        "Hydrogen": {"prefix": "hydrogen", "cmd": [
            "agy", "-p", "{prompt}", "--model", "gemini-4-hydrogen-medium", "--output-format", "json",
            "--settings", "{agy_settings}", "--print-timeout", "600s"]},
    },
    "planners": {
        "Haiku": {"claude_model": "haiku"},
        "Hydrogen": {"cmd": ["agy", "-p", "{prompt}", "--model", "gemini-4-hydrogen-medium", "--output-format", "json"]},
    },
}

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
Only work in the attached window (or the one slip_open gave you). Use only the slipstream tools.
Do not ask the user anything; do your best and finish."""


def config() -> dict[str, Any]:
    if not CONFIG.exists():
        try:
            CONFIG.write_text(json.dumps(DEFAULT, indent=2), encoding="utf-8")
        except OSError:
            pass
        return DEFAULT
    try:
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        return {"drivers": cfg.get("drivers") or {}, "planners": cfg.get("planners") or {}}
    except (OSError, ValueError):
        return DEFAULT


def options() -> list[str]:
    """Every choice for the Brain setting, in order. The first is the default."""
    cfg = config()
    return ([LIVE, LIVE1] + list(cfg["drivers"])
            + [f"Live + {p} planner" for p in cfg["planners"]])


def saved_choice() -> str:
    try:
        return str(json.loads(SETTINGS.read_text(encoding="utf-8")).get("brain") or "")
    except (OSError, ValueError):
        return ""


def pick(goal: str, use_settings: bool = True) -> tuple[str, str]:
    """(choice, goal without its prefix). choice is LIVE, LIVE1, a driver name or
    'Live + X planner'. A prefix ('haiku: ...', 'live: ...') wins; the saved setting counts only
    for requests from the bar (use_settings), never for benchmark runs."""
    drivers = config()["drivers"]
    prefixes = {str(d.get("prefix") or n).lower(): n for n, d in drivers.items()}
    m = re.match(r"^\s*/?([a-z0-9][\w-]*)\s*[:,]\s*(.+)$", goal or "", re.I | re.S)
    if m:
        word = m.group(1).lower()
        if word in ("live", "gemini"):
            return LIVE, m.group(2).strip()
        if word in prefixes:
            return prefixes[word], m.group(2).strip()
    if not use_settings:
        return LIVE, goal
    choice = saved_choice()
    if choice.lower() == "haiku" and "Haiku" in drivers:        # older settings files
        choice = "Haiku"
    return (choice if choice in options() else LIVE), goal


def planner_cfg(choice: str) -> dict[str, Any] | None:
    m = re.fullmatch(r"Live \+ (.+) planner", choice or "")
    return config()["planners"].get(m.group(1)) if m else None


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


def _cmd(spec: list[str], prompt: str, confirm: str, extra: dict[str, str] | None = None) -> list[str]:
    WORK.mkdir(parents=True, exist_ok=True)
    cfg = WORK / "mcp.json"
    cfg.write_text(json.dumps({"mcpServers": {"slipstream": {
        "command": sys.executable, "args": [str(ROOT / "nyx" / "slip_mcp.py")],
        "env": {"SLIP_MCP_CONFIRM": "auto" if confirm == "auto" else "block"}}}}), encoding="utf-8")
    subs = {"{prompt}": prompt, "{mcp_config}": str(cfg), "{python}": sys.executable, "{root}": str(ROOT),
            "{claude_tools}": ",".join(f"mcp__slipstream__{t}" for t in TOOLS),
            "{agy_settings}": json.dumps({"permissions": {"allow": [f"mcp(slipstream/{t})" for t in TOOLS]}})}
    subs.update(extra or {})
    out = []
    for a in spec:
        for k, v in subs.items():
            a = a.replace(k, v)
        out.append(a)
    return out


def run_driver(name: str, goal: str, window: int, *, confirm: str = "block",
               status: Callable[[str, str], None] | None = None, timeout_s: float = 300,
               context: str = "", sandbox: str = "") -> dict[str, Any]:
    """A coding-agent CLI drives the window through Slipstream's MCP tools; no Gemini Live."""
    spec = config()["drivers"][name]
    prompt = PROMPT.format(goal=goal, window=window) + (("\n" + context.strip()) if context else "")
    if sandbox:
        prompt += (f'\nThis is a File Explorer task: pass sandbox="{sandbox}" to slip_attach. Every file and '
                   "folder you touch must stay inside that folder.")
    cmd = _cmd(list(spec["cmd"]), prompt, confirm, {
        "{goal}": goal, "{window}": str(window), "{sandbox}": sandbox, "{context}": context.strip(),
        "{confirm}": "auto" if confirm == "auto" else "block"})
    say = status or (lambda state, caption: None)
    say("working", f"{name} is looking")
    EVENTS.parent.mkdir(parents=True, exist_ok=True)
    start = EVENTS.stat().st_size if EVENTS.exists() else 0
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=WORK, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    stopped = threading.Event()

    def kill() -> None:
        stopped.set()
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)

    def watch_stop() -> None:                      # the bar sends "stop" on stdin
        for line in sys.stdin:
            if line.strip() == "stop":
                kill()
                return
    threading.Thread(target=watch_stop, daemon=True).start()
    timer = threading.Timer(timeout_s, kill)
    timer.start()
    out_chunks: list[str] = []
    reader = threading.Thread(target=lambda: out_chunks.append(proc.stdout.read()), daemon=True)
    reader.start()
    done: dict[str, Any] | None = None
    acts, steps, pos = 0, [], start
    while True:                                    # follow Slipstream's own MCP event log
        finished = proc.poll() is not None
        try:
            with open(EVENTS, "r", encoding="utf-8") as f:
                f.seek(pos)
                new = f.read()
                pos = f.tell()
        except OSError:
            new = ""
        for line in new.splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            kind = ev.get("kind")
            if kind == "act":
                acts += 1
                cap = _caption(ev.get("steps") or [])
                steps.append(cap)
                say("working", cap)
            elif kind == "open":
                say("working", f"Opening {ev.get('app', '')}")
            elif kind == "observe":
                say("working", "Looking again")
            elif kind == "done":
                done = ev
        if finished:
            break
        time.sleep(0.15)
    timer.cancel()
    reader.join(timeout=5)
    wall = round(time.perf_counter() - t0, 1)
    if stopped.is_set() and done is None:
        return {"status": "halted" if wall < timeout_s else "timeout", "answer": "", "brain": name,
                "calls": acts, "total_tokens": 0, "seconds": wall, "steps": steps}
    raw = "".join(out_chunks)
    tokens, cost, client_error = 0, None, ""
    for line in raw.splitlines():                  # usage, when the client prints it
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        if ev.get("error") or ev.get("is_error") or str(ev.get("status", "")).upper() == "ERROR":
            client_error = str(ev.get("error") or ev.get("result") or "the client reported an error")[:200]
        u = ev.get("usage") or {}
        if ev.get("type") == "result" or "conversation_id" in ev:
            tokens = sum(int(u.get(k) or 0) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                                       "cache_creation_input_tokens", "cache_read_tokens"))
            cost = ev.get("total_cost_usd", cost)
    answer = str((done or {}).get("answer") or "")
    if done is None and client_error:
        return {"status": "error", "answer": f"{name} could not run: {client_error}", "brain": name,
                "calls": acts, "total_tokens": tokens, "cost_usd": cost, "seconds": wall, "steps": steps}
    return {"status": "done" if done else "unverified", "answer": answer[:800], "brain": name,
            "calls": acts, "total_tokens": tokens, "cost_usd": cost, "seconds": wall, "steps": steps}
