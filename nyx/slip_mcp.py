"""Nyx as an MCP server for coding agents (Claude Code, Antigravity CLI / agy, ...).

Two ways to use it:

  Delegate  slip_run_task(goal, window): Nyx's own Gemini Live agent does the whole
            task and returns the result. One tool call.
  Drive     slip_attach(window, goal) -> slip_act(steps) ... -> slip_done(answer): the coding
            agent's own model decides every step. No Gemini Live in the loop. Each act runs
            through exactly the same pipeline as a Live run: the window fence (input only ever
            reaches the attached window), name resolution, field and clipboard checks, the
            Explorer sandbox and drop guard, the repeat/loop guards, settle waits. Every act
            returns what changed and a fresh frame.

  Also      slip_instant(text): millisecond shortcuts ("scroll down", "new tab"), no model.
            slip_windows(): what can be attached. slip_observe(): a fresh look.

Confirmation of risky steps (send, delete, pay, submit) is the operator's setting,
SLIP_MCP_CONFIRM (block | ask | auto), never the calling model's: block (default) refuses
them; ask prompts locally for a single direct action; auto is for test pages only.

Run:  .venv\\Scripts\\python.exe nyx\\slip_mcp.py   (stdio)
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]   # the repo (code in nyx/)
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

# stdout carries the MCP protocol: keep the real one for it, send every other print to stderr.
_PROTO_OUT = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", newline="\n", write_through=True)
sys.stdout = sys.stderr

import anyio  # noqa: E402
from mcp.server.mcpserver import Image, MCPServer  # noqa: E402
from mcp.server.stdio import stdio_server  # noqa: E402

CONFIRM = os.environ.get("SLIP_MCP_CONFIRM", "block")
if CONFIRM not in ("block", "ask", "auto"):
    CONFIRM = "block"

GUIDE = """You are driving a Windows app through Nyx. Each slip_act runs 1-8 steps in order and
returns what happened plus a fresh frame. Steps:
  {"op":"click","target_label":"Btn:Submit"}         click a control by its exact name from visible_controls
  {"op":"click","x":512,"y":300}                      only when it has no name: x,y in 0..1000 of the frame
  {"op":"type","text":"hello"}                         types into the focused field (click the field first)
  {"op":"key","keys":"ctrl+shift+n"}                  key combo; enter, tab, esc, arrows, f2 ...
  {"op":"scroll","scroll_delta":-5}                    negative = down
  {"op":"right","target_label":"<the item>"}          right-click: opens its menu (save image as, copy link,
                                                       set as background ...); entries come first under OPEN ON TOP
  {"op":"double", ...}  {"op":"drag","target_label":"Item:a.txt","end_label":"Item:Folder"}
  {"op":"click","cell":[3,5]}                          only when the result has grid_on_screen
Put the whole known sequence in one act (e.g. click field, type, click next field, type ...).
Use one step only when the next screen is unknown. Mark consequential steps (send, submit,
publish, delete, pay) with "commit_barrier": true and send them alone. Judge a Run button or
shortcut by its effect: a verified read-only diagnostic is not a submission. If unsure, ask.
Never retry a blocked action without its flag. Read each result to see what ran.
When the goal is met, call slip_done with the answer or a one-line summary."""


class CaptureSession:
    """Stands in for the Gemini Live session: keeps what would have been sent to the model."""

    def __init__(self) -> None:
        self.frame: bytes | None = None
        self.texts: list[str] = []
        self.response: dict[str, Any] | None = None

    async def send_client_content(self, turns: Any = None, turn_complete: bool = False, **_: Any) -> None:
        for turn in turns if isinstance(turns, list) else [turns]:
            for part in (turn or {}).get("parts", []):
                if part.get("inline_data"):
                    self.frame = part["inline_data"]["data"]
                elif part.get("text") and part["text"] != "[screen now]":
                    self.texts.append(part["text"])

    async def send_realtime_input(self, text: str | None = None, video: Any = None, **_: Any) -> None:
        if video:
            self.frame = video["data"]
        if text:
            self.texts.append(text)

    async def send_tool_response(self, function_responses: Any = None, **_: Any) -> None:
        for r in function_responses or []:
            self.response = r.get("response")


class Attached:
    def __init__(self) -> None:
        self.agent: Any = None
        self.cap: CaptureSession | None = None
        self.desk: Any = None
        self.root = 0
        self.rect: tuple = ()
        self.events: Any = None
        self.calls = 0
        self.t0 = 0.0
        self.goal = ""
        self.dead: tuple = (None, 0)
        self.checks = 0


A = Attached()
EVENTS = Path(__file__).resolve().parents[1] / "results" / "mcp_events.jsonl"


def _event(kind: str, **kw: Any) -> None:
    """One line per tool call (no frames, no screen text): lets the bar show what any client is
    doing, whichever coding agent drives."""
    try:
        EVENTS.parent.mkdir(parents=True, exist_ok=True)
        if EVENTS.exists() and EVENTS.stat().st_size > 5_000_000:
            EVENTS.write_text("", encoding="utf-8")
        with open(EVENTS, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "pid": os.getpid(), "kind": kind, **kw}, ensure_ascii=False) + "\n")
    except Exception:
        pass
mcp = MCPServer("nyx", instructions=GUIDE)


def _windows() -> list[dict[str, Any]]:
    import win32gui
    import win32process
    out: list[dict[str, Any]] = []

    def cb(h: int, _: Any) -> None:
        if not win32gui.IsWindowVisible(h) or win32gui.GetParent(h):
            return
        title = win32gui.GetWindowText(h)
        l, t, r, b = win32gui.GetWindowRect(h)
        if not title or r - l < 200 or b - t < 150 or l <= -30000:
            return
        cls = win32gui.GetClassName(h)
        if cls in ("Progman", "WorkerW", "Shell_TrayWnd", "NyxRustHud", "Windows.UI.Core.CoreWindow"):
            return
        out.append({"window": h, "title": title[:90], "class": cls})
    win32gui.EnumWindows(cb, None)
    return out


def _find(window: str) -> int:
    w = (window or "").strip()
    if w.isdigit():
        return int(w)
    hits = [x for x in _windows() if w.casefold() in x["title"].casefold()]
    if not hits:
        raise ValueError(f"no open window matches {window!r}; call slip_windows")
    return hits[0]["window"]


def _rect_for(hwnd: int) -> tuple[int, int, int, int]:
    import win32gui
    from os_events import list_monitors
    l, t, r, b = win32gui.GetWindowRect(hwnd)
    cx, cy = (l + r) // 2, (t + b) // 2
    for m in list_monitors():
        x0, y0, x1, y1 = m["rect"]
        if x0 <= cx < x1 and y0 <= cy < y1:
            return tuple(m["rect"])
    return tuple(next(m for m in list_monitors() if m["primary"])["rect"])


def _detach() -> None:
    if A.events is not None:
        try:
            A.events.__exit__(None, None, None)
        except Exception:
            pass
    A.__init__()


def _compact(result: dict[str, Any]) -> str:
    keep = {k: v for k, v in result.items() if k not in ("frame", "image")}
    return json.dumps(keep, ensure_ascii=False)[:6000]


@mcp.tool()
def slip_windows() -> list[dict[str, Any]]:
    """Open app windows Nyx can work in: window id, title, class."""
    return _windows()


@mcp.tool(structured_output=False)
async def slip_attach(window: str, goal: str = "", sandbox: str = "") -> list[Any]:
    """Start driving one window yourself. window: a title fragment or a window id from slip_windows.
    goal: what you are trying to do (Nyx keeps it for its checks and memory). sandbox:
    for File Explorer, a folder it must never leave. Returns the controls, the text cursor and a
    frame. Input only ever reaches this window until slip_done or the next attach."""
    from os_events import OsEvents
    from v2_stream import STREAM_INSTRUCTION, DisplayDesk, StreamAgent, sandbox_guard
    _detach()
    root = _find(window)
    rect = _rect_for(root)
    desk = DisplayDesk(rect, execute=True, virtual_pointer=True)
    desk.fence_root = root
    if sandbox:
        guard = sandbox_guard(root, sandbox)
        if guard():
            raise ValueError(guard())
        send = desk.run
        desk.run = lambda actions: ({"error": p} if (p := guard()) else send(actions))  # type: ignore[method-assign]
    cx, cy = (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
    events = OsEvents(monitor=(cx, cy), scope_overrides=True)
    ev = events.__enter__()
    cap = CaptureSession()
    agent = StreamAgent(cap, desk, bus=ev.bus, root=root, log=lambda s: print(s, file=sys.stderr, flush=True))
    agent.allow_launch = False
    agent.sandbox_root = sandbox or None
    agent.agent.sandbox_root = sandbox or None
    agent.confirm = CONFIRM
    if CONFIRM == "ask":
        from mcp_confirm import ask_once
        agent.ask_once = partial(ask_once, agent, ev.hooks, lambda: A.agent is agent)
    agent.verify_done = False
    agent._direct = True
    A.agent, A.cap, A.desk, A.root, A.rect, A.events = agent, cap, desk, root, rect, events
    A.calls, A.t0, A.goal = 0, time.perf_counter(), goal
    try:
        import end_check
        end_check.prewarm(goal or "")
    except Exception:
        pass
    _event("attach", window=root, goal=goal[:200])
    res = await agent.run(goal or "(the calling agent drives; no goal given)", max_calls=10_000, timeout_s=3600)
    intro = (str(res.get("intro", "")).replace(STREAM_INSTRUCTION, "")
             .replace("Visible controls: Visible controls:", "Visible controls:").strip())
    out: list[Any] = [f"attached to window {root}.\n{intro}"]
    if cap.frame:
        out.append(Image(data=cap.frame, format="jpeg"))
    return out


@mcp.tool(structured_output=False)
async def slip_act(steps: list[dict[str, Any]]) -> list[Any]:
    """Run 1-8 steps in the attached window, in order (see the server instructions for the step
    format). Returns the result (what ran, what changed, refusals and why, visible_controls,
    screen text, text cursor) and a fresh frame."""
    if A.agent is None:
        raise ValueError("call slip_attach first")
    A.calls += 1
    _event("act", steps=[{k: s.get(k) for k in ("op", "target_label", "text", "keys") if s.get(k)} for s in steps][:8])
    call = {"id": f"mcp{A.calls}", "name": "act", "args": {"steps": steps}}
    A.cap.response = None
    t0 = time.perf_counter()
    finds = [s for s in steps if isinstance(s, dict) and str(s.get("op", "")).lower() == "find"]
    if finds:
        # Same as Live: a find written as a step is the find tool.
        return await slip_find(str(finds[0].get("text") or finds[0].get("target_label") or ""))
    sig = None
    if (os.environ.get("SLIP_DEAD_CLICK", "1") != "0" and len(steps) == 1 and isinstance(steps[0], dict)
            and steps[0].get("op") in ("click", "double")):
        sig = (steps[0].get("op"), str(steps[0].get("target_label") or ""), steps[0].get("x"), steps[0].get("y"))
        if A.dead[0] == sig and A.dead[1] >= 2:
            # Same as Live (12-18: 'Download Original' clicked 8 times, nothing changed).
            return [_compact({"ok": False, "status": "refused_before_input",
                              "reason": f"nothing ran: you clicked {sig[1] or 'that spot'} {A.dead[1]} times and "
                                        "nothing visible changed. Clicking it again will not help. It may already "
                                        "be working out of sight (a download, a slow page: slip_wait), or it does "
                                        "not respond to a click: use another way (its right-click menu, a "
                                        "different button, the keyboard)."})]
    agent = A.agent
    result, desc = await agent.handle_act(call)
    if agent is not A.agent:
        return [_compact({"ok": False, "status": "halted", "message": "The attached window changed."})]
    if sig is not None and result.get("ok") and result.get("text_changed") == "no visible text changed":
        A.dead = (sig, A.dead[1] + 1 if A.dead[0] == sig else 1)
    else:
        A.dead = (None, 0)
    await A.agent._respond(call, result)
    sent = A.cap.response or result
    sent = {**sent, "act_ms": round((time.perf_counter() - t0) * 1000)}
    print(f"[mcp act {A.calls}] {desc} | {sent.get('status') or sent.get('steps')}", file=sys.stderr, flush=True)
    out: list[Any] = [_compact(sent)]
    if A.cap.frame:
        out.append(Image(data=A.cap.frame, format="jpeg"))
    return out


@mcp.tool(structured_output=False)
async def slip_observe() -> list[Any]:
    """A fresh look at the attached window: controls, screen text, text cursor and a frame."""
    if A.agent is None:
        raise ValueError("call slip_attach first")
    _event("observe")
    from v2_stream import caret_note
    await A.agent.send_frame()
    obs, _ = A.agent._observation()
    _, listing = A.agent._controls(obs)
    info = {"visible_controls": listing, "screen_text_now": A.agent._viewport_text(),
            "text_cursor": caret_note(A.agent._caret_field())}
    gn = A.agent.grid_note()
    if gn:
        info["grid_on_screen"] = gn
    out: list[Any] = [json.dumps(info, ensure_ascii=False)[:6000]]
    if A.cap.frame:
        out.append(Image(data=A.cap.frame, format="jpeg"))
    return out


@mcp.tool(structured_output=False)
async def slip_open(app: str) -> list[Any]:
    """Switch to another app, or start it if it is not open, and drive that window from now on.
    app: the app's name as in the Start menu ("Chrome", "File Explorer", "Calculator").
    Use it when the request is for a different app than the attached window. An already-open
    window of that app is reused; nothing is relaunched. Not available in sandbox mode."""
    if A.agent is None:
        raise ValueError("call slip_attach first")
    agent = A.agent
    _event("open", app=app[:60])
    agent.allow_launch = not agent.sandbox_root
    try:
        res = await agent.open_app(app)
    finally:
        agent.allow_launch = False
    if getattr(agent, "root", None) and agent.root != A.root:
        A.root = agent.root
        A.desk.fence_root = agent.root
    out: list[Any] = [_compact({**(res or {}), "window": A.root})]
    if A.cap.frame:
        out.append(Image(data=A.cap.frame, format="jpeg"))
    return out


@mcp.tool(structured_output=False)
async def slip_find(text: str) -> list[Any]:
    """Search the whole window, including parts scrolled out of view, like Ctrl+F but returning
    clickable control names. Use it instead of scrolling to look for a link, button, file or text;
    then click a result by its exact name (it is scrolled into view for you)."""
    if A.agent is None:
        raise ValueError("call slip_attach first")
    import find_tool
    _event("find", text=text[:80])
    try:
        res = await asyncio.to_thread(find_tool.search, A.agent.root, text)
    except Exception as e:
        res = {"ok": False, "status": "error", "reason": repr(e)[:200]}
    if res.get("scrolled_to"):
        await A.agent._settle()
        await A.agent.send_frame()
    out: list[Any] = [_compact(res)]
    if A.cap.frame:
        out.append(Image(data=A.cap.frame, format="jpeg"))
    return out


@mcp.tool(structured_output=False)
async def slip_wait(seconds: float, reason: str = "") -> list[Any]:
    """Wait for a page, download or install (ends early once the screen settles), or for a timer the
    user asked for. Returns a fresh look when it ends."""
    if A.agent is None:
        raise ValueError("call slip_attach first")
    _event("wait", seconds=seconds)
    res = await A.agent.wait(seconds, reason)
    out: list[Any] = [_compact(res)]
    if A.cap.frame:
        out.append(Image(data=A.cap.frame, format="jpeg"))
    return out


@mcp.tool(structured_output=False)
async def slip_paste_diagram(nodes: list[dict[str, Any]] | None = None, edges: list[dict[str, Any]] | None = None,
                             title: str = "", direction: str = "auto", chart: dict[str, Any] | None = None,
                             keep_old: bool = False, format: str = "auto") -> list[Any]:
    """Make a flowchart, diagram or chart and paste it into the attached app: a whiteboard (Excalidraw,
    draw.io) gets editable boxes and arrows, any other app a clean picture. ALWAYS use this for a
    diagram, flowchart, mind map or chart instead of drawing shapes by hand. nodes: [{id, label,
    shape: box|round|diamond, group}] in reading order (same group = same colour); edges: [{from, to,
    label}] (empty = join the nodes in order); chart: {type: bar|line|pie, labels, series: [{name,
    values}], y_label}. To change or add to a diagram you pasted, call it again with the COMPLETE
    diagram: it replaces the old one. keep_old=true only for a second, separate diagram."""
    if A.agent is None:
        raise ValueError("call slip_attach first")
    args = {"nodes": nodes or [], "edges": edges or [], "title": title, "direction": direction,
            "chart": chart, "keep_old": keep_old, "format": format}
    _event("paste_diagram", nodes=len(nodes or []), chart=bool(chart))
    A.calls += 1
    A.cap.response = None
    res = await A.agent.paste_diagram(args)
    call = {"id": f"mcp{A.calls}", "name": "paste_diagram", "args": args}
    await A.agent._respond(call, res)
    out: list[Any] = [_compact(A.cap.response or res)]
    if A.cap.frame:
        out.append(Image(data=A.cap.frame, format="jpeg"))
    return out


@mcp.tool()
async def slip_done(answer: str = "") -> dict[str, Any]:
    """Finish the attached task: answer is the result or a one-line summary. Releases the window.
    A quick check of the screen may send it back (status not_done_yet) with what is missing."""
    import end_check
    if (A.agent is not None and A.goal and answer and end_check.enabled(A.goal or "") and A.checks < 2
            and getattr(A.desk, "execute", False)):
        # Same end check as Live (12-18): a second look at the real screen before done counts.
        A.checks += 1
        try:
            from v2_agent import visible_text
            await A.agent._settle()
            await A.agent.send_frame()
            fr = A.agent.payload.images[0] if getattr(A.agent, "payload", None) else None
            txt = " | ".join(visible_text(A.agent.root)[:120]) if A.agent.root else ""
            chk = await end_check.check(A.goal, fr, txt, list(getattr(A.agent, "done_steps", [])), answer)
        except Exception:
            chk = None
        if chk is not None and not chk.get("done"):
            missing = str(chk.get("missing") or "the screen does not show it yet")
            _event("done_rejected", missing=missing[:200])
            if A.checks < 2:
                return {"status": "not_done_yet", "missing": missing,
                        "message": f"A checker compared the screen with the request: {missing}. Fix that, "
                                   "then call slip_done again."}
            answer = "Couldn't finish — " + missing
    took = round(time.perf_counter() - A.t0, 1) if A.t0 else None
    info = {"status": "done", "answer": answer, "acts": A.calls, "seconds": took}
    _event("done", answer=answer[:800], acts=A.calls, seconds=took)
    print(f"[mcp done] {json.dumps(info)}", file=sys.stderr, flush=True)
    _detach()
    return info


@mcp.tool()
def slip_instant(text: str, window: str = "") -> dict[str, Any]:
    """Millisecond shortcuts with no model: 'scroll down', 'new tab', 'zoom in', 'go back',
    'press ctrl+s' ... in the attached window (or the given one). Returns not_instant for
    anything else: then use slip_act or slip_run_task."""
    from instant import parse
    from v2_stream import DisplayDesk, run_instant
    import win32gui
    root = _find(window) if window else A.root
    if not root:
        raise ValueError("attach a window first or pass window")
    if parse(text, win32gui.GetClassName(root)) is None:
        return {"status": "not_instant"}
    rect = _rect_for(root)
    desk = A.desk if (A.desk is not None and root == A.root) else DisplayDesk(rect, execute=True, virtual_pointer=True)
    desk.fence_root = root
    return run_instant(text, desk, root, rect) or {"status": "not_instant"}


@mcp.tool()
async def slip_run_task(goal: str, window: str, max_steps: int = 30, timeout_s: int = 180) -> dict[str, Any]:
    """Delegate: Nyx's own agent (Gemini Live) does the whole task in that window and
    returns status, answer, model calls, tokens and seconds. One call; no frames come back."""
    root = A.root if (A.root and not window) else _find(window)
    if A.agent is not None and root == A.root:
        _detach()                                  # one driver per window
    rect = _rect_for(root)
    cmd = [sys.executable, str(ROOT / "nyx" / "v2_stream.py"), "--execute", "--hwnd", str(root),
           "--display", ",".join(map(str, rect)), "--max-steps", str(max_steps), "--timeout", str(timeout_s),
           "--confirm", "auto" if CONFIRM == "auto" else "block", "--no-overlay", goal]
    t0 = time.perf_counter()

    def go() -> subprocess.CompletedProcess:
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout_s + 60, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    try:
        proc = await asyncio.to_thread(go)
        out = proc.stdout or ""
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "seconds": round(time.perf_counter() - t0, 1)}
    summary: dict[str, Any] = {}
    for line in reversed(out.splitlines()):
        if line.startswith("{"):
            try:
                summary = json.loads(line)
            except ValueError:
                pass
            break
    return {"status": summary.get("status", "crash"), "answer": summary.get("answer") or summary.get("summary") or "",
            "model_calls": summary.get("calls") or len([l for l in out.splitlines() if l.startswith("[call")]),
            "tokens": summary.get("total_tokens"), "seconds": round(time.perf_counter() - t0, 1)}


async def _main() -> None:
    stdout = anyio.wrap_file(_PROTO_OUT)
    async with stdio_server(stdout=stdout) as (read_stream, write_stream):
        await mcp._lowlevel_server.run(read_stream, write_stream,
                                       mcp._lowlevel_server.create_initialization_options())


if __name__ == "__main__":
    anyio.run(_main)
