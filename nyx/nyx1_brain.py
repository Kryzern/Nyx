"""nyx-1 as the whole brain: he looks, decides, clicks and answers on this PC, with no Gemini in the run.

He stands where the Gemini Live session stands (same calls, same tools), so every guard and helper in v2_stream works for
him too. Unlike Gemini he keeps no long conversation: each step he gets one fresh picture and one short page of text
(the request, what was done, what earlier pages said, what is on screen now), which keeps a step fast.

The model is the same process that finds icons (nyx1_eye.py --start). Bar: /settings, Brain, "nyx-1"; or "nyx-1: ...".
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import time
import urllib.request
from types import SimpleNamespace as NS
from typing import Any

import nyx1_eye
import runlog

NAME = "nyx-1"
MOST_CONTROLS, MOST_TEXT, MOST_EARLIER = 6000, 9000, 12000    # letters, about 3.5 a token; he holds 32,000 tokens
PIXELS = int(os.environ.get("SLIP_NYX1_PIXELS", "900000"))     # of the picture he decides from

SYSTEM = """You operate one Windows app for the user, one tool call at a time. After each call you see the new screen.
Rules:
- First write one short sentence: what is done and what comes next. Then make exactly one tool call.
- Controls are named like Btn:Save, Link:Inbox, Edit:Search, Cmb:Country, Item:Portugal. Copy the name exactly from CONTROLS.
- Put steps you already know in one act: click a field, type, click the next field, type, click the button.
- steps is a list of objects: [{"op":"click","target_label":"Edit:Name"},{"op":"type","text":"Ada"},{"op":"click","target_label":"Btn:Save"}]
- To choose in a dropdown: click the Cmb, then click Item:<choice>.
- Only for something with no name: describe it in target_label and give x and y, 0 to 1000 across the picture.
- If what you need is not in CONTROLS, use find or scroll.
- Never do again what DONE SO FAR says worked. If the last step changed nothing, do something else.
- Do every part of the request, and nothing it did not ask for. Use exact values you read, never guesses.
- Before each call compare the REQUEST with DONE SO FAR, part by part. If every part worked, or you can answer the question,
  call done with the answer. Repeating a finished step does it twice, which is wrong."""


def _tool(name: str, words: str, need: list[str], /, **props: Any) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": words, "parameters": {
        "type": "object", "properties": props, "required": need}}}


_S, _I = {"type": "string"}, {"type": "integer"}
TOOLS = [
    _tool("act", "Do 1 to 8 steps in order.", ["steps"], steps={"type": "array", "items": {"type": "object", "required": ["op"], "properties": {
        "op": {"type": "string", "enum": ["click", "double", "right", "type", "key", "scroll", "drag"]},
        "target_label": {"type": "string", "description": "exact name from CONTROLS"},
        "text": {"type": "string", "description": "for type"}, "keys": {"type": "string", "description": "for key: enter, ctrl+a, esc"},
        "scroll_delta": {"type": "integer", "description": "for scroll: -5 is down, 5 is up"},
        "end_label": {"type": "string", "description": "for drag: where to drop"}, "x": _I, "y": _I, "x2": _I, "y2": _I,
        "commit_barrier": {"type": "boolean", "description": "true on a step that sends, buys or deletes"}}}}),
    _tool("find", "Search the whole page, also what is scrolled away. Returns names you can click.", ["text"], text=_S),
    _tool("open_app", "Open a Windows app or switch to it.", ["name"], name=_S),
    _tool("wait", "Wait for something slow.", ["seconds"], seconds={"type": "number"}),
    _tool("done", "Finish. Give the answer, or say what was done.", ["summary"], summary=_S),
]


def available() -> bool:
    return nyx1_eye.HOW.exists()


def _value(raw: str) -> Any:
    raw = raw.strip("\n")
    try:
        return json.loads(raw)
    except ValueError:
        return raw


OPS = ("click", "double", "right", "type", "key", "scroll", "drag")


def _steps(raw: Any) -> list[dict[str, Any]] | None:
    """Steps as objects, or as the flat list he sometimes writes: ["click", "Btn:Save", "type", "Ada"]."""
    raw = [raw] if isinstance(raw, dict) else raw
    if not isinstance(raw, list) or not raw:
        return None
    out, i = [], 0
    while i < len(raw):
        s = raw[i]
        if isinstance(s, dict):
            if s.get("op") not in OPS + ("look", "zoom"):
                return None
            out.append(s)
        elif isinstance(s, list):
            out += _steps(s) or []
        elif s in OPS and i + 1 < len(raw):
            i += 1
            slot = {"type": "text", "key": "keys", "scroll": "scroll_delta"}.get(s, "target_label")
            out.append({"op": s, slot: raw[i]})
        else:
            return None
        i += 1
    return out or None


def parse(text: str) -> tuple[str, dict[str, Any]] | None:
    """The first tool call in what he wrote, in the tag form he was taught or as plain JSON."""
    m = re.search(r"<function=([\w-]+)>(.*?)(?:</function>|</tool_call>|$)", text, re.S)
    if m:
        name = m[1]
        args = {k: _value(v) for k, v in re.findall(r"<parameter=([\w-]+)>(.*?)(?:</parameter>|(?=<parameter=)|$)", m[2], re.S)}
    else:
        at = text.find("{")
        if at < 0:
            return None
        try:
            got = json.JSONDecoder().raw_decode(text[at:])[0]
        except ValueError:
            return None
        name = str(got.get("name") or ("act" if "steps" in got else ""))
        args = got.get("arguments") or got.get("parameters") or got
    if name in OPS and isinstance(args, dict):              # <function=click>: one step on its own
        name, args = "act", {"steps": [{**args, "op": name}]}
    if name not in {t["function"]["name"] for t in TOOLS} or not isinstance(args, dict):
        return None
    if name == "act":
        steps = _steps(args.get("steps"))
        if not steps:
            return None
        args = {"steps": steps[:8]}
    if name == "done":
        args = {"summary": str(args.get("summary") or args.get("answer") or "")}
    if name == "wait":
        try:
            args = {"seconds": min(60.0, max(1.0, float(args.get("seconds") or 2)))}
        except (TypeError, ValueError):
            args = {"seconds": 2.0}
    return name, args


def _names(listing: str) -> list[str]:
    return [x.strip() for x in listing.removeprefix("Visible controls:").split(", ") if x.strip()]


def _step(s: dict[str, Any]) -> str:
    what = str(s.get("target_label") or s.get("text") or s.get("keys") or s.get("scroll_delta") or "")
    return f"{s.get('op')} {what}".strip()[:90]


class Session:
    """The part of a Gemini Live session that v2_stream uses."""
    brain = NAME
    HIDE = re.compile(r"^(Tab search|You|Chrome|Doc:|view_\d+$|Btn:(Minimize|Maximize|Close|Reload|You|Chrome|Tab search|"
                      r"Bookmark this tab|View site information)$)")

    def __init__(self, goal: str, log: Any = print) -> None:
        self.goal, self.log = goal, log
        self.controls: list[str] = []
        self.screen: list[str] = []
        self.frame: bytes | None = None
        self.did: list[str] = []
        self.earlier: dict[str, str] = {}                   # page address -> what it said
        self.last, self.notes = "", []
        self.open: tuple[str, str] | None = None            # the call that waits for its result
        self.wake, self.n, self.misses = asyncio.Event(), 0, 0

    # What Nyx sends -------------------------------------------------------------------------------------------------
    async def send_realtime_input(self, *, text: str | None = None, video: Any = None, audio: Any = None, **_: Any) -> None:
        if video is not None:
            self.frame = video["data"] if isinstance(video, dict) else video.data
        if text:
            m = re.search(r"\nVisible controls: (.*?)(?=\n|$)", text, re.S)
            if m:
                self.controls = _names(m[1])
            elif not text.startswith("Goal:"):
                self.notes.append(text[:400])
            self.ready()

    async def send_client_content(self, *, turns: Any = None, turn_complete: bool = True, **_: Any) -> None:
        for t in turns if isinstance(turns, list) else [turns] if turns else []:
            for p in t.get("parts") or []:
                if p.get("text"):
                    self.notes.append(str(p["text"])[:400])
        if turn_complete:
            self.ready()

    async def send_tool_response(self, *, function_responses: Any) -> None:
        for r in function_responses:
            self.result(r.get("name") or "", r.get("response") or {})
        self.open = None
        self.ready()

    def ready(self) -> None:
        if self.open is None:
            self.wake.set()

    def result(self, name: str, r: dict[str, Any]) -> None:
        r = dict(r)
        new, were = r.pop("visible_controls", None), self.controls
        if isinstance(new, str) and not new.startswith("unchanged"):
            self.controls = _names(new)
        elif isinstance(new, dict):
            d = new.get("same_as_before_except") or {}
            gone = set(d.get("gone") or ())
            self.controls = list(d.get("new") or ()) + [c for c in self.controls if c not in gone]
        now = r.pop("screen_text_now", None)
        if isinstance(now, list):
            before, after = self.page(self.screen), self.page(now)
            if self.screen and before != after:             # leaving a page: keep what it said
                self.earlier.pop(before, None)
                self.earlier[before] = " | ".join(self.said(self.screen))[:3000]
            self.screen = now
        what = self.open[1] if self.open else name
        ok = r.get("ok") is not False and not str(r.get("status", "")).startswith(("refused", "repeat", "not_"))
        change = r.pop("text_changed", None) or {}
        came = [str(x) for x in (change.get("appeared") or () if isinstance(change, dict) else [change]) if not self.HIDE.match(str(x))]
        # "Link:Cart (2)" is new where "Link:Cart (0)" was: often the only sign that it worked.
        came = [c for c in self.controls if c not in were and re.search(r"\(\d+\)|^(Btn|Link|Tab):", c)][:4] + came if were else came
        came = [c for c in came if not c.startswith("Address and search bar")]
        self.did.append(f"{what} -> " + ((f"worked, now: {'; '.join(came)[:220]}" if came else "nothing new appeared") if ok else
                                         "DID NOT WORK: " + str(r.get("message") or r.get("reason") or r.get("status") or "")[:200]))
        for k in ("goal", "done_so_far", "window_when_asked", "next", "screen", "steps", "ok", "text_cursor", "focused_now",
                  "other_tabs_last_read", "grid_on_screen"):
            r.pop(k, None)
        self.last = "; ".join(f"{k}: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}" for k, v in r.items())[:1100]

    @staticmethod
    def page(lines: list[str]) -> str:
        return next((str(t).split("=", 1)[1].strip(' "') for t in lines if str(t).startswith("Address and search bar")), "")

    def said(self, lines: list[str]) -> list[str]:
        return [str(t) for t in lines if not self.HIDE.match(str(t)) and not str(t).startswith("Address and search bar")]

    # What he reads --------------------------------------------------------------------------------------------------
    def prompt(self) -> list[dict[str, str]]:
        controls = [c for c in self.controls if not self.HIDE.match(c)]
        controls.sort(key=lambda c: ":" not in c.split(" ")[0])         # things to press first, plain text last
        here = self.page(self.screen)
        part = [f"REQUEST: {self.goal}"]
        if self.did:
            part.append("DONE SO FAR:\n" + "\n".join(f"{i}. {d}" for i, d in list(enumerate(self.did, 1))[-14:]))
        old = [f"[{k}] {v}" for k, v in self.earlier.items() if k and k != here and v]
        if old:
            part.append("READ EARLIER:\n" + "\n".join(old)[-MOST_EARLIER:])
        part.append(f"SCREEN NOW ({here}):\n" + "\n".join(self.said(self.screen))[:MOST_TEXT])
        part.append("CONTROLS: " + ", ".join(controls)[:MOST_CONTROLS])
        if self.last:
            part.append("LAST RESULT: " + self.last)
        if self.notes:
            part.append("NOTE: " + " ".join(self.notes[-2:]))
        part.append(f"REQUEST again: {self.goal}\nIs every part of it done? Then call done. Otherwise make the next call.")
        return [{"role": "system", "content": SYSTEM + time.strftime("\nToday is %A %d %B %Y.")},
                {"role": "user", "content": "\n\n".join(part)}]

    def picture(self) -> str | None:
        if not self.frame or PIXELS <= 0:
            return None
        from PIL import Image
        im = Image.open(io.BytesIO(self.frame)).convert("RGB")
        k = (PIXELS / (im.width * im.height)) ** .5
        if k < 1:
            im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        out = io.BytesIO()
        im.save(out, "JPEG", quality=88)
        return base64.b64encode(out.getvalue()).decode()

    def ask(self, heat: float) -> str:
        body = json.dumps({"messages": self.prompt(), "image": self.picture(), "tools": TOOLS, "most": 420, "heat": heat}).encode()
        with urllib.request.urlopen(urllib.request.Request(f"{nyx1_eye.URL}/say", body), timeout=40) as r:
            return r.read().decode("utf8", "replace")

    # What Nyx reads -------------------------------------------------------------------------------------------------
    async def receive(self):
        while True:
            await self.wake.wait()
            self.wake.clear()
            start = time.perf_counter()
            text = await asyncio.to_thread(self.ask, .5 if self.misses else 0.)
            took = round((time.perf_counter() - start) * 1000)
            got = parse(text)
            thought = re.split(r"<tool_call>|<function=|\{", text, maxsplit=1)[0].strip()
            self.log(f"[nyx-1 brain] {took} ms | {(thought if got else text)[:300]!r}")
            if (run := runlog.current()) is not None:
                run.event("nyx1", ms=took, wrote=text[:2000], read=self.prompt()[1]["content"][:20000])
            if got is None:
                self.misses += 1
                if self.misses < 3:
                    self.notes.append("Your last reply had no valid tool call. Reply with exactly one.")
                    self.wake.set()
                    continue
                got = ("done", {"summary": thought[:400] or "I could not work out the next step."})
            self.misses, self.notes = 0, []
            self.n += 1
            name, args = got
            self.open = (name, "; ".join(map(_step, args["steps"])) if name == "act" else
                         f"{name} {next(iter(args.values()), '')}"[:120])
            yield NS(server_content=None, tool_call_cancellation=None, usage_metadata=None,
                     tool_call=NS(function_calls=[NS(id=f"nyx1_{self.n}", name=name, args=args)]))


class connect:
    """async with connect(goal) as session: ... Loads him first if he is not in memory yet."""
    def __init__(self, goal: str, log: Any = print, status: Any = None) -> None:
        self.goal, self.log, self.status = goal, log, status

    async def __aenter__(self) -> Session:
        for k in ("SLIP_END_CHECK", "SLIP_END_CHECK_TARGETS", "SLIP_GOAL_WATCH", "SLIP_PLANNER"):
            os.environ[k] = "0"                             # those ask Gemini
        if not nyx1_eye.running():
            if self.status:
                self.status("working", "Loading nyx-1 (about 30 seconds)")
            nyx1_eye.start()
            for _ in range(180):
                await asyncio.sleep(1)
                if await asyncio.to_thread(nyx1_eye.running):
                    break
            else:
                raise RuntimeError("nyx-1 did not start; see results/nyx1_server.log")
        return Session(self.goal, self.log)

    async def __aexit__(self, *_: Any) -> None:
        return None
