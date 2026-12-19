"""End check (SLIP_END_CHECK, default OFF temporarily; set SLIP_END_CHECK=1 to enable): before a run counts as done, a separate, short Gemini
Live session (Live only, no other model) looks at the final screen and judges whether the
request is really done. It is a fresh session, so it does not share the acting model's
belief that it finished (12-18: Monkeytype, "another song" and the wallpaper all ended
"done" without being done).

check(...) -> {"done": bool, "missing": str} or None when it could not decide (timeout, error).
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any

LOG = Path(__file__).resolve().parents[1] / "results" / "end_check.jsonl"

SYSTEM = ("You check a computer-use agent's work. You see the real screen now. You never act. "
          "Answer in as few words as possible.")

PROMPT = """The user asked: {goal}
The agent's steps: {steps}
The agent says: {answer}
Screen text now: {text}

Look at the screenshot (the real screen now). Is the request actually done?
- Say not done ONLY for a concrete problem you can point to: something the request asks for is
  missing or wrong on screen, a value is not saved, text went into the wrong place, the thing
  playing/open is not what was asked, or the answer contradicts the screen.
- Earlier parts often happened on screens that are gone now (another tab, another app, a menu
  that closed): when the steps show they were done and nothing on screen contradicts them, they
  count as done. Never ask for proof that is simply out of view.
- If the user asked to skip or dismiss something (an ad, a track, a dialog) and the steps show
  the Skip/Next/Close control was clicked and the screen now shows the video/content playing or
  the control gone, that is done: do not require the control to still be visible.
- A question answered from the page: check the answer against what the screen shows.
Answer with exactly "yes" if it is done, or "no, " followed by what is not done in at most 12 words."""


def enabled(goal: str = "") -> bool:
    """On for every task with SLIP_END_CHECK=1. Off by default, except for goals with a target
    the screen can prove (SLIP_END_CHECK_TARGETS, default on): live 12-19, 2048 'until a tile
    of 64' was called done after 13 blind key presses with no 64 on the board."""
    if os.environ.get("SLIP_END_CHECK", "0") != "0":
        return True
    return bool(goal) and os.environ.get("SLIP_END_CHECK_TARGETS", "1") != "0" and has_target(goal)


import re as _re
_TARGET = _re.compile(
    r"\b(?:until|till|reach|get (?:to|a|an|the)|score|at least|tile of|beat|win|solve|finish the "
    r"(?:game|level|puzzle)|clear the (?:level|board)|high ?score|go(?:ing)? for (?:a |an |the )?\d{2,})\b", _re.I)


def has_target(goal: str) -> bool:
    """A goal with an end state to verify (a score, a tile, a win), not an open errand."""
    return bool(_TARGET.search(goal or ""))


def _parse(text: str) -> dict[str, Any] | None:
    t = (text or "").strip().strip('"').strip()
    m0 = re.match(r"(yes|no)\b[\s,.:;\-\u2014]*(.*)", t, re.I | re.S)
    if m0:
        done = m0.group(1).lower() == "yes"
        return {"done": done, "missing": "" if done else m0.group(2).strip().rstrip(".")[:300]}
    return _parse_json(text)


def _parse_json(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        # A spoken/streamed reply can lose its closing brace (12-18): read the fields directly.
        d = re.search(r'"?done"?\s*:\s*(true|false)', text or "", re.I)
        if not d:
            return None
        ms = re.search(r'"?missing"?\s*:\s*"([^"]*)', text or "", re.I)
        return {"done": d.group(1).lower() == "true", "missing": (ms.group(1) if ms else "")[:300]}
    try:
        out = json.loads(m.group(0))
    except ValueError:
        # transcripts sometimes say true/false oddly; last resort: look for the word
        low = (text or "").lower()
        if '"done": true' in low or "done: true" in low:
            return {"done": True, "missing": ""}
        if '"done": false' in low or "done: false" in low:
            return {"done": False, "missing": ""}
        return None
    if not isinstance(out, dict) or not isinstance(out.get("done"), bool):
        return None
    return {"done": out["done"], "missing": str(out.get("missing") or "")[:300]}


async def check(goal: str, frame: bytes | None, text: str, steps: list[str], answer: str,
                *, timeout: float = 9.0) -> dict[str, Any] | None:
    t0 = time.perf_counter()
    out: dict[str, Any] | None = None
    raw = ""
    try:
        out, raw = await asyncio.wait_for(_ask(goal, frame, text, steps, answer), timeout)
    except Exception as exc:                      # timeout, connection: the run goes on without it
        raw = f"error: {exc!r}"[:300]
        out = None
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "goal": goal[:200],
                                "answer": answer[:200], "verdict": out, "raw": raw[:400],
                                "ms": round((time.perf_counter() - t0) * 1000)}, ensure_ascii=False) + "\n")
    except OSError:
        pass
    return out


def _config() -> dict[str, Any]:
    from v2_stream import stream_live_config, _high_frames
    cfg = stream_live_config("", media_resolution="MEDIA_RESOLUTION_HIGH" if _high_frames()
                             else "MEDIA_RESOLUTION_MEDIUM")
    cfg.pop("tools", None)
    cfg.pop("context_window_compression", None)
    cfg["system_instruction"] = SYSTEM
    # Gemini 4 Live only answers in audio (TEXT is refused), and speaking JSON took 7.6 s: the
    # reply is a word or a short sentence, read from the transcript.
    return cfg


_warm: tuple[Any, Any, Any] | None = None          # (future -> session, release event, task)


def prewarm(goal: str = "") -> None:
    """Open the checker's Live session in the background at the start of a request, so the check
    at the end does not pay for connecting (~1-2 s). Safe to call repeatedly."""
    global _warm
    if not enabled(goal) or os.environ.get("SLIP_END_CHECK_WARM", "1") == "0" or _warm is not None:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    fut = loop.create_future()
    release = asyncio.Event()

    async def hold() -> None:
        try:
            from google import genai
            from slip import gemini_key
            import model_policy
            async with genai.Client(api_key=gemini_key().strip()).aio as client:
                async with model_policy.connect(client, "check", _config(), model=model_policy.LIVE) as s:
                    if not fut.done():
                        fut.set_result(s)
                    await asyncio.wait_for(release.wait(), 600)
        except Exception as exc:
            if not fut.done():
                fut.set_exception(exc)

    _warm = (fut, release, loop.create_task(hold()))


async def _session_round(s: Any, parts: list[dict[str, Any]]) -> str:
    got: list[str] = []
    await s.send_client_content(turns={"role": "user", "parts": parts}, turn_complete=True)
    async for msg in s.receive():
        sc = getattr(msg, "server_content", None)
        if sc is None:
            continue
        tr = getattr(sc, "output_transcription", None)
        if tr is not None and getattr(tr, "text", None):
            got.append(tr.text)
        if sc.model_turn:
            got += [p.text for p in sc.model_turn.parts if getattr(p, "text", None)]
        if getattr(sc, "turn_complete", False):
            break
    return "".join(got)


async def _ask(goal: str, frame: bytes | None, text: str, steps: list[str], answer: str):
    global _warm
    prompt = PROMPT.format(goal=goal[:600], steps="; ".join(steps[-15:])[:1500], answer=answer[:500],
                           text=text[:1800])
    parts: list[dict[str, Any]] = []
    if frame:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": frame}})
    parts.append({"text": prompt})
    warm, _warm = _warm, None
    if warm is not None:
        fut, release, _task = warm
        try:
            s = await asyncio.wait_for(asyncio.shield(fut), 3.0)
            try:
                raw = await _session_round(s, parts)
                return _parse(raw), raw
            finally:
                release.set()
        except Exception:
            release.set()                      # fall back to a fresh session
    from google import genai
    from slip import gemini_key
    import model_policy
    async with genai.Client(api_key=gemini_key().strip()).aio as client:
        async with model_policy.connect(client, "check", _config(), model=model_policy.LIVE) as s:
            raw = await _session_round(s, parts)
    return _parse(raw), raw


# ---------------------------------------------------------------- progress watch
# 12-19 bar: 2048 reached 128 for a goal of 64 and kept pressing keys. The tiles are drawn, not
# text, so only a look at the frame can tell. One persistent Live session, asked after each
# batch in the background: "is the goal on screen right now?" (SLIP_GOAL_WATCH, default on).

WATCH_PROMPT = """The user asked: {goal}
Look only at this screenshot (the screen right now). Is that goal already reached on screen?
Judge the exact thing asked for (a tile/piece/item itself, not a score or counter that happens
to show the same number). Reaching more than asked also counts (a bigger tile than asked).
Answer exactly "yes" or "no"."""

_watch: dict[str, Any] = {}


def watch_enabled(goal: str) -> bool:
    return os.environ.get("SLIP_GOAL_WATCH", "0") != "0" and has_target(goal)


async def _watch_session() -> Any:
    s = _watch.get("s")
    if s is not None and _watch.get("rounds", 0) < int(os.environ.get("SLIP_GOAL_WATCH_ROUNDS", "4")):
        return s
    await close_watch()
    fut: asyncio.Future = asyncio.get_running_loop().create_future()
    release = asyncio.Event()

    async def hold() -> None:
        try:
            from google import genai
            from slip import gemini_key
            import model_policy
            async with genai.Client(api_key=gemini_key().strip()).aio as client:
                cfg = _config()
                # Quota (12-19): a Live session re-reads its whole history every turn, so the watch
                # keeps it short (fresh session every few rounds) and the frames medium detail.
                cfg["media_resolution"] = os.environ.get("SLIP_GOAL_WATCH_RES", "MEDIA_RESOLUTION_MEDIUM")
                async with model_policy.connect(client, "check", cfg, model=model_policy.LIVE) as ss:
                    fut.set_result(ss)
                    await asyncio.wait_for(release.wait(), 900)
        except Exception as exc:
            if not fut.done():
                fut.set_exception(exc)

    task = asyncio.get_running_loop().create_task(hold())
    s = await asyncio.wait_for(fut, 8.0)
    _watch.update(s=s, release=release, task=task, rounds=0)
    return s


async def close_watch() -> None:
    rel = _watch.pop("release", None)
    _watch.pop("s", None)
    _watch.pop("task", None)
    if rel is not None:
        rel.set()


async def goal_seen(goal: str, frame: bytes | None, *, timeout: float = 8.0) -> bool | None:
    """True when the goal is visibly reached in the frame, False if not, None if unsure."""
    if not frame:
        return None
    gap = float(os.environ.get("SLIP_GOAL_WATCH_GAP", "4"))
    if time.perf_counter() - _watch.get("last", -1e9) < gap:
        return None                               # at most one look every few seconds
    _watch["last"] = t0 = time.perf_counter()
    raw = ""
    try:
        s = await _watch_session()
        _watch["rounds"] = _watch.get("rounds", 0) + 1
        raw = await asyncio.wait_for(_session_round(s, [
            {"inline_data": {"mime_type": "image/jpeg", "data": frame}},
            {"text": WATCH_PROMPT.format(goal=goal[:400])}]), timeout)
    except Exception as exc:
        raw = f"error: {exc!r}"[:200]
        await close_watch()
    w = re.findall(r"\b(yes|no)\b", raw or "", re.I)
    out = None if not w else w[0].lower() == "yes"
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "watch": goal[:200], "seen": out,
                                "raw": raw[:200], "ms": round((time.perf_counter() - t0) * 1000)}) + "\n")
    except OSError:
        pass
    return out
