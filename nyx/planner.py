"""Optional planner for a Slipstream run. Gemini Live (or any executor) still does every action
and all the talking; the planner only

  plan(goal, frame, text)            -> sub-goals, each with what the screen shows when it is done
  check(goal, frame, text, steps)    -> is the request really done? if not, what is missing
  advise(goal, frame, text, fails)   -> a different approach when the executor is stuck

Turned on with SLIP_PLANNER (off by default; Slipstream never depends on it):
  SLIP_PLANNER=haiku          Claude Code, Haiku, effort high (SLIP_PLANNER_EFFORT to change)
  SLIP_PLANNER=claude:<model> Claude Code with another model
  SLIP_PLANNER=cmd:<command>  any command: gets the prompt on stdin, prints JSON (BYO model)
Every call has a time limit; on any error or timeout the run simply goes on without it.
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

WORK = Path(__file__).resolve().parents[1] / "results" / "planner"

PLAN = """You plan for a computer-use agent that acts on a Windows app window. You never act yourself.
The user's request: {goal}
Screen text now: {text}

Split the request into 1-6 sub-goals in order. For each, give what the screen will visibly show
when it is finished (words or state a checker can see). Add one short tip only if there is a
non-obvious trap (e.g. a dialog to confirm, a field that needs Enter). No sub-goal for things
already done on screen. Reply with JSON only:
{{"parts": [{{"part": "...", "done_when": "..."}}], "tip": "..."}}"""

CHECK = """A computer-use agent says it finished this request: {goal}
Its steps: {steps}
Its answer: {answer}
Screen text now: {text}
Look at the screenshot (the real screen now). Is every part of the request actually done?
Say not done ONLY for a concrete problem you can point to: the screen or the steps show an item
missing, a value not saved, a wrong count, a wrong order, or an answer that contradicts the
screen. Earlier parts often happened on screens that are gone now (another window, a page left
behind, a message already sent, a folder you are no longer in): when the steps show they were
done and nothing on screen contradicts them, they count as done. Never ask for proof that is
simply out of view. Reply with JSON only:
{{"done": true|false, "missing": "what is still not done, one sentence, empty if done"}}"""

ADVISE = """A computer-use agent is stuck on this request: {goal}
Its steps so far: {steps}
Its last failures: {fails}
Screen text now: {text}
Look at the screenshot. Give one different, concrete approach (which control or key to use,
or what to do first), in at most two sentences. Reply with JSON only: {{"advice": "..."}}"""


def enabled() -> bool:
    return bool(os.environ.get("SLIP_PLANNER", "").strip()) and os.environ.get("SLIP_PLANNER") != "0"


def _json(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        out = json.loads(m.group(0))
        return out if isinstance(out, dict) else None
    except ValueError:
        return None


def _claude(prompt: str, frame: bytes | None, model: str, timeout: float) -> str:
    WORK.mkdir(parents=True, exist_ok=True)
    content: list[dict[str, Any]] = []
    if frame:
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                     "data": base64.b64encode(frame).decode()}})
    content.append({"type": "text", "text": prompt})
    msg = json.dumps({"type": "user", "message": {"role": "user", "content": content}})
    effort = os.environ.get("SLIP_PLANNER_EFFORT", "high")
    cmd = ["claude", "-p", "--model", model, "--effort", effort, "--tools", "", "--strict-mcp-config",
           "--input-format", "stream-json", "--output-format", "stream-json", "--verbose"]
    p = subprocess.run(cmd, input=msg + "\n", capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout, cwd=WORK,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for line in reversed(p.stdout.splitlines()):
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "result":
            return str(ev.get("result") or "")
    return ""


def _unwrap(text: str) -> str:
    """A CLI's JSON envelope ({"response": ...} from agy, {"result": ...}) -> the reply text."""
    try:
        env = json.loads(text)
        if isinstance(env, dict):
            for k in ("response", "result", "text", "output"):
                if isinstance(env.get(k), str):
                    return env[k]
    except ValueError:
        pass
    return text


def _ask(prompt: str, frame: bytes | None, timeout: float) -> dict[str, Any] | None:
    spec = os.environ.get("SLIP_PLANNER", "").strip()
    try:
        if spec.startswith("cfg:"):                 # a planner named in brains.json
            import brains
            cfg = brains.config()["planners"].get(spec[4:]) or {}
            if cfg.get("claude_model"):
                return _json(_claude(prompt, frame, str(cfg["claude_model"]), timeout))
            if cfg.get("cmd"):
                argv = [str(a).replace("{prompt}", prompt) for a in cfg["cmd"]]
                p = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   timeout=timeout, cwd=WORK if WORK.exists() else None,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                return _json(_unwrap(p.stdout))
            return None
        if spec.startswith("cmd:"):
            p = subprocess.run(spec[4:], input=prompt, shell=True, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=timeout)
            return _json(_unwrap(p.stdout))
        model = spec.split(":", 1)[1] if spec.startswith("claude:") else "haiku"
        return _json(_claude(prompt, frame, model, timeout))
    except Exception:
        return None


def _log(kind: str, ms: float, out: Any) -> None:
    try:
        WORK.mkdir(parents=True, exist_ok=True)
        with open(WORK / "calls.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "kind": kind, "ms": round(ms), "out": out}) + "\n")
    except OSError:
        pass


def _timed(kind: str, prompt: str, frame: bytes | None, timeout: float) -> dict[str, Any] | None:
    t0 = time.perf_counter()
    out = _ask(prompt, frame, timeout)
    _log(kind, (time.perf_counter() - t0) * 1000, out)
    return out


def plan(goal: str, frame: bytes | None, text: str, timeout: float = 40) -> dict[str, Any] | None:
    out = _timed("plan", PLAN.format(goal=goal, text=text[:1500]), frame, timeout)
    if not out or not isinstance(out.get("parts"), list):
        return None
    parts = [p for p in out["parts"] if isinstance(p, dict) and str(p.get("part", "")).strip()][:6]
    return {"parts": parts, "tip": str(out.get("tip") or "")[:200]} if parts else None


def check(goal: str, frame: bytes | None, text: str, steps: list[str], answer: str,
          timeout: float = 40) -> dict[str, Any] | None:
    out = _timed("check", CHECK.format(goal=goal, steps="; ".join(steps[-15:])[:1500], answer=answer[:400],
                                       text=text[:1500]), frame, timeout)
    if not out or not isinstance(out.get("done"), bool):
        return None
    return {"done": out["done"], "missing": str(out.get("missing") or "")[:300]}


def advise(goal: str, frame: bytes | None, text: str, steps: list[str], fails: list[str],
           timeout: float = 40) -> str | None:
    out = _timed("advise", ADVISE.format(goal=goal, steps="; ".join(steps[-12:])[:1200],
                                         fails="; ".join(fails[-4:])[:600], text=text[:1500]), frame, timeout)
    adv = str((out or {}).get("advice") or "").strip()
    return adv[:300] or None
