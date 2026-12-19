"""Real Gemini Live runs of the V2 loop on one display, with UI Automation ground truth.

    python v2_live_run.py --execute                 # Calculator on the first non-primary display
    python v2_live_run.py --execute --rounds 3

Each instruction is one `V2Runtime.act_once` call: capture -> Gemini 4 Live `act`
tool call -> fenced SendInput click -> dirty-rect evidence. Ground truth comes
from UI Automation, never from the model: a step is correct only if the click
point lies inside the intended control's bounding rectangle, and a round is
correct only if Calculator's display shows the expected value afterwards.

Rows go to results/v2_live_runs.jsonl. Times are perf_counter based, in ms.
Tokens are the SDK's usage_metadata totals as GeminiLiveTransport reports them.
Hands off the chosen display while this runs: physical input halts the loop.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]

import argparse
import asyncio
import ctypes
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import comtypes.client
import win32con
import win32gui

import model_policy
from os_events import OsEvents, list_monitors, window_rect
from v2_live_adapter import v2_live_config
from v2_runtime import DisplayDesk, V2Runtime

OUT = (Path(__file__).resolve().parents[1] / "results") / "v2_live_runs.jsonl"
UIA_AUTOMATION_ID = 30011
UIA_NAME = 30005
TREE_DESCENDANTS = 4
INVOKE_PATTERN = 10000

# (instruction, AutomationId that must contain the click)
ROUNDS = [
    ([("Click the 7 button", "num7Button"), ("Click the plus button", "plusButton"),
      ("Click the 8 button", "num8Button"), ("Click the equals button", "equalButton")], "15"),
    ([("Click the 3 button", "num3Button"), ("Click the multiply button", "multiplyButton"),
      ("Click the 9 button", "num9Button"), ("Click the equals button", "equalButton")], "27"),
    ([("Click the 6 button", "num6Button"), ("Click the minus button", "minusButton"),
      ("Click the 4 button", "num4Button"), ("Click the equals button", "equalButton")], "2"),
]


class Uia:
    def __init__(self, hwnd: int) -> None:
        lib = comtypes.client.GetModule("UIAutomationCore.dll")
        self.lib = lib
        self.auto = comtypes.client.CreateObject(lib.CUIAutomation, interface=lib.IUIAutomation)
        self.hwnd = hwnd

    def find(self, automation_id: str):
        root = self.auto.ElementFromHandle(self.hwnd)
        cond = self.auto.CreatePropertyCondition(UIA_AUTOMATION_ID, automation_id)
        return root.FindFirst(TREE_DESCENDANTS, cond)

    def rect(self, automation_id: str):
        el = self.find(automation_id)
        if not el:
            return None
        r = el.CurrentBoundingRectangle
        return (r.left, r.top, r.right, r.bottom)

    def rect_by_name(self, name: str):
        root = self.auto.ElementFromHandle(self.hwnd)
        el = root.FindFirst(TREE_DESCENDANTS, self.auto.CreatePropertyCondition(UIA_NAME, name))
        if not el:
            return None
        r = el.CurrentBoundingRectangle
        return (r.left, r.top, r.right, r.bottom)

    def name(self, automation_id: str) -> str:
        el = self.find(automation_id)
        return el.CurrentName if el else ""

    def invoke(self, automation_id: str) -> bool:
        el = self.find(automation_id)
        if not el:
            return False
        pattern = el.GetCurrentPattern(INVOKE_PATTERN).QueryInterface(self.lib.IUIAutomationInvokePattern)
        pattern.Invoke()
        return True


class CalculatorTask:
    """Arithmetic on Calculator. Click ground truth: the AutomationId's rect; round truth: the display."""
    name = "calculator"

    def open(self, display) -> int:
        return open_calculator(display)

    def rounds(self, count: int):
        for i in range(count):
            steps, expected = ROUNDS[i % len(ROUNDS)]
            yield [dict(instruction=text, target_id=aid) for text, aid in steps], expected

    async def reset(self, uia: "Uia") -> bool:
        return await reset_calculator(uia)

    def round_ok(self, uia: "Uia", expected) -> tuple[bool, str]:
        shown = uia.name("CalculatorResults")
        return shown.strip().endswith(" " + expected), shown

    def close(self, hwnd: int, uia: "Uia") -> None:
        pass


def _paint_windows() -> list[int]:
    out: list[int] = []
    win32gui.EnumWindows(lambda h, _: out.append(h) if win32gui.IsWindowVisible(h)
                         and win32gui.GetClassName(h) == "MSPaintApp" else True, None)
    return out


def ink_pixels(rect) -> int:
    """Pixels on the canvas that are clearly not white (any colour of ink)."""
    import mss
    import numpy as np
    l, t, r, b = rect
    with mss.MSS() as shot:
        px = np.asarray(shot.grab({"left": l, "top": t, "width": r - l, "height": b - t}))[:, :, :3]
    return int((px.astype(int).max(axis=2) < 140).sum())


def red_pixels(rect) -> int:
    import mss
    import numpy as np
    l, t, r, b = rect
    with mss.MSS() as shot:
        px = np.asarray(shot.grab({"left": l, "top": t, "width": r - l, "height": b - t}))[:, :, :3]
    bgr = px.astype(int)
    return int(((bgr[:, :, 2] > 170) & (bgr[:, :, 1] < 90) & (bgr[:, :, 0] < 90)).sum())


class PaintTask:
    """A fresh untitled Paint canvas: pick a tool and colour, draw, switch tool.

    Clicks are judged by the named control's UIA rect; the stroke by red pixels that
    appear on the canvas (screen pixels, not the model's word). Closed without saving.
    """
    name = "paint"

    def __init__(self) -> None:
        self.canvas = None
        self.red_before = 0

    def open(self, display) -> int:
        before = set(_paint_windows())
        subprocess.Popen(["mspaint.exe"])
        hwnd = None
        deadline = time.time() + 20
        while hwnd is None and time.time() < deadline:
            time.sleep(0.3)
            hwnd = next((h for h in _paint_windows() if h not in before), None)
        if hwnd is None:
            raise SystemExit("Paint window did not appear")
        left, top = display[0], display[1]
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        win32gui.SetWindowPos(hwnd, None, left + 40, top + 700, 1000, 760, win32con.SWP_NOZORDER)
        time.sleep(1.5)
        return hwnd

    def _stroke_check(self, uia: "Uia"):
        def check() -> bool:
            time.sleep(0.3)
            return red_pixels(self.canvas) - self.red_before > 150
        return check

    def rounds(self, count: int):
        yield [
            dict(instruction="Select the Pencil tool", target_name="Pencil"),
            dict(instruction="Pick the Red color", target_name="Red"),
            dict(instruction="Drag across the middle of the white canvas from left to right to draw a line with the pencil", check="stroke"),
            dict(instruction="Select the Eraser tool", target_name="Eraser"),
        ], "stroke"

    async def reset(self, uia: "Uia") -> bool:
        self.canvas = uia.rect("image")
        if self.canvas is None:
            return False
        self.red_before = red_pixels(self.canvas)
        return True

    def round_ok(self, uia: "Uia", expected) -> tuple[bool, str]:
        added = red_pixels(self.canvas) - self.red_before
        return added > 150, f"{added} new red pixels on the canvas"

    def close(self, hwnd: int, uia: "Uia") -> None:
        """Close without saving: WM_CLOSE, then invoke "Don't save" if Paint asks."""
        win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
        for _ in range(20):
            time.sleep(0.25)
            if not win32gui.IsWindow(hwnd):
                return
            # Paint names it "Don’t save" (curly apostrophe): match the dialog's
            # SecondaryButton and check the name after normalising, never invoke Save.
            try:
                el = uia.auto.ElementFromHandle(hwnd).FindFirst(
                    TREE_DESCENDANTS, uia.auto.CreatePropertyCondition(UIA_AUTOMATION_ID, "SecondaryButton"))
                if el and el.CurrentName.replace("\u2019", "'").casefold() == "don't save":
                    el.GetCurrentPattern(INVOKE_PATTERN).QueryInterface(uia.lib.IUIAutomationInvokePattern).Invoke()
            except Exception:
                pass
        print("WARNING: Paint did not close; its save prompt may still be open", flush=True)


class PaintDrawTask(PaintTask):
    """Draw with the default black pencil: Pencil tool, a stroke on the canvas, Eraser tool."""
    name = "paint-draw"

    def _stroke_check(self, uia: "Uia"):
        def check() -> bool:
            time.sleep(0.3)
            return ink_pixels(self.canvas) - self.red_before > 150
        return check

    def rounds(self, count: int):
        yield [
            dict(instruction="Select the Pencil tool", target_name="Pencil"),
            dict(instruction="Drag across the middle of the white canvas from left to right to draw a line with the pencil", check="stroke"),
            dict(instruction="Select the Eraser tool", target_name="Eraser"),
        ], "stroke"

    async def reset(self, uia: "Uia") -> bool:
        self.canvas = uia.rect("image")
        if self.canvas is None:
            return False
        self.red_before = ink_pixels(self.canvas)
        return True

    def round_ok(self, uia: "Uia", expected) -> tuple[bool, str]:
        added = ink_pixels(self.canvas) - self.red_before
        return added > 150, f"{added} new ink pixels on the canvas"


TASKS = {"calculator": CalculatorTask, "paint": PaintTask, "paint-draw": PaintDrawTask}


def find_calculator() -> int | None:
    """Calculator's visible frame window. Skips cloaked windows: live, the bench moved the
    inner CoreWindow, which orphaned it (cloaked, frame gone) and the agent found nothing."""
    import ctypes
    found = []

    def visit(hwnd, _):
        if win32gui.IsWindowVisible(hwnd) and win32gui.GetWindowText(hwnd) == "Calculator":
            cloaked = ctypes.c_int(0)
            ctypes.windll.dwmapi.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), 4)
            if not cloaked.value:
                found.append(hwnd)
        return True
    win32gui.EnumWindows(visit, None)
    frames = [h for h in found if win32gui.GetClassName(h) == "ApplicationFrameWindow"]
    return (frames or found or [None])[0]


def open_calculator(display) -> int:
    hwnd = find_calculator()
    if hwnd is None:
        subprocess.Popen(["calc.exe"])
        deadline = time.time() + 15
        while hwnd is None and time.time() < deadline:
            time.sleep(0.3)
            hwnd = find_calculator()
    if hwnd is None:
        raise SystemExit("Calculator window did not appear")
    left, top, right, bottom = display
    win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    win32gui.SetWindowPos(hwnd, None, left + 120, top + 300, 420, 640, win32con.SWP_NOZORDER)
    time.sleep(0.8)
    return hwnd


async def reset_calculator(uia: Uia) -> bool:
    """Clear to 0 through UI Automation Invoke (no pointer movement, so no override)."""
    for _ in range(3):
        for automation_id in ("clearEntryButton", "clearButton"):
            if uia.find(automation_id):
                uia.invoke(automation_id)
                await asyncio.sleep(0.15)
        if uia.name("CalculatorResults").strip().endswith(" 0"):
            return True
    return False


def refusal_cause(bus, outcome) -> list | None:
    """For a refused step: the first events that moved the scene or intent past its stamp."""
    result = outcome.result
    if result is None or result.status != "refused":
        return None
    stamp = result.stamp
    later = [e for e in bus.events() if e.scene_id > stamp.scene_id or e.intent_id > stamp.intent_id]
    d = outcome.decision
    timeline = dict(kind="timeline", ms_after_stamp=None, rects=[], hwnd=None,
                    sent=round((d.sent_ns - stamp.timestamp_ns) / 1e6, 1) if d.sent_ns else None,
                    tool=round((d.tool_ns - stamp.timestamp_ns) / 1e6, 1) if d.tool_ns else None)
    return [dict(kind=e.kind, ms_after_stamp=round((e.timestamp_ns - stamp.timestamp_ns) / 1e6, 1),
                 rects=list(e.rects)[:4], hwnd=e.hwnd) for e in later[:3]] + [timeline]


def ms(a, b):
    return None if a is None or b is None else round((b - a) / 1e6, 1)


def inside(point, rect) -> bool:
    return bool(point and rect and rect[0] <= point[0] < rect[2] and rect[1] <= point[1] < rect[3])


DEBUG_DIR = (Path(__file__).resolve().parents[1] / "results") / "v2_live_debug"


def _debug(runtime, session) -> None:
    """Log each payload sent and every raw tool call received (images saved to results/v2_live_debug)."""
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    transport = runtime.pipeline.transport
    infer = transport.infer
    count = [0]

    async def logged_infer(payload):
        count[0] += 1
        for i, image in enumerate(payload.images):
            (DEBUG_DIR / f"{count[0]:02d}_{i}.jpg").write_bytes(image)
        print(f"  payload #{count[0]}: arm={payload.arm} bounds={payload.bounds} image_size={payload.image_size} "
              f"images={len(payload.images)} crop_refinement={payload.is_crop_refinement}", flush=True)
        intent = await infer(payload)
        print(f"  intent #{count[0]}: {intent!r}"[:600], flush=True)
        return intent
    transport.infer = logged_infer

    receive = session.receive

    def logged_receive():
        async def gen():
            async for msg in receive():
                call = getattr(msg, "tool_call", None)
                if call:
                    for fc in call.function_calls or ():
                        print(f"  RAW tool_call {fc.name} {dict(fc.args or {})}", flush=True)
                if getattr(msg, "server_content", None) and getattr(msg.server_content, "turn_complete", False):
                    print("  RAW turn_complete", flush=True)
                usage = getattr(msg, "usage_metadata", None)
                if usage:
                    fields = {k: v for k, v in usage.model_dump(exclude_none=True).items()} if hasattr(usage, "model_dump") else usage
                    print(f"  RAW usage {fields}", flush=True)
                yield msg
        return gen()
    session.receive = logged_receive


async def run(args) -> None:
    from google import genai
    from slip import gemini_key

    monitors = list_monitors()
    chosen = (monitors[args.display] if args.display is not None
              else next((m for m in monitors if not m["primary"]), None))
    if chosen is None:
        raise SystemExit("No non-primary display; pass --display")
    rect = chosen["rect"]
    task = TASKS[args.task]()
    hwnd = task.open(rect)
    uia = Uia(hwnd)
    win = window_rect(hwnd)
    if not (rect[0] <= win[0] and win[2] <= rect[2]):
        raise SystemExit(f"{task.name} is not on the chosen display: {win} vs {rect}")

    desk = DisplayDesk(rect, execute=args.execute, virtual_pointer=args.virtual)
    if args.execute and not args.virtual:
        # Park the pointer on the target window first: a pointer that crosses displays
        # makes DXGI report the whole display dirty, which reads as a surprise.
        desk.run([f"movepx {win[0] + 60 - rect[0]} {win[1] + 15 - rect[1]}"])
        time.sleep(0.5)
    model_policy.authorize(model_policy.LIVE, "chat")
    config = v2_live_config(low_resolution=args.low_resolution)
    if args.media:
        config["media_resolution"] = f"MEDIA_RESOLUTION_{args.media.upper()}"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    OUT.parent.mkdir(exist_ok=True)
    summary = dict(task=task.name, virtual=args.virtual, acts=0, correct=0, advanced=0, tokens=0,
                   rounds_ok=0, rounds=0)
    walls = []

    try:
      async with genai.Client(api_key=gemini_key().strip()).aio as client:
        async with model_policy.connect(client, "chat", config) as session:
          with OsEvents(monitor=chosen["index"]) as events:
              if events.dirty is not None:
                  events.dirty.resolve_full = desk.changed_since_frame
              runtime = V2Runtime(session, desk, bus=events.bus,
                                  root_provider=lambda: hwnd,
                                  scope_provider=lambda: window_rect(hwnd), pad_px=args.pad)
              # Apps keep laying out for a while after launch (Paint repaints ~0.8 s in,
              # measured): wait until the target window is quiet before the first act.
              events.bus.scope(window_rect(hwnd))
              # The FIRST UI Automation walk of a WinUI app (Paint) repaints it (measured):
              # do it now, during warm-up, not between a stamp and its click.
              uia.auto.ElementFromHandle(hwnd).FindAll(TREE_DESCENDANTS, uia.auto.CreateTrueCondition())
              settled = await asyncio.to_thread(events.bus.wait_settled, 800, 6000)
              events.bus.scope(None)
              print("app", settled, flush=True)
              started = time.perf_counter()
              print("connected", model_policy.LIVE, "display", rect, task.name, window_rect(hwnd), flush=True)
              if args.debug:
                  _debug(runtime, session)
              for round_index, (steps, expected) in enumerate(task.rounds(args.rounds)):
                  if not await task.reset(uia):
                      print(f"round {round_index}: could not reset {task.name}, stopping", flush=True)
                      break
                  for step in steps:
                      instruction = step["instruction"]
                      if step.get("target_id"):
                          target_rect = uia.rect(step["target_id"])
                      elif step.get("target_name"):
                          target_rect = uia.rect_by_name(step["target_name"])
                      else:
                          target_rect = None
                      t0 = time.perf_counter_ns()
                      outcome = await runtime.act_once(instruction)
                      t1 = time.perf_counter_ns()
                      d = outcome.decision
                      status = outcome.result.status if outcome.result else None
                      if step.get("check") == "stroke":
                          ok = bool(args.execute) and task._stroke_check(uia)()
                      else:
                          ok = inside(outcome.point, target_rect)
                      row = dict(run=run_id, task=task.name, round=round_index, instruction=instruction,
                                 target=step.get("target_id") or step.get("target_name") or step.get("check"),
                                 target_rect=target_rect, point=outcome.point, correct=ok,
                                 status=status, reason=outcome.reason,
                                 act_ms=round((t1 - t0) / 1e6, 1),
                                 send_to_first_output_ms=ms(d.sent_ns, d.first_output_ns),
                                 send_to_tool_ms=ms(d.sent_ns, d.tool_ns),
                                 tool_to_done_ms=ms(d.tool_ns, t1),
                                 tokens=d.tokens, execute=args.execute, pad=args.pad, media=args.media,
                                 virtual=args.virtual,
                                 tokens_cum=getattr(runtime.pipeline.transport, "trailing_tokens", 0),
                                 elapsed_s=round(time.perf_counter() - started, 2),
                                 cause=refusal_cause(events.bus, outcome))
                      with OUT.open("a", encoding="utf8") as out:
                          out.write(json.dumps(row) + "\n")
                      print(json.dumps({k: row[k] for k in ("instruction", "point", "correct", "status", "reason",
                                                            "act_ms", "send_to_tool_ms", "tool_to_done_ms", "tokens_cum", "cause")}),
                            flush=True)
                      summary["acts"] += 1
                      summary["correct"] += ok
                      summary["advanced"] += status == "advanced"
                      summary["tokens"] += d.tokens or 0
                      walls.append(row["act_ms"])
                      if args.execute and (not ok or status != "advanced"):
                          break
                  await asyncio.sleep(0.5)
                  good, shown = task.round_ok(uia, expected)
                  summary["rounds"] += 1
                  summary["rounds_ok"] += good
                  print(f"round {round_index}: {shown!r}, expected {expected}", flush=True)
              summary["trailing_tokens"] = getattr(runtime.pipeline.transport, "trailing_tokens", 0)
              summary["tokens"] += summary["trailing_tokens"]
              summary["elapsed_s"] = round(time.perf_counter() - started, 1)
              summary["full_frame_resolved"] = getattr(events.dirty, "resolved", 0)
              summary["tokens_per_min"] = round(summary["tokens"] * 60 / max(summary["elapsed_s"], 1e-3))
    finally:
        task.close(hwnd, uia)
    walls.sort()
    if walls:
        summary["act_ms_p50"] = walls[len(walls) // 2]
        summary["act_ms_max"] = walls[-1]
    summary["run"] = run_id
    print("SUMMARY", json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--execute", action="store_true", help="Send real clicks (otherwise preview: model only)")
    parser.add_argument("--display", type=int, help="list_monitors() index; default first non-primary")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--low-resolution", action="store_true")
    parser.add_argument("--debug", action="store_true", help="Log payloads and raw tool calls")
    parser.add_argument("--media", choices=["low", "medium", "high"], help="Live media_resolution override")
    parser.add_argument("--pad", type=int, default=48, help="Evidence region padding around the click point (px)")
    parser.add_argument("--task", choices=sorted(TASKS), default="calculator")
    parser.add_argument("--virtual", action="store_true", help="Virtual black cursor (UIA Invoke / synthetic pen), physical mouse untouched")
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
