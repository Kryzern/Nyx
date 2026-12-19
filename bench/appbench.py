"""Gemini Live -> real, newly opened Windows controls -> independent state readback."""
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import argparse
import asyncio
import ctypes
import json
import random
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import comtypes.client
import cv2
import numpy as np
import win32api
import win32con as vk
import win32gui as gui
import win32process
import win32ui
from google import genai

import desktop
import model_policy
from sight import TAP_TOOL, point, send_prompt, tap_actions, vision_config
from slip import gemini_key


def windows(root=None):
    found = []
    if root:
        gui.EnumChildWindows(root, lambda h, _: found.append(h), None)
    else:
        gui.EnumWindows(lambda h, _: found.append(h), None)
    return found


def pid(hwnd):
    return win32process.GetWindowThreadProcessId(hwnd)[1]


@contextmanager
def launch(kind):
    before = set(windows())
    old = gui.GetForegroundWindow()
    process = subprocess.Popen(["charmap.exe" if kind == "map" else "calc.exe"])
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        for hwnd in set(windows()) - before:
            if not gui.IsWindowVisible(hwnd):
                continue
            if kind == "map":
                if pid(hwnd) != process.pid or not gui.GetDlgItem(hwnd, 108):
                    continue
            elif (gui.GetWindowText(hwnd) != "Calculator" or
                  not any(desktop.executable(h) == "calculatorapp.exe" for h in windows(hwnd))):
                continue
            owner = pid(hwnd)
            try:
                desktop.activate(hwnd)
                time.sleep(.65)
                yield App(hwnd, kind)
            finally:
                if gui.IsWindow(hwnd) and pid(hwnd) == owner:
                    restore = gui.GetForegroundWindow() == hwnd
                    gui.PostMessage(hwnd, vk.WM_CLOSE, 0, 0)
                    if restore and old and gui.IsWindow(old):
                        desktop.activate(old)
            return
        time.sleep(.08)
    raise RuntimeError("No new test window found. Refusing to reuse an existing window.")


def capture(hwnd):
    # Never fall back to a desktop crop: another window could cover this app.
    _, _, w, h = gui.GetClientRect(hwnd)
    handle = gui.GetDC(hwnd)
    src = win32ui.CreateDCFromHandle(handle)
    dst = src.CreateCompatibleDC()
    bitmap = win32ui.CreateBitmap()
    try:
        bitmap.CreateCompatibleBitmap(src, w, h)
        previous = dst.SelectObject(bitmap)
        try:
            if not ctypes.windll.user32.PrintWindow(hwnd, dst.GetSafeHdc(), 3):
                raise RuntimeError("Window capture unavailable")
            image = np.frombuffer(bitmap.GetBitmapBits(True), np.uint8).reshape(h, w, 4)
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        finally:
            dst.SelectObject(previous)
    finally:
        gui.DeleteObject(bitmap.GetHandle())
        dst.DeleteDC()
        src.DeleteDC()
        gui.ReleaseDC(hwnd, handle)


class App:
    def __init__(self, hwnd, kind):
        self.hwnd, self.kind = hwnd, kind
        self.owner = pid(hwnd)
        self.rect = gui.GetWindowRect(hwnd)
        self.desk = desktop.Desktop(True)
        self.desk.focused = hwnd
        self.desk.allow_ocr = False
        if kind == "map":
            self.grid = gui.GetDlgItem(hwnd, 108)
            self.status = gui.GetDlgItem(hwnd, 501)
            self.region = gui.GetWindowRect(self.grid)
        else:
            lib = comtypes.client.GetModule("UIAutomationCore.dll")
            self.auto = comtypes.client.CreateObject(lib.CUIAutomation, interface=lib.IUIAutomation)
            root = self.auto.ElementFromHandle(hwnd)
            def control(name):
                cond = self.auto.CreatePropertyCondition(lib.UIA_AutomationIdPropertyId, name)
                return root.FindFirst(lib.TreeScope_Descendants, cond)
            self.display = control("CalculatorResults")
            self.digits = [control(f"num{i}Button") for i in range(10)]
            self.control = control
            self.clear = control("clearButton")
            if not all([self.display, self.clear, *self.digits]) or self.read() != "0":
                raise RuntimeError("Expected empty Standard Calculator")
            keys = [key.CurrentBoundingRectangle for key in self.digits]
            self.region = (min(b.left for b in keys), min(b.top for b in keys),
                           max(b.right for b in keys), max(b.bottom for b in keys))
        self.check()

    def check(self):
        if (win32api.GetAsyncKeyState(vk.VK_F12) & 0x8000 or gui.GetForegroundWindow() != self.hwnd
                or pid(self.hwnd) != self.owner or gui.GetWindowRect(self.hwnd) != self.rect):
            raise InterruptedError("F12, focus or geometry change")
        if self.kind == "map" and gui.GetWindowRect(self.grid) != self.region:
            raise InterruptedError("Grid changed")

    def read(self):
        if self.kind == "map":
            status = gui.GetWindowText(self.status)
            return chr(int(status[2:6], 16)) if status.startswith("U+") else ""
        return "".join(c for c in self.display.CurrentName if c.isdecimal())

    def frame(self):
        self.check()
        image = capture(self.hwnd)
        origin = gui.ClientToScreen(self.hwnd, (0, 0))
        l, t, r, b = self.region
        image = image[t-origin[1]:b-origin[1], l-origin[0]:r-origin[0]]
        if image.shape[:2] != (b-t, r-l) or image.std() < 5:
            raise RuntimeError("Invalid private capture")
        self.check()
        return image

    def click(self, x, y, reset=False):
        self.check()
        if self.kind == "map":
            if gui.WindowFromPoint((x,y)) != self.grid:
                raise ValueError("Outside grid")
        else:
            allowed = [self.clear] if reset else self.digits
            if not any(r.left <= x < r.right and r.top <= y < r.bottom
                       for r in (key.CurrentBoundingRectangle for key in allowed)):
                raise ValueError("Outside keypad")
        result = self.desk.run([f"clickpx {x} {y}"])
        if result.get("error"):
            raise InterruptedError(result["error"])

    def reset(self):
        if self.kind == "calc" and self.read() != "0":
            self.clear = self.control("clearEntryButton") or self.control("clearButton")
            rect = self.clear.CurrentBoundingRectangle
            self.click((rect.left+rect.right)//2, (rect.top+rect.bottom)//2, True)
            time.sleep(.12)
            if self.read() != "0":
                raise RuntimeError("Calculator did not clear")


async def attempt(client, app, goal, compact, scale):
    task = (f"Click the uppercase letter {goal} in this character grid." if app.kind == "map" else
            f"Click these digit buttons in order: {' '.join(goal)}. Batch all clicks in one desktop call.")
    config = vision_config(False)
    if compact:
        task = task.replace("desktop call", "tap call")
        config["system_instruction"] = (
            "Call tap once immediately. Supply a flat list of x,y centers in order. "
            "Normalize each axis across this image from 0 to 1000. Do not speak.")
        config["tools"][0]["function_declarations"] = [dict(TAP_TOOL, behavior="BLOCKING")]
    async with model_policy.connect(client, "appbench", config) as session:
        started = time.perf_counter()
        image = app.frame()
        view = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1 else image
        jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tobytes()
        await send_prompt(session, jpeg, task)
        record = dict(app=app.kind, target=goal, compact=compact, scale=scale, success=False)
        async for msg in session.receive():
            if not msg.tool_call:
                continue
            calls = msg.tool_call.function_calls
            actions = (calls[0].args or {}).get("actions", [])
            if compact:
                xy = (calls[0].args or {}).get("xy", [])
                try:
                    actions = tap_actions(xy)
                except ValueError:
                    return record
            record.update(actions=actions, decision_ms=round(1000*(time.perf_counter()-started)))
            if len(calls) != 1 or len(actions) != len(goal):
                return record
            try:
                coords = [point(cmd, image.shape, []) for cmd in actions]
                for x, y in coords:
                    app.click(x+app.region[0], y+app.region[1])
            except ValueError:
                record["rejected"] = True
                return record
            limit = time.perf_counter()+.45
            while time.perf_counter() < limit:
                app.check()
                if app.read() == goal:
                    record.update(success=True, verified_ms=round(1000*(time.perf_counter()-started)))
                    break
                await asyncio.sleep(.008)
            record["actual"] = app.read()
            return record
        return record


async def run(args):
    path = (Path(__file__).resolve().parents[1] / "results") / (args.name+".jsonl")
    rng = random.Random(args.seed)
    with launch(args.app) as app:
        if args.probe:
            image = app.frame()
            cv2.imwrite(str(path.with_suffix(".png")), image)
            print(app.region, image.shape, app.read())
            return
        with path.open("x", encoding="utf8") as out:
            async with genai.Client(api_key=gemini_key()).aio as client:
                for i in range(args.count):
                    goal = (str(rng.randrange(10**(args.digits-1), 10**args.digits)) if args.app == "calc"
                            else rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ".replace(app.read(), "")))
                    for compact in ([bool(i%2), not bool(i%2)] if args.paired else [False]):
                        app.reset()
                        try:
                            result = await asyncio.wait_for(attempt(client, app, goal, compact, args.scale), 10)
                        except InterruptedError as exc:
                            print(json.dumps(dict(target=goal, success=False, error=str(exc))), file=out)
                            print("Stopped:", exc)
                            return
                        except TimeoutError:
                            result = dict(target=goal, compact=compact, success=False, error="timeout")
                        print(json.dumps(result), file=out, flush=True)
                        print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("app", choices=["calc", "map"])
    parser.add_argument("name")
    parser.add_argument("--seed", type=int, default=875)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--digits", type=int, choices=range(2, 9), default=3)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--scale", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--probe", action="store_true")
    options = parser.parse_args()
    if options.paired and options.app != "calc":
        parser.error("paired trials require Calculator's clear-entry control")
    asyncio.run(run(options))
