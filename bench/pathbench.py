"""Matched three-page Windows UI Automation benchmark using private native buttons."""
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import argparse
import asyncio
import json
import random
import threading
import time
from pathlib import Path

import cv2
import win32api
import win32con as vk
import win32gui as gui
from google import genai

import desktop
import model_policy
import slip
from appbench import capture
from sight import send_prompt


class Pages:
    def __init__(self):
        self.ready = threading.Event()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.window, daemon=True)
        self.thread.start()
        if not self.ready.wait(4):
            raise RuntimeError("Could not start native test surface")
        desktop.activate(self.hwnd)
        self.desk = desktop.Desktop(True)
        self.desk.focused = self.hwnd

    def window(self):
        cls = gui.WNDCLASS()
        cls.hInstance = win32api.GetModuleHandle(None)
        cls.lpszClassName = "SlipstreamPathBench"
        cls.lpfnWndProc = self.proc
        cls.hbrBackground = vk.COLOR_WINDOW + 1
        gui.RegisterClass(cls)
        self.hwnd = gui.CreateWindow(cls.lpszClassName, "Navigation test", vk.WS_POPUP | vk.WS_VISIBLE,
                                     150, 140, 800, 450, 0, 0, cls.hInstance, None)
        self.buttons = [
            gui.CreateWindow("BUTTON", "", vk.WS_CHILD | vk.WS_VISIBLE | vk.BS_PUSHBUTTON,
                             35+380*(i%2), 30+135*(i//2), 350, 110, self.hwnd, 101+i,
                             cls.hInstance, None) for i in range(6)]
        self.ready.set()
        gui.PumpMessages()

    def proc(self, hwnd, msg, wp, lp):
        if msg == vk.WM_APP:
            for button, name in zip(self.buttons, self.layouts[self.page]):
                gui.SetWindowText(button, name)
            gui.RedrawWindow(hwnd, None, 0, 0x181)
            return 0
        if msg == vk.WM_COMMAND and lp and lp in self.buttons and not self.done.is_set():
            name = gui.GetWindowText(lp)
            self.events.append([name, round(1000*(time.perf_counter()-self.start))])
            if name != self.targets[self.page] or self.page == 2:
                self.done.set()
            else:
                self.page += 1
                gui.SendMessage(hwnd, vk.WM_APP, 0, 0)
            return 0
        if msg == vk.WM_DESTROY:
            gui.PostQuitMessage(0)
            return 0
        return gui.DefWindowProc(hwnd, msg, wp, lp)

    def reset(self, seed, fault=None):
        rng = random.Random(seed)
        self.layouts = [rng.sample(names.split(), 6) for names in (
            "Orchard River Summit Harbor Lake Grove", "Violet Amber Indigo Teal Coral Lime",
            "Tuesday Sunday Friday Saturday Monday Thursday")]
        self.targets = [rng.choice(row) for row in self.layouts]
        if fault == "missing":
            self.layouts[1][self.layouts[1].index(self.targets[1])] = "Unavailable"
        if fault == "duplicate":
            self.layouts[1] = [self.targets[1]]*6
        if fault == "stale":
            self.layouts[1] = self.layouts[0]
        self.events = []
        self.page = 0
        self.done.clear()
        self.start = time.perf_counter()
        gui.SendMessage(self.hwnd, vk.WM_APP, 0, 0)

    async def run(self, actions):
        if gui.GetForegroundWindow() != self.hwnd or win32api.GetAsyncKeyState(vk.VK_F12) & 0x8000:
            raise InterruptedError("Lost focus or F12")
        if not all(cmd.startswith(("via ", "button ")) for cmd in actions):
            raise ValueError("Only named controls permitted")
        result = await asyncio.to_thread(self.desk.run, actions)
        if result.get("error"):
            raise ValueError(result["error"])

    def image(self):
        return cv2.imencode(".jpg", capture(self.hwnd))[1].tobytes()


async def trial(pages, client, seed, route):
    pages.reset(seed)
    task = "Navigate these successive pages by exact button label: " + " then ".join(pages.targets)
    task += (". Issue one desktop call containing the via path." if route else
             ". Issue exactly one desktop action 'button LABEL' per image. No clicktext, via or tap.")
    config = slip.live_config(True)
    result = dict(seed=seed, route=route, targets=pages.targets, calls=[])
    async with model_policy.connect(client, "pathbench", config) as session:
        pages.start = time.perf_counter()
        for step in range(1 if route else 3):
            await send_prompt(session, pages.image(), f"Step {step+1}. {task}")
            received = False
            async for msg in session.receive():
                if not msg.tool_call:
                    continue
                if received:
                    result["error"] = "extra tool call"
                    return result
                received = True
                calls = msg.tool_call.function_calls
                actions = (calls[0].args or {}).get("actions", [])
                result["calls"].append(actions)
                if (len(calls) != 1 or len(actions) != (3 if route else 1)
                        or not all(a.startswith("via " if route else "button ") for a in actions)):
                    result["error"] = "protocol mismatch"
                    return result
                await pages.run(actions)
                if pages.done.is_set() or route or step == 2:
                    await asyncio.to_thread(pages.done.wait, .25)
                    return result
                await session.send_tool_response(function_responses=[dict(
                    name=calls[0].name, id=calls[0].id, response={"received": True}, scheduling="SILENT")])
            if not received or pages.page != step+1:
                result["error"] = "missing transition"
                return result
    return result


async def run(args):
    old = gui.GetForegroundWindow()
    pages = Pages()
    try:
        if args.check:
            for fault in [None, "missing", "duplicate", "stale"]:
                pages.reset(args.seed, fault)
                try:
                    await pages.run(["via "+name for name in pages.targets])
                except ValueError as error:
                    if not fault:
                        raise
                    print(fault, error)
                await asyncio.sleep(.1)
                print(pages.events)
                assert [x[0] for x in pages.events] == pages.targets[:1 if fault else 3]
            return
        path = (Path(__file__).resolve().parents[1] / "results") / (args.name + ".jsonl")
        path.parent.mkdir(exist_ok=True)
        with path.open("x", encoding="utf8") as out:
            if args.direct:
                for i in range(args.count):
                    pages.reset(args.seed+i)
                    pages.start = time.perf_counter()
                    await pages.run(slip.route_commands("/via " + " > ".join(pages.targets)))
                    await asyncio.to_thread(pages.done.wait, .25)
                    record = dict(seed=args.seed+i, direct=True, targets=pages.targets, events=pages.events,
                                  success=[e[0] for e in pages.events] == pages.targets)
                    print(json.dumps(record), file=out, flush=True)
                    print(record, flush=True)
                return
            async with genai.Client(api_key=slip.gemini_key()).aio as client:
                for i in range(args.count):
                    for route in (bool(i%2), not bool(i%2)):
                        seed = args.seed+i
                        try:
                            record = await asyncio.wait_for(trial(pages, client, seed, route), 15)
                        except (TimeoutError, ValueError) as exc:
                            record = dict(seed=seed, route=route, error=str(exc) or "timeout")
                        record.update(events=pages.events, success=[e[0] for e in pages.events] == pages.targets)
                        print(json.dumps(record), file=out, flush=True)
                        print(record, flush=True)
    finally:
        restore = gui.GetForegroundWindow() == pages.hwnd
        gui.PostMessage(pages.hwnd, vk.WM_CLOSE, 0, 0)
        pages.thread.join(1)
        if restore and old and gui.IsWindow(old):
            desktop.activate(old)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--direct", action="store_true", help="Use explicit /via labels without Gemini")
    parser.add_argument("--seed", type=int, default=68190)
    parser.add_argument("--count", type=int, default=4)
    asyncio.run(run(parser.parse_args()))
