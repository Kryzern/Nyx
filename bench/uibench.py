"""Score real WM_LBUTTONUP receipts on randomized synthetic desktop interfaces."""
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import argparse
import asyncio
import ctypes
import io
import random
import statistics
import time
from functools import lru_cache

import win32api as api
import win32con as vk
import win32gui as gui
from PIL import Image, ImageDraw, ImageFont, ImageWin

import model_policy
import slip
from desktop import Desktop, activate, parse
from sight import send_prompt


CASES = [
    ("Display preferences", "Advanced display", ["Advanced display options", "Display orientation",
        "Color profile", "Display resolution", "Night light", "Graphics", "Multiple displays"]),
    ("Project folders", "Project Atlas", ["Atlas archive", "Project Atlas backup", "Project Orion",
        "Personal", "Shared files", "Project Alpine", "Media library"]),
    ("Sound mixer", "Studio speakers", ["Studio speakers test", "Bluetooth headset",
        "Monitor audio", "Studio headphones", "Audio interface", "Built in output", "Line out"]),
    ("Export presets", "Print proof", ["Print proof copy", "Print preview", "Web preview",
        "Original size", "Draft export", "High quality", "Small file"]),
]
WORDS = "Amber Alpine Cobalt Copper Falcon Forest Harbor Indigo Maple Marble Ocean Pebble Raven Silver Violet Willow".split()


@lru_cache(None)
def font(size):
    return ImageFont.truetype("segoeui.ttf", size)


class Scene:
    def __init__(self, rng, index, monitor):
        kind = index % len(CASES)
        self.title, self.label, others = CASES[kind]
        self.answer = rng.choice(WORDS)
        self.width = rng.randrange(840, min(1180, monitor["width"]-20))
        self.height = rng.randrange(580, min(790, monitor["height"]-20))
        self.left = rng.randrange(10, monitor["width"]-self.width)
        self.top = rng.randrange(10, monitor["height"]-self.height)
        dark = rng.choice([True, False])
        bg, surface, text, accent = (("#181a21", "#2a2e38", "#f4f6fa", "#61d7cc") if dark else
                                     ("#e6eaf2", "#ffffff", "#192434", "#006c69"))
        self.image = Image.new("RGB", (self.width, self.height), bg)
        draw = ImageDraw.Draw(self.image)
        draw.text((26, 19), self.title, text, font(25))
        labels = [self.label, *others]
        rng.shuffle(labels)
        size = rng.choice([13, 15, 17, 19])
        self.boxes = {}
        if kind == 0:
            for i, nav in enumerate(["Home", "System", "Network", "Personalization", "Apps", "Privacy"]):
                draw.text((27, 100 + i*44), nav, text, font(16))
        for i, label in enumerate(labels):
            if kind in (0, 2):
                x = 218 if kind == 0 else 22
                h = (self.height-112)//8
                y = 76+i*h
                w = self.width-x-24
                h -= 5
            else:
                w = (self.width-62)//2
                h = (self.height-110)//4
                x, y = 24+(i%2)*(w+14), 78+(i//2)*h
                h -= 12
            box = x, y, x+w, y+h
            self.boxes[label] = box
            draw.rounded_rectangle(box, radius=7, fill=surface)
            mid = y+h//2
            if kind == 2:
                draw.ellipse((x+20, mid-6, x+32, mid+6), outline=accent, width=2)
            elif kind == 1:
                draw.rounded_rectangle((x+15, mid-9, x+37, mid+9), 3, fill="#e2ae45")
            else:
                draw.line([(x+w-28,mid-6),(x+w-22,mid),(x+w-28,mid+6)], fill=accent, width=2)
            draw.text((x+50, mid), label, text, font(size), anchor="lm")
        self.details = Image.new("RGB", self.image.size, bg)
        info = ImageDraw.Draw(self.details)
        info.text((40, 35), self.label, text, font(25))
        info.text((40, 104), "Status: " + self.answer, accent, font(38))

    def jpeg(self, details, monitor):
        # Construct the entire video frame from synthetic pixels, never the desktop.
        canvas = Image.new("RGB", (monitor["width"], monitor["height"]), "#383f50")
        canvas.paste(self.details if details else self.image, (self.left, self.top))
        buf = io.BytesIO()
        canvas.save(buf, "JPEG", quality=88)
        return buf.getvalue()


class Harness:
    def __init__(self):
        self.desk = Desktop(True)
        self.old = gui.GetForegroundWindow()
        self.receipts = []
        cls = gui.WNDCLASS()
        cls.lpszClassName = "SlipstreamUIBench"
        cls.hInstance = api.GetModuleHandle(None)
        cls.lpfnWndProc = self.proc
        gui.RegisterClass(cls)
        self.hwnd = gui.CreateWindow(cls.lpszClassName, "Slipstream UI test", vk.WS_POPUP | vk.WS_VISIBLE,
                                     100, 100, 300, 200, 0, 0, cls.hInstance, None)
        activate(self.hwnd)
        self.desk.focused = self.hwnd

    def proc(self, hwnd, msg, wp, lp):
        if msg == vk.WM_LBUTTONUP:
            self.receipts.append((lp & 65535, (lp >> 16) & 65535))
        return gui.DefWindowProc(hwnd, msg, wp, lp)

    def check(self):
        gui.PumpWaitingMessages()
        if gui.GetForegroundWindow() != self.hwnd or api.GetAsyncKeyState(vk.VK_F12) & 0x8000:
            raise SystemExit("Stopped: lost benchmark focus or F12")

    async def pump(self):
        # WindowFromPoint can synchronously request hit testing on the GUI thread.
        while True:
            gui.PumpWaitingMessages()
            await asyncio.sleep(.002)

    def show(self, scene, details=False):
        self.check()
        self.receipts.clear()
        gui.SetWindowPos(self.hwnd, 0, scene.left, scene.top, scene.width, scene.height, vk.SWP_NOACTIVATE)
        self.check()
        dc = gui.GetDC(self.hwnd)
        try:
            ImageWin.Dib(scene.details if details else scene.image).draw(dc, (0, 0, scene.width, scene.height))
            ctypes.windll.gdi32.GdiFlush()
            ctypes.windll.dwmapi.DwmFlush()
        finally:
            gui.ReleaseDC(self.hwnd, dc)

    async def action(self, scene, cmd):
        self.check()
        op, _ = parse(cmd)
        if op not in ("clicktext", "clicktext-left", "click", "clickpx", "clickwin", "double", "pick", "inspect", "snap"):
            raise ValueError("Only visual targeting allowed")
        result = await asyncio.to_thread(self.desk.run, [cmd])
        self.check()
        if not self.receipts:
            return "rejected", result
        x, y = self.receipts[-1]
        l, t, r, b = scene.boxes[scene.label]
        hit = len(self.receipts) == (2 if op == "double" else 1) and l <= x <= r and t <= y <= b
        return "hit" if hit else "miss", result

    def close(self):
        if gui.IsWindow(self.hwnd):
            restore = gui.GetForegroundWindow() == self.hwnd
            gui.DestroyWindow(self.hwnd)
            if restore and self.old and gui.IsWindow(self.old):
                activate(self.old)


async def model_trial(client, ui, scene):
    task = (f"In the foreground {scene.title} app, open the item named exactly '{scene.label}', "
            "then tell me its Status in one word.")
    async with model_policy.connect(client, "uibench", slip.CONFIG) as session:
        async def video(details):
            await session.send_realtime_input(video={"mime_type": "image/jpeg",
                "data": scene.jpeg(details, ui.desk.monitor)})

        start = time.perf_counter()
        await send_prompt(session, scene.jpeg(False, ui.desk.monitor), task)
        state, transcript, click_ms, calls = "no click", "", None, 0
        while calls < 6:
            used_tool = False
            async for msg in session.receive():
                if msg.server_content and msg.server_content.output_transcription:
                    transcript += msg.server_content.output_transcription.text or ""
                if not msg.tool_call:
                    continue
                used_tool = True
                responses = []
                for call in msg.tool_call.function_calls:
                    calls += 1
                    actions = (call.args or {}).get("actions", [])
                    print(" ", actions, flush=True)
                    response = {}
                    for cmd in actions[:8]:
                        if cmd == "inspect":
                            ui.check()
                            result = await asyncio.to_thread(ui.desk.run, ["inspect"])
                            allowed = set(scene.boxes) | {scene.title, "Status: " + scene.answer}
                            response["rows"] = [row for row in result.get("rows", []) if row[-1] in allowed]
                            continue
                        if state == "hit":
                            response["error"] = "Already navigated. Inspect the current window."
                            break
                        try:
                            state, result = await ui.action(scene, cmd)
                        except (ValueError, TypeError):
                            response["error"] = "Only visual targeting allowed"
                            break
                        if state == "rejected":
                            response["error"] = "No matching target. Use inspect or clicktext."
                            break
                        if state == "miss":
                            return state, None, False
                        if state == "hit":
                            click_ms = 1000*(time.perf_counter()-start)
                            transcript = ""
                            ui.show(scene, True)
                            await asyncio.sleep(max(0, 1.05-click_ms/1000))
                            await video(True)
                            response = {"dispatched": 1, "fresh_frame": True}
                    responses.append(dict(name=call.name, id=call.id, response=response))
                await session.send_tool_response(function_responses=responses)
            if not used_tool or (state == "hit" and scene.answer.casefold() in transcript.casefold()):
                break
        print("  response:", transcript[:150], flush=True)
        words = {word.strip(".,!?:;").casefold() for word in transcript.split()}
        return state, click_ms, state == "hit" and scene.answer.casefold() in words


async def run(args):
    rng = random.Random(args.seed)
    ui = Harness()
    pump = asyncio.create_task(ui.pump())
    client = None
    times = []
    complete = []
    hits = misses = reads = 0
    try:
        if args.live:
            from google import genai
            client = genai.Client(api_key=slip.gemini_key()).aio
        for i in range(args.count):
            scene = Scene(rng, i, ui.desk.monitor)
            ui.show(scene)
            if args.live:
                started = time.perf_counter()
                try:
                    state, ms, read = await asyncio.wait_for(model_trial(client, ui, scene), 18)
                except TimeoutError:
                    state, ms, read = "timeout", None, False
                if read:
                    complete.append(1000*(time.perf_counter()-started))
            else:
                start = time.perf_counter()
                state, result = await ui.action(scene, "clicktext " + scene.label)
                ms = 1000*(time.perf_counter()-start)
                read = False
                if state == "hit":
                    ui.show(scene, True)
                    rows = (await asyncio.to_thread(ui.desk.run, ["inspect"])).get("rows", [])
                    read = any(scene.answer in row[-1] for row in rows)
                else:
                    print(result.get("error", "wrong row"))
            if state == "hit":
                times.append(ms)
                hits += 1
            misses += state == "miss"
            reads += read
            if args.live or not read:
                print(i, scene.title, state, round(ms or 0), "ms", "read", read, flush=True)
    finally:
        pump.cancel()
        ui.close()
        if client:
            await client.aclose()
    print(f"seed={args.seed} live={args.live} hits={hits}/{args.count} wrong={misses} status={reads}/{args.count}")
    if times:
        print(f"hit latency p50={statistics.median(times):.1f} p95={sorted(times)[int(.95*len(times))]:.1f} ms")
    if complete:
        print(f"successful end-to-end including connection p50={statistics.median(complete):.1f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=83)
    parser.add_argument("--live", action="store_true")
    asyncio.run(run(parser.parse_args()))
