"""Synthetic visual decisions scored on a private message-only HWND, never on user apps."""
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import argparse
import asyncio
import hashlib
import json
import math
import random
import statistics
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import win32api
import win32con
import win32gui
from google import genai
from PIL import Image, ImageDraw, ImageFont

import model_policy
from sight import crop, marked, point, send_prompt, vision_config
from slip import gemini_key


DEV = ("signal", "lookup", "order", "inventory")
HELD = ("calendar", "connections", "typography", "dispatch")
DENSE = ("patchbay", "tickets", "matrix", "samples")
NAMES = "Quartz Hazel Coral Mint Iris Birch Maple Oak Willow Pine Reed Cedar".split()
COLORS = {"red": "#f1494e", "green": "#19c278", "blue": "#378dfd", "orange": "#ff9422"}


def dense_scene(family, rng):
    # Small controls with irregular spacing on a full ultrawide canvas.
    image = Image.new("RGB", (3440, 1440), "#151b28")
    draw = ImageDraw.Draw(image)
    x0, y0 = rng.randint(100, 2140), rng.randint(85, 660)
    draw.rounded_rectangle((x0-48, y0-60, x0+1130, y0+658), 22, "#263447")
    font = ImageFont.truetype("consolab.ttf", 25)
    boxes = []
    codes = rng.sample(range(101, 999), 48)
    target = rng.randrange(48)
    for i in range(48):
        x = x0 + (i%8)*138 + rng.randint(-7, 7)
        y = y0 + (i//8)*108 + rng.randint(-9, 9)
        rect = (x, y, x+102, y+61)
        boxes.append(rect)
        draw.rounded_rectangle(rect, 7, "#536781")
        if family == "patchbay":
            color = "#41ff98" if i == target else "#ff9758"
            draw.ellipse((x+40,y+20,x+62,y+42), fill=color)
            task = "Click the button with the green light."
        elif family == "tickets":
            draw.text((x+48, y+32), str(codes[i]), "#ffffff", font, anchor="mm")
            task = f"Click ticket {codes[target]}."
        elif family == "matrix":
            if i % 8 == 0:
                draw.text((x0-27, y+30), str(i//8+1), "#ffffff", font, anchor="mm")
            if i < 8:
                draw.text((x+50, y0-29), chr(65+i), "#ffffff", font, anchor="mm")
            task = f"Click the intersection at column {chr(65+target%8)}, row {target//8+1}."
        else:
            draw.text((x+48, y+32), "X" if i == target else "O", "#ffffff", font, anchor="mm")
            task = "Click the X among the O symbols."
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR), task, boxes, [target]


def scene(family, seed):
    """Return only pixels and instruction to the agent; keep hit regions in the judge."""
    rng = random.Random(f"{family}/{seed}")
    if family in DENSE:
        return dense_scene(family, rng)
    cols, rows = {
        "signal": (4, 3), "lookup": (2, 5), "order": (3, 3), "inventory": (1, 7),
        "calendar": (5, 3), "connections": (2, 4), "typography": (4, 2), "dispatch": (3, 4)
    }[family]
    n = cols*rows
    width, height = rng.randrange(1050, 1420), rng.randrange(690, 840)
    dark = rng.choice([True, False])
    bg, card, ink = ("#151b28", "#37455f", "#ffffff") if dark else ("#c5cfde", "#ffffff", "#101927")
    image = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(image)
    def text(x, y, label, size=26, bold=False):
        font = ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
        draw.text((x, y), label, ink, font, anchor="mm")

    text(width//2, 44, family.upper(), 26, True)
    gap = rng.randint(10, 21)
    left, top = rng.randint(18, 78), rng.randint(90, 123)
    dx, dy = (width-2*left+gap)//cols, (height-top-25)//rows
    boxes = []
    names = rng.sample(NAMES, min(n, len(NAMES)))
    answer = rng.sample(range(n), 2 if family in ("order", "dispatch") else 1)
    j = answer[0]
    values = rng.sample(range(10, 96), n)
    if family == "signal":
        task = "Click the tile showing a green circle."
    elif family == "lookup":
        task = f"Click the folder named {names[j]}."
    elif family == "order":
        task = f"Click {names[j]} then {names[answer[1]]}, in that order."
    elif family == "inventory":
        j = values.index(min(values))
        answer = [j]
        task = "Click the row with the fewest units remaining."
    elif family == "calendar":
        weekdays = "Mon Tue Wed Thu Fri".split()
        task = f"Click the {weekdays[j%5]} appointment at {9+j//5}:00."
        for i, day in enumerate(weekdays):
            text(left+i*dx+(dx-gap)//2, top-24, day, 22)
    elif family == "connections":
        cities = rng.sample("Lima Riga Rome Oslo Tokyo Quito Paris Cairo".split(), n)
        task = f"Select the route going TO {cities[j]}, not the route starting there."
    elif family == "typography":
        task = "Choose the one card with bold text."
    else:
        task = f"Select the parcel numbered {values[j]} and then parcel {values[answer[1]]}."
    for i in range(n):
        x, y = left+(i%cols)*dx, top+(i//cols)*dy
        r, b = x+dx-gap, y+dy-gap
        boxes.append((x, y, r, b))
        draw.rounded_rectangle((x, y, r, b), radius=rng.randint(5, 13), fill=card)
        cx, cy = (x+r)//2, (y+b)//2
        if family == "signal":
            color = "green" if i == j else rng.choice(["blue", "red", "orange"])
            draw.ellipse((cx-26, cy-26, cx+26, cy+26), fill=COLORS[color])
        elif family in ("lookup", "order"):
            text(cx, cy, names[i], 27)
        elif family == "inventory":
            text(x+125, cy, names[i], 22)
            text(r-185, cy, f"{values[i]} units", 23, True)
        elif family == "calendar":
            text(cx, cy, f"{9+i//5}:00", 25)
        elif family == "connections":
            text(cx, cy, f"{cities[i-1]}   to   {cities[i]}", 27)
        elif family == "typography":
            text(cx, cy, "Sample", 31, i == j)
        else:
            text(cx, cy, f"Parcel {values[i]}", 26)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR), task, boxes, answer


class Receiver:
    def __init__(self):
        self.events = []
        cls = win32gui.WNDCLASS()
        cls.lpszClassName = "SlipstreamVisionArena"
        cls.hInstance = win32api.GetModuleHandle(None)
        cls.lpfnWndProc = self.proc
        win32gui.RegisterClass(cls)
        self.hwnd = win32gui.CreateWindow(cls.lpszClassName, "", 0, 0, 0, 0, 0, -3, 0, cls.hInstance, None)

    def proc(self, hwnd, msg, wp, lp):
        if msg == win32con.WM_LBUTTONUP:
            self.events.append((lp & 65535, (lp >> 16) & 65535))
        return win32gui.DefWindowProc(hwnd, msg, wp, lp)

    def click(self, xy):
        packed = win32api.MAKELONG(*xy)
        win32gui.PostMessage(self.hwnd, win32con.WM_LBUTTONDOWN, 1, packed)
        win32gui.PostMessage(self.hwnd, win32con.WM_LBUTTONUP, 0, packed)
        win32gui.PumpWaitingMessages()


async def trial(client, receiver, family, seed, mode, lead):
    image, task, truth, expected = scene(family, seed)
    config = vision_config(mode == "marks")
    receiver.events.clear()
    record = dict(family=family, seed=seed, mode=mode, lead=lead, task=task, expected=expected,
                  image_hash=hashlib.sha256(image.tobytes()).hexdigest()[:16], success=False)
    start = perf_counter()
    async with model_policy.connect(client, "arena", config) as session:
        presented = perf_counter()
        source, (ox, oy) = crop(image) if mode == "crop" else (image, (0, 0))
        view, boxes = marked(source) if mode == "marks" else (source, [])
        record["detected"] = len(boxes)
        frame = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        await send_prompt(session, frame, task, lead)
        async for msg in session.receive():
            if not msg.tool_call:
                continue
            responses = []
            for call in msg.tool_call.function_calls:
                actions = (call.args or {}).get("actions", [])
                record.setdefault("actions", []).extend(actions)
                try:
                    if not 1 <= len(actions) <= 8 or call.name != "desktop":
                        raise ValueError("invalid action")
                    for action in actions:
                        x, y = point(action, source.shape, boxes)
                        receiver.click((x+ox, y+oy))
                        record.setdefault("first_ms", round(1000*(perf_counter()-presented), 1))
                        record["last_ms"] = round(1000*(perf_counter()-presented), 1)
                except (ValueError, TypeError, AttributeError) as exc:
                    record["error"] = str(exc)
                responses.append(dict(id=call.id, name=call.name, response={"received": len(receiver.events)}))
            await session.send_tool_response(function_responses=responses)
            break
    selected = [next((i for i, (l,t,r,b) in enumerate(truth) if l <= x <= r and t <= y <= b), -1)
                for x, y in receiver.events]
    record.update(selected=selected, success=selected == expected and "error" not in record,
                  total_ms=round(1000*(perf_counter()-start), 1))
    return record


def report(records):
    for mode in sorted({r["mode"] for r in records}):
        group = [r for r in records if r["mode"] == mode]
        times = sorted(r["first_ms"] for r in group if r["success"])
        print(f"{mode}: {len(times)}/{len(group)} exact, "
              f"{sum(bool(r.get('selected')) and not r['success'] for r in group)} wrong sequences")
        if times:
            print(f"successful first click p50={statistics.median(times):.1f} "
                  f"p95={times[math.ceil(.95*len(times))-1]:.1f} ms")


async def run(args):
    families = DENSE if args.dense else HELD if args.held else DEV
    modes = {"both": ["raw", "marks"], "paired": ["raw", "crop"]}.get(args.mode, [args.mode])
    receiver = Receiver()
    records = []
    path = (Path(__file__).resolve().parents[1] / "results") / (args.name + ".jsonl")
    path.parent.mkdir(exist_ok=True)
    with path.open("x", encoding="utf8") as out:
        async with genai.Client(api_key=gemini_key()).aio as client:
            for round_id in range(args.rounds):
                seed = args.seed + round_id
                for i, family in enumerate(families):
                    for mode in modes[::1 if (i+round_id)%2 == 0 else -1]:
                        try:
                            result = await asyncio.wait_for(trial(client, receiver, family, seed, mode, args.lead), 10)
                        except TimeoutError:
                            result = dict(mode=mode, seed=seed, family=family, success=False, error="timeout")
                        records.append(result)
                        print(json.dumps(result), file=out, flush=True)
                        print(seed, family, mode, result["success"], result.get("actions"),
                              result.get("selected"), result.get("expected"), result.get("first_ms"), flush=True)
    report(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=701)
    parser.add_argument("--mode", choices=["raw", "marks", "both", "crop", "paired"], default="both")
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--held", action="store_true")
    split.add_argument("--dense", action="store_true")
    parser.add_argument("--lead", type=float, help="Split video/text transport with this delay in seconds")
    asyncio.run(run(parser.parse_args()))
