"""Closed-loop timing: new random Calculator display -> Gemini Live -> verified key presses."""
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import argparse
import asyncio
import json
import random
import statistics
from contextlib import AsyncExitStack
from pathlib import Path
from time import perf_counter as clock

import cv2
import numpy as np
import win32gui
from google import genai

import model_policy
from appbench import capture, launch
from sight import TAP_TOOL, point, send_prompt, tap_actions
from slip import gemini_key


def display_box(app):
    r = app.display.CurrentBoundingRectangle
    return r.left, r.top, r.right, r.bottom


def snapshot(app, box):
    app.check()
    frame = capture(app.hwnd)
    ox, oy = win32gui.ClientToScreen(app.hwnd, (0, 0))
    l, t, r, b = box
    digits = frame[t-oy:b-oy, l-ox:r-ox]
    x, y, u, v = app.region
    pad = frame[y-oy:v-oy, x-ox:u-ox]
    if digits.shape[:2] != (b-t, r-l) or pad.shape[:2] != (v-y, u-x) or display_box(app) != box:
        raise InterruptedError("Calculator layout changed")
    image = cv2.resize(digits, (u-x, 80), interpolation=cv2.INTER_AREA)
    app.check()
    return np.vstack([image, pad])


def inject(app, value):
    for n in value:
        key = app.digits[int(n)].CurrentBoundingRectangle
        app.click((key.left+key.right)//2, (key.top+key.bottom)//2)


async def decide(session, view, trial, named):
    frame = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    await send_prompt(session, frame, f"Trial {trial}. Read this new display and tap its digits in reverse.")
    async for message in session.receive():
        if not message.tool_call:
            continue
        calls = message.tool_call.function_calls
        if named:
            if len(calls) != 1 or calls[0].name != "desktop":
                raise ValueError("expected desktop call")
            commands = (calls[0].args or {}).get("actions", [])
            if len(commands) != 2 or any(c not in {f"button {i}" for i in range(10)} for c in commands):
                raise ValueError("only two digit buttons allowed")
            return calls[0], commands
        if len(calls) != 1 or calls[0].name != "tap":
            raise ValueError("unexpected call")
        call = calls[0]
        actions = tap_actions((call.args or {}).get("xy"))
        if len(actions) != 2:
            raise ValueError("expected exactly two taps")
        return call, [point(action, view.shape, []) for action in actions]
    raise ValueError("no decision")


async def trial(app, session, value, number, adaptive, named):
    record = dict(target=value, adaptive=adaptive, named=named, success=False)
    app.reset()
    box = display_box(app)
    baseline = snapshot(app, box)
    inject(app, value)
    start = clock()
    if not adaptive:
        await asyncio.sleep(.08)
    view = snapshot(app, box)
    if adaptive:
        previous = baseline
        record["settled"] = False
        while clock()-start < .15:
            changed = cv2.absdiff(baseline[:80], view[:80]).max(axis=2)
            stable = cv2.absdiff(previous[:80], view[:80]).max(axis=2)
            if (changed > 24).sum() > 40 and (stable > 12).sum() < 6:
                record["settled"] = True
                break
            previous = view
            await asyncio.sleep(.008)
            view = snapshot(app, box)
    record["frame_ms"] = round(1000*(clock()-start), 1)
    if app.read() != value:
        raise InterruptedError("Failed to establish random display")
    try:
        call, coords = await asyncio.wait_for(decide(session, view, number, named), 7)
        record["decision_ms"] = round(1000*(clock()-start))
        record["actions"] = coords
        app.check()
        if app.read() != value:
            raise InterruptedError("Unexpected input before execution")
        if named:
            result = await asyncio.to_thread(app.desk.run, coords)
            if "error" in result:
                raise ValueError(result["error"])
        else:
            for x, y in coords:
                app.click(app.region[0]+x, app.region[1]+y-80)
        limit = clock()+.35
        while clock() < limit:
            app.check()
            actual = app.read()
            if len(actual) >= 4:
                break
            await asyncio.sleep(.005)
        record.update(actual=actual, success=actual == value+value[::-1],
                      elapsed_ms=round(1000*(clock()-start)))
        await session.send_tool_response(function_responses=[dict(
            id=call.id, name=call.name, response={"received": True}, scheduling="SILENT")])
        async with asyncio.timeout(3):
            async for msg in session.receive():
                if msg.tool_call:
                    raise ValueError("extra call")
    except (TimeoutError, ValueError) as exc:
        record.update(success=False, error=str(exc) or "timeout")
    return record


async def run(args):
    config = dict(http_options={"api_version": "v1beta"}, response_modalities=["AUDIO"],
                  tools=[{"function_declarations": [dict(TAP_TOOL, behavior="NON_BLOCKING")]}],
                  system_instruction="Each new image shows a real two-digit display above a keypad. "
                  "Click the second digit then the first digit on the keypad. Never click the display. "
                  "Coordinates are normalized across the entire image, including the display. "
                  "Call tap once per image with exactly four integers, and stop. Never speak.")
    if args.named:
        config["tools"] = [{"function_declarations": [dict(
            name="desktop", behavior="NON_BLOCKING", description="Press named Windows buttons.",
            parameters={"type":"OBJECT","required":["actions"],"properties":{
                "actions":{"type":"ARRAY","items":{"type":"STRING"}}}})]}]
        config["system_instruction"] = (
            "Read the two-digit display at the top, not the keypad labels. "
            "Click the second digit then the first digit using one desktop call. "
            "For example if the display reads 73, return actions ['button 3','button 7']. "
            "Never speak. Stop after one call.")
    if args.low:
        config["media_resolution"] = "MEDIA_RESOLUTION_LOW"
    log = (Path(__file__).resolve().parents[1] / "results") / (args.name+".jsonl")
    rng = random.Random(args.seed)
    values = rng.sample([str(n) for n in range(10, 100) if n%11], args.count)
    results = []
    with log.open("x", encoding="utf8") as out, launch("calc") as app:
        app.desk.allow_ocr = args.named
        async with genai.Client(api_key=gemini_key()).aio as client, AsyncExitStack() as stack:
            def connect():
                return model_policy.connect(client, "reaction", config)
            shared = await stack.enter_async_context(connect()) if args.persistent else None
            started = clock()
            for i, value in enumerate(values):
                for adaptive in ([True] if args.persistent else [bool(i%2), not bool(i%2)]):
                    async with AsyncExitStack() as scope:
                        session = shared or await scope.enter_async_context(connect())
                        result = await trial(app, session, value, len(results)+1, adaptive, args.named)
                    result.update(persistent=args.persistent, low=args.low, wall_ms=round((clock()-started)*1000))
                    results.append(result)
                    print(json.dumps(result), file=out, flush=True)
                    print(result, flush=True)
                    if shared and "error" in result:
                        return
    for mode in (False, True):
        rows = [r for r in results if r["adaptive"] == mode]
        if not rows:
            continue
        times = [r["elapsed_ms"] for r in rows if r["success"]]
        print(mode, len(times), "/", len(rows), "median frame", statistics.median(r["frame_ms"] for r in rows),
              "median verified", statistics.median(times) if times else "-")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--seed", type=int, default=284)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--named", action="store_true")
    parser.add_argument("--persistent", action="store_true", help="One adaptive run in a shared session")
    parser.add_argument("--low", action="store_true", help="Test low media resolution in Gemini Live")
    asyncio.run(run(parser.parse_args()))
