"""Vision-only merge decisions. Sends generated boards, never desktop frames or input."""
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import argparse
import asyncio
import copy
import io
import json
import random
import statistics
from contextlib import AsyncExitStack
from time import perf_counter

import cv2
import numpy as np
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont

import model_policy
from sight import send_prompt
from slip import gemini_key


ARROWS = ("left", "right", "up", "down")
CONFIG = {
    "http_options": {"api_version": "v1beta"},
    "response_modalities": ["AUDIO"],
    "system_instruction": (
        "You control a 4 by 4 number merge puzzle using arrow keys. Each trial is a new "
        "image. Slide all tiles toward one edge; gaps close, equal neighbors in that "
        "direction merge once, scoring the sum of the merged tiles. Choose a move that "
        "changes the board and maximizes the IMMEDIATE points. Compare horizontal and "
        "vertical pairs, ignoring blank cells. On ties prefer down then left then right "
        "then up. Use ONLY the latest image. Call arrow exactly once with the requested "
        "trial number, then stop. Do not speak or explain."
    ),
    "tools": [{"function_declarations": [{
        "name": "arrow", "behavior": "BLOCKING", "description": "Press one arrow for this trial.",
        "parameters": {"type": "OBJECT", "required": ["trial", "direction"], "properties": {
            "trial": {"type": "INTEGER"},
            "direction": {"type": "STRING", "enum": list(ARROWS)}
        }}
    }]}]
}


def reader_config():
    config = copy.deepcopy(CONFIG)
    config["system_instruction"] = (
        "Read the newest 4x4 number grid. Call read_grid exactly once per trial. "
        "Report all 16 numbers in row-major order, left to right then top to bottom. "
        "Use zero for every blank. Ignore the VECTOR header. Never speak."
    )
    tool = config["tools"][0]["function_declarations"][0]
    tool.update(name="read_grid", description="Report trial number and 16 cells.",
                parameters={"type": "OBJECT", "required": ["trial", "cells"], "properties": {
                    "trial": {"type": "INTEGER"},
                    "cells": {"type": "ARRAY", "items": {"type": "INTEGER"}}
                }})
    return config


def compare_config(trace=False):
    config = copy.deepcopy(CONFIG)
    config["system_instruction"] += (
        " First compute horizontal: scan each row separately, remove empty spaces, "
        "list each adjacent equal pair only once, sum the resulting merged values. "
        "Then compute vertical the same way down each column. Report both totals "
        "as horizontal and vertical, then select the direction on the higher axis. "
        "If both zero choose an arrow that actually moves tiles.")
    params = config["tools"][0]["function_declarations"][0]["parameters"]
    params["properties"] = {"trial": {"type": "INTEGER"}, "horizontal": {"type": "INTEGER"},
                            "vertical": {"type": "INTEGER"}, "direction": params["properties"]["direction"]}
    if trace:
        config["system_instruction"] += (
            " Before calculating, transcribe the latest image as four short row strings. "
            "For each row use comma-separated numbers, with 0 for blanks. Identify the largest "
            "matching tiles first. Look carefully for vertical pairs across empty cells.")
        params["properties"] = {"rows": {"type": "ARRAY", "items": {"type": "STRING"}},
                                **params["properties"]}
    params["required"] = list(params["properties"])
    return config


def greedy(observed):
    return max(("down", "left", "right", "up"),
               key=lambda k: (move(observed, k)[1], move(observed, k)[0] != observed))


def move(board, direction):
    output = [0] * 16
    score = 0
    for lane in range(4):
        indices = [lane*4+i if direction in ("left", "right") else i*4+lane for i in range(4)]
        if direction in ("right", "down"):
            indices.reverse()
        values = [board[i] for i in indices if board[i]]
        for pos in indices:
            if not values:
                break
            value = values.pop(0)
            if values and values[0] == value:
                value += values.pop(0)
                score += value
            output[pos] = value
    return tuple(output), score


def spawn(board, rng):
    result = list(board)
    empty = [i for i, v in enumerate(board) if not v]
    if empty:
        result[rng.choice(empty)] = 2 if rng.random() < .9 else 4
    return tuple(result)


def challenges(count, rng):
    # Opposite directions score equally. Balance the winning axis, reject ties.
    axes = [i % 2 for i in range(count)]
    rng.shuffle(axes)
    for axis in axes:
        while True:
            board = tuple(rng.choice([0, 0, 0, 2, 4, 8, 16, 32, 64]) for _ in range(16))
            horizontal = move(board, "left")[1]
            vertical = move(board, "up")[1]
            if horizontal != vertical and int(vertical > horizontal) == axis:
                yield board
                break


def render(board, trial):
    image = Image.new("RGB", (640, 700), "#101b29")
    draw = ImageDraw.Draw(image)
    draw.text((30, 16), f"VECTOR   /   {trial:03}", "#94f6dc", ImageFont.truetype("consola.ttf", 30))
    font = ImageFont.truetype("consolab.ttf", 52)
    for i, value in enumerate(board):
        x, y = 24 + i%4*150, 82 + i//4*150
        draw.rounded_rectangle((x, y, x+141, y+141), radius=12,
                               fill="#25435b" if value else "#182736", outline="#48657a", width=2)
        if value:
            draw.text((x+71, y+68), str(value), "#f9faf3", font, anchor="mm")
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=94)
    return buf.getvalue()


class GlyphReader:
    """Calibrated to this fixture's font and grid. No trained weights or hidden state."""
    def __init__(self):
        self.values = np.array([0] + [2**i for i in range(1, 16)])
        self.samples = self.cells(render(self.values, 0))

    @staticmethod
    def cells(frame):
        pixels = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_GRAYSCALE)
        roi = pixels[82:682, 24:624].reshape(4, 150, 4, 150)
        return (roi[:, 38:104, :, :142].transpose(0, 2, 1, 3).reshape(16, -1) > 165).astype(np.float32)

    def read(self, frame):
        cells = self.cells(frame)
        distances = cells.sum(1)[:, None] + self.samples.sum(1) - 2 * cells @ self.samples.T
        if distances.min(1).max() > 100:
            raise ValueError("Unknown glyph: re-calibrate")
        return tuple(map(int, self.values[distances.argmin(1)]))


def reflex(args):
    rng = random.Random(args.seed)
    boards = challenges(args.count, rng)
    board = spawn(spawn((0,)*16, rng), rng) if args.play else None
    reader = GlyphReader()
    times = []
    correct = points = optimal = 0
    start = perf_counter()
    for number in range(1, args.count+1):
        if not args.play:
            board = next(boards)
        if not any(move(board, k)[0] != board for k in ARROWS):
            break
        frame = render(board, number)
        before = perf_counter()
        observed = reader.read(frame)
        direction = greedy(observed)
        times.append((perf_counter()-before)*1000)
        correct += sum(a == b for a, b in zip(board, observed))
        new, score = move(board, direction)
        points += score
        optimal += new != board and score == max(move(board, k)[1] for k in ARROWS)
        if args.play and new != board:
            board = spawn(new, rng)
    elapsed = perf_counter()-start
    print(json.dumps(dict(mode="calibrated", seed=args.seed, completed=len(times),
          correct_cells=correct, optimal=optimal, points=points, peak_tile=max(board) if args.play else None,
          p50_ms=round(statistics.median(times), 3), p95_ms=round(sorted(times)[int(.95*len(times))], 3),
          trials_per_second_including_render=round(len(times)/elapsed, 2))))


async def ask(session, frame, number, reader, lead, silent):
    started = perf_counter()
    task = "read all 16 cells" if reader else "choose the highest-scoring arrow"
    await send_prompt(session, frame, f"Trial {number}: {task} now.", lead)
    direction, latency, observed = None, None, None
    async for message in session.receive():
        if not message.tool_call:
            continue
        replies = []
        for call in message.tool_call.function_calls:
            args = call.args or {}
            cells = args.get("cells")
            if reader:
                valid = (call.name == "read_grid" and isinstance(cells, list) and len(cells) == 16
                         and all(isinstance(n, int) and n >= 0 for n in cells))
            else:
                valid = call.name == "arrow" and args.get("direction") in ARROWS
            accepted = direction is None and args.get("trial") == number and valid
            if accepted:
                observed = tuple(cells) if reader else None
                direction = greedy(observed) if reader else args["direction"]
                latency = round((perf_counter() - started)*1000, 1)
            replies.append({"id": call.id, "name": call.name, "response": {"accepted": accepted}})
        if silent:
            for reply in replies:
                reply["scheduling"] = "SILENT"
        await session.send_tool_response(function_responses=replies)
    return direction, latency, observed


async def hydrogen(args):
    """Batch independent images for cloud reasoning. Not an interactive latency test."""
    try:
        model_policy.authorize(model_policy.HYDROGEN, "mergebench", reasoning=True)
    except PermissionError as exc:
        raise SystemExit(str(exc)) from None
    boards = list(challenges(args.count, random.Random(args.seed)))
    content = [types.Part.from_bytes(data=render(b, i), mime_type="image/jpeg")
               for i, b in enumerate(boards, 1)]
    content.append(
        "Solve each numbered puzzle independently in image order. Each 4x4 board can slide "
        "left or down. Gaps close and equal adjacent numbers in the direction of travel "
        "merge once for their sum in points. For each board calculate the total points "
        "from sliding left and from sliding down. Output the better direction for each "
        "in order, as one JSON array of strings, e.g. [\"left\",\"down\"].")
    async with genai.Client(api_key=gemini_key(), http_options={
            "api_version": "v1beta", "timeout": 90000, "retry_options": {"attempts": 1}
    }).aio as client:
        started = perf_counter()
        result = await model_policy.generate_hydrogen(client, contents=content,
            config={"thinking_config": {"thinking_level": "high"}, "response_mime_type": "application/json",
                    "response_schema": list[str]})
        seconds = perf_counter()-started
    choices = json.loads(result.text)
    if len(choices) != len(boards) or not all(c in ARROWS for c in choices):
        raise ValueError("Incomplete answer batch")
    wins = 0
    for i, (board, direction) in enumerate(zip(boards, choices), 1):
        best = max(move(board, k)[1] for k in ARROWS)
        score = move(board, direction)[1]
        wins += best == score
        print(json.dumps(dict(trial=i, key=direction, points=score, best=best, optimal=best == score)))
    print(json.dumps(dict(model="gemini-4-hydrogen", seed=args.seed, completed=args.count,
                          optimal=wins, batch_seconds=round(seconds, 2))))


async def run(args):
    rng = random.Random(args.seed)
    boards = challenges(args.count, rng)
    board = spawn(spawn((0,)*16, rng), rng) if args.play else None
    results = []
    async with genai.Client(api_key=gemini_key()).aio as client:
        config = copy.deepcopy(CONFIG)
        if args.reader:
            config = reader_config()
        elif args.compare or args.trace:
            config = compare_config(args.trace)
        if args.silent:
            config["tools"][0]["function_declarations"][0]["behavior"] = "NON_BLOCKING"
        def connect():
            return model_policy.connect(client, "mergebench", config)

        async with AsyncExitStack() as stack:
            start = perf_counter()
            session = None if args.fresh else await stack.enter_async_context(connect())
            last = start - 2
            for number in range(1, args.count+1):
                if not args.play:
                    board = next(boards)
                if not any(move(board, k)[0] != board for k in ARROWS):
                    break
                frame = render(board, number)
                await asyncio.sleep(max(0, 1.02 - (perf_counter()-last)))
                last = perf_counter()
                try:
                    if args.fresh:
                        async with connect() as fresh:
                            direction, ms, observed = await asyncio.wait_for(ask(fresh, frame, number, args.reader, args.lead, args.silent), 8)
                    else:
                        direction, ms, observed = await asyncio.wait_for(ask(session, frame, number, args.reader, args.lead, args.silent), 8)
                except TimeoutError:
                    if not args.fresh:
                        print(json.dumps({"error": "timeout", "trial": number}))
                        break
                    direction, ms, observed = None, None, None
                # The scorer is independent of the prompt. No scores go back to Gemini.
                outcomes = {k: move(board, k) for k in ARROWS}
                new, points = outcomes.get(direction, (board, 0))
                best = max(v[1] for v in outcomes.values())
                valid = new != board
                result = dict(trial=number, key=direction, ms=ms, changed=valid, points=points,
                              best=best, optimal=valid and points == best)
                if args.reader:
                    result["correct_cells"] = sum(a == b for a, b in zip(board, observed or ()))
                print(json.dumps(result), flush=True)
                results.append(result)
                if args.play and valid:
                    board = spawn(new, rng)
            elapsed = perf_counter()-start
    times = [r["ms"] for r in results if r["ms"] is not None]
    changed = sum(r["changed"] for r in results)
    print(json.dumps(dict(seed=args.seed, mode="chain" if args.play else "balanced",
          reader=args.reader, compare=args.compare, trace=args.trace, fresh=args.fresh, lead=args.lead, silent=args.silent,
          correct_cells=sum(r["correct_cells"] for r in results) if args.reader else None,
          requested=args.count, completed=len(results), responses=len(times), valid=changed,
          optimal=sum(r["optimal"] for r in results), points=sum(r["points"] for r in results),
          available=sum(r["best"] for r in results), peak_tile=max(board) if args.play else None,
          p50_ms=statistics.median(times) if times else None,
          p95_ms=sorted(times)[int(.95*len(times))] if times else None,
          seconds=round(elapsed, 2), valid_per_second=round(changed/elapsed, 3))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=391)
    parser.add_argument("--play", action="store_true", help="Chain decisions with seeded tile spawns")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reader", action="store_true", help="Gemini reads pixels; deterministic code selects the move")
    modes.add_argument("--compare", action="store_true", help="Gemini computes both axis totals before choosing")
    modes.add_argument("--trace", action="store_true", help="Gemini transcribes the board and decides in one call")
    modes.add_argument("--hydrogen", action="store_true", help="Batch independent boards for Gemini 4 Hydrogen")
    modes.add_argument("--reflex", action="store_true", help="Offline calibrated glyph matching; no model")
    parser.add_argument("--fresh", action="store_true", help="Isolate trials in separate Live sessions")
    parser.add_argument("--silent", action="store_true", help="Acknowledge tools without asking for speech")
    parser.add_argument("--lead", type=float, help="Split video/text with a frame lead in seconds")
    options = parser.parse_args()
    if options.count < 1:
        parser.error("count must be positive")
    if options.hydrogen:
        if options.play or options.count > 24:
            parser.error("Hydrogen supports up to 24 independent boards")
        asyncio.run(hydrogen(options))
    elif options.reflex:
        reflex(options)
    else:
        asyncio.run(run(options))
