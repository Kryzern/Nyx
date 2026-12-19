"""Paired Gemini 4 Live timing through Slipstream's typed stream and receive loop."""
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import argparse
import asyncio
import json
import statistics
import threading
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
from google import genai

import model_policy
import slip
from flowbench import workflow
from sight import point


class TimedFrames(slip.Frames):
    """Record when visual feedback is available for the next decision."""
    async def after(self, timestamp):
        fresh = await super().after(timestamp)
        if fresh:
            self.record()
        return fresh

    async def follow(self, session, desk, revision):
        await super().follow(session, desk, revision)
        self.record()

    def record(self):
        event = self.fixture.events[-1]
        event["feedback_ms"] = round(1000*(perf_counter()-self.fixture.started)) - event["ms"]


class Fixture:
    def __init__(self, seed, wide=False):
        task, self.pages = workflow(seed, True)
        self.task = task + " Use only click X Y normalized across the image, one click per new screen."
        self.events = []
        self.current = 0
        self.stop = threading.Event()
        self.loop = asyncio.get_running_loop()
        self.done = asyncio.Event()
        self.started = None
        self.extra = []
        complete = np.full((750, 1200, 3), 238, dtype=np.uint8)
        cv2.putText(complete, "Ticket attached", (335, 380), cv2.FONT_HERSHEY_SIMPLEX,
                    2, (35, 45, 55), 3, cv2.LINE_AA)
        self.receipt = cv2.imencode(".jpg", complete)[1].tobytes()
        self.wide = wide
        if wide:
            self.sources = []
            for data in [p[0] for p in self.pages] + [self.receipt]:
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                self.sources.append(cv2.copyMakeBorder(image, 345, 345, 1120, 1120,
                                                       cv2.BORDER_CONSTANT, value=(59, 44, 36)))

    def frame(self):
        if self.wide:
            return slip.Desktop.jpeg(self.pixels())
        index = self.current
        return self.receipt if index == len(self.pages) else self.pages[index][0]

    def pixels(self):
        if self.wide:
            return self.sources[self.current]
        return cv2.imdecode(np.frombuffer(self.frame(), np.uint8), cv2.IMREAD_COLOR)

    def run(self, actions):
        # Deliberately no Desktop instance: model output can only interact with the fixture.
        if self.stop.is_set() or self.started is None:
            return {"error": "Inactive"}
        if self.current == len(self.pages):
            self.extra.append(actions)
            self.stop.set()
            return {"error": "Unexpected extra action"}
        _, boxes, expected = self.pages[self.current]
        selected = -1
        try:
            if len(actions) == 1:
                x, y = point(actions[0], (1440, 3440) if self.wide else (750, 1200), [])
                if self.wide:
                    x, y = x-1120, y-345
                selected = next((i for i, (l,t,r,b) in enumerate(boxes) if l <= x <= r and t <= y <= b), -1)
        except (ValueError, TypeError, AttributeError):
            pass
        self.events.append(dict(ms=round((perf_counter()-self.started)*1000), actions=actions,
                                expected=expected, selected=selected))
        if selected == expected:
            self.current += 1
        if selected != expected:
            self.stop.set()
        if selected != expected or self.current == len(self.pages):
            self.loop.call_soon_threadsafe(self.done.set)
        return dict(dispatched=1, preview=False, visual_change="click", foreground="Fixture")


async def trial(client, seed, fast, adaptive=False, wide=False):
    desk = Fixture(seed, wide)
    frames = TimedFrames(adaptive=adaptive)
    frames.fixture = desk
    async with model_policy.connect(client, "speedbench", slip.live_config(fast)) as session:
        stream = asyncio.create_task(slip.video(session, desk, frames))
        listener = asyncio.create_task(slip.receive(session, desk, frames=frames, fast=fast))
        done = asyncio.create_task(desk.done.wait())
        try:
            await asyncio.wait_for(frames.sent.wait(), 3)
            desk.started = perf_counter()
            frames.instruction = desk.task
            await frames.prompt(session, desk, desk.task)
            finished, _ = await asyncio.wait([listener, done, stream], timeout=15,
                                             return_when=asyncio.FIRST_COMPLETED)
            for task in finished:
                task.result()
            if desk.current == 3:
                await asyncio.sleep(3)
        finally:
            for task in (stream, listener, done):
                task.cancel()
            await asyncio.gather(stream, listener, done, return_exceptions=True)
    return dict(seed=seed, fast=fast, adaptive=adaptive, success=desk.current == 3 and not desk.extra,
                events=desk.events, extra=desk.extra)


async def run(args):
    path = (Path(__file__).resolve().parents[1] / "results") / (args.name + ".jsonl")
    path.parent.mkdir(exist_ok=True)
    times = {False: [], True: []}
    with path.open("x", encoding="utf8") as out, patch("slip.window", return_value="Fixture"):
        async with genai.Client(api_key=slip.gemini_key()).aio as client:
            for i in range(args.count):
                for variant in (bool(i%2), not bool(i%2)):
                    record = await trial(client, args.seed+i, args.stream or variant, args.stream and variant, args.stream)
                    print(json.dumps(record), file=out, flush=True)
                    print(record, flush=True)
                    if record["success"]:
                        times[variant].append(record["events"][-1]["ms"])
    for variant, values in times.items():
        label = "adaptive" if args.stream else "fast"
        print(f"{label}={variant} completed={len(values)}/{args.count} median_ms={statistics.median(values) if values else '-'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--seed", type=int, default=89210)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--stream", action="store_true", help="Compare fast full stream vs fast adaptive")
    asyncio.run(run(parser.parse_args()))
