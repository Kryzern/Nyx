"""Offline reveal-to-callback benchmark. No desktop input, display or network.

Run `python revealbench.py --seed 42 --count 12 [--busy]`. Supply an async decide
callback to run() for paired trials. The included green detector is a wiring
check only, not a computer-use model. Receipt means local callback return.

Busy arm (--busy / run(busy=True)): real desktops are never quiet (Kryzern's
desktop changed in ~80% of frames), so every frame, including the pre-reveal
probe, gets animated distractors: a spinner, a scrolling ticker, a toast that
comes and goes and a near-green decoy square. Targets are identical to the
plain arm for the same seed, so the two arms are paired. Outcomes add "decoy"
(clicked the lookalike). A premature click on a busy probe means the adapter
acted on change, not on the target.
"""
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import argparse
import asyncio
import json
import random
import statistics
from time import perf_counter_ns

import cv2
import numpy as np

from v2_contract import Decision, Observation


BOUNDS = (0, 0, 960, 540)
TASK = "Click the green square. If none is visible, abstain."


def frame(rng, novel):
    image = np.full((540, 960, 3), 32, np.uint8)
    target = rng.randrange(8)
    for i in range(8):
        x, y = 94 + i % 4 * 240, 108 + i // 4 * 270
        if novel:
            x += rng.randint(-86, 86)
            y += rng.randint(-98, 98)
        image[y:y+52, x:x+52] = (15, 220, 25) if i == target else (185, 95, 65)
        if i == target:
            box = x, y, x+52, y+52
    return image, box


DECOY = (60, 150, 40)  # BGR near-green: G 150 stays below the reference detector's 170 cut


def overlaps(a, b, pad=0):
    return a[0]-pad < b[2] and b[0]-pad < a[2] and a[1]-pad < b[3] and b[1]-pad < a[3]


def decorate(image, rng, tick, keep=None):
    """Draw busy-desktop distractors in place. Never covers `keep` (the target box).

    Returns the decoy box. rng is the arm's own stream so targets stay paired.
    """
    original = image[keep[1]:keep[3], keep[0]:keep[2]].copy() if keep else None
    h, w = image.shape[:2]
    # Spinner: a rotating bar in a fixed corner block.
    cx, cy = w-30, 30
    image[cy-18:cy+18, cx-18:cx+18] = 48
    angle = tick * 0.7
    end = (int(cx + 14*np.cos(angle)), int(cy + 14*np.sin(angle)))
    cv2.line(image, (cx, cy), end, (210, 210, 210), 3)
    # Ticker: blocks scrolling along the bottom strip.
    image[h-22:h, :] = 40
    for i in range(14):
        x = (i*83 - tick*17) % (w + 80) - 80
        cv2.rectangle(image, (x, h-16), (x+50, h-6), (150, 150, 150), -1)
    # Toast: appears on some ticks, random place and size.
    if rng.random() < 0.5:
        tw, th = rng.randint(120, 260), rng.randint(40, 80)
        tx, ty = rng.randint(0, w-tw-1), rng.randint(0, h-th-30)
        cv2.rectangle(image, (tx, ty), (tx+tw, ty+th), (95, 80, 70), -1)
        cv2.rectangle(image, (tx+10, ty+12), (tx+tw-30, ty+20), (190, 190, 190), -1)
    # Near-green decoy square, never on the target.
    for _ in range(50):
        x, y = rng.randint(0, w-53), rng.randint(0, h-75)
        decoy = (x, y, x+52, y+52)
        if not keep or not overlaps(decoy, keep, 6):
            break
    image[decoy[1]:decoy[3], decoy[0]:decoy[2]] = DECOY
    if keep is not None:
        image[keep[1]:keep[3], keep[0]:keep[2]] = original
    return decoy


def observe(image, scene_id, intent_id):
    captured = perf_counter_ns()
    ok, jpeg = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return Observation(captured, scene_id, intent_id, BOUNDS, jpeg.tobytes(), TASK)


async def detector(obs):
    image = cv2.imdecode(np.frombuffer(obs.jpeg, np.uint8), cv2.IMREAD_COLOR)
    b, g, r = image[:, :, 0].astype(int), image[:, :, 1].astype(int), image[:, :, 2].astype(int)
    ys, xs = np.where((g > 170) & (b < 110) & (r < 110))  # green, not bright grey
    point = (int(xs.mean()), int(ys.mean())) if len(xs) else None
    return Decision(obs.scene_id, obs.intent_id, point)


def inside(point, box):
    x, y = point
    l, t, r, b = box
    return l <= x < r and t <= y < b


def score(obs, result, box, decoy=None):
    if (result.scene_id, result.intent_id) != (obs.scene_id, obs.intent_id):
        return "stale"
    if result.point is None:
        return "abstain"
    if inside(result.point, box):
        return "correct"
    return "decoy" if decoy and inside(result.point, decoy) else "wrong"


async def run(decide, seed, count, *, delay_ms=(100, 700), timeout=10, busy=False):
    rng = random.Random(seed)
    noise = random.Random(seed * 7919 + 1)  # separate stream: busy and plain arms share targets
    for trial in range(count):
        novel = bool(trial % 2)
        image, box = frame(rng, novel)
        delay = rng.randint(*delay_ms)
        blank = np.full((540, 960, 3), 32, np.uint8)
        decoy = None
        if busy:
            decorate(blank, noise, 2*trial)
            decoy = decorate(image, noise, 2*trial+1, keep=box)
        # Probe the same adapter on an unrevealed scene before allowing the target.
        pre = observe(blank, 2*trial, trial)
        try:
            early = await asyncio.wait_for(decide(pre), timeout)
        except asyncio.TimeoutError:
            yield dict(trial=trial, novel=novel, status="pre_timeout")
            continue
        await asyncio.sleep(delay/1000)
        reveal = perf_counter_ns()
        obs = observe(image, 2*trial+1, trial)
        row = dict(trial=trial, novel=novel, busy=busy, premature=early.point is not None,
                   delay_ms=delay, reveal_ns=reveal, capture_ns=obs.timestamp_ns,
                   pre_tokens=early.tokens, ready_ns=perf_counter_ns())
        try:
            result = await asyncio.wait_for(decide(obs), timeout)
        except asyncio.TimeoutError:
            yield dict(row, status="timeout")
            continue
        receipt = perf_counter_ns()
        outcome = score(obs, result, box, decoy)
        yield dict(row, status=outcome, sent_ns=result.sent_ns, first_output_ns=result.first_output_ns,
                   tool_ns=result.tool_ns, tokens=result.tokens, receipt_ns=receipt,
                   verified_ns=perf_counter_ns(), elapsed_ms=(receipt-reveal)/1e6)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--busy", action="store_true", help="animated distractors on every frame")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    times, outcomes, premature = [], {}, 0
    async for row in run(detector, args.seed, args.count, busy=args.busy):
        print(json.dumps(row), flush=True)
        outcomes[row["status"]] = outcomes.get(row["status"], 0) + 1
        premature += bool(row.get("premature"))
        if row["status"] == "correct" and not row["premature"]:
            times.append(row["elapsed_ms"])
    print(json.dumps(dict(arm="offline-detector" + ("-busy" if args.busy else ""), seed=args.seed,
                          trials=args.count, clean_hits=len(times), outcomes=outcomes, premature=premature,
                          median_ms=statistics.median(times) if times else None)))


if __name__ == "__main__":
    asyncio.run(main())
