"""Test sequential Gemini visual decisions with no text extraction or click correction."""
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import argparse
import asyncio
import json
import random
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from google import genai
from PIL import Image, ImageDraw, ImageFont

import model_policy
from arena import NAMES, Receiver
from sight import point, send_prompt, vision_config
from slip import gemini_key


def workflow(seed, transfer):
    rng = random.Random(seed)
    names = rng.sample(NAMES, 6)
    codes = rng.sample(range(120, 990), 6)
    owners = rng.sample("Noah Ada Mia Grace Sam Lily".split(), 6)
    target = rng.randrange(6)
    if transfer:
        task = (f"Open {names[target]} in Projects. Remember its owner. In Drafts open that "
                "owner's draft. Then choose the original project's ticket number from Projects.")
        pages = [("Projects", [f"{a}    /    {b}    /    #{c}" for a,b,c in zip(names, owners, codes)]),
                 ("Drafts", [f"Draft for {o}" for o in owners]),
                 ("Attach ticket", [f"Ticket #{c}" for c in codes])]
    else:
        task = (f"Open the request for {names[target]}, select its matching reference number "
                "on the next screen, then select the reviewer listed next to that reference.")
        pages = [("Requests", [f"{a}    /    Ref {c}" for a,c in zip(names, codes)]),
                 ("References", [f"{c}    /    {o}" for c,o in zip(codes, owners)]),
                 ("Reviewers", owners)]
    frames = []
    for stage, (title, labels) in enumerate(pages):
        image = Image.new("RGB", (1200, 750), "#eff1f6")
        draw = ImageDraw.Draw(image)
        draw.text((50, 25), title, "#182c45", ImageFont.truetype("segoeuib.ttf", 34))
        order = rng.sample(range(6), 6)
        cols = 1 + (stage + int(transfer)) % 2
        boxes = []
        for i, index in enumerate(order):
            x, y = 50 + (i%cols)*(1100//cols), 108 + i//cols*100*cols
            box = (x, y, x + 1100//cols - 16, y + 100*cols - 15)
            draw.rounded_rectangle(box, 9, "#ffffff", "#acb9c8", 2)
            draw.text((x+30, (y+box[3])//2), labels[index], "#102940",
                      ImageFont.truetype("segoeui.ttf", 28), anchor="lm")
            boxes.append(box)
        frame = cv2.imencode(".jpg", cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))[1].tobytes()
        frames.append((frame, boxes, order.index(target)))
    return task, frames


async def attempt(client, receiver, log, transfer, transport):
    task, frames = workflow(log["seed"], transfer)
    config = vision_config(False)
    if transport in ("silent", "guided"):
        config["tools"][0]["function_declarations"][0]["behavior"] = "NON_BLOCKING"
    if transport == "guided":
        config["system_instruction"] += " Never speak. Finish each turn immediately after the click."
    config["system_instruction"] += (
        " Each click opens a new screen. Call desktop with one click only per screen. "
        "Remember the information from previous screens. Wait for a new image before each click.")
    async with model_policy.connect(client, "flowbench", config) as session:
        started = perf_counter()
        await send_prompt(session, frames[0][0], task)
        stage = 0
        while stage < len(frames):
            previous = stage
            async for msg in session.receive():
                if not msg.tool_call:
                    continue
                calls = msg.tool_call.function_calls
                actions = (calls[0].args or {}).get("actions", [])
                if len(calls) != 1 or len(actions) != 1:
                    log["error"] = "Unexpected batch"
                    return
                receiver.events.clear()
                receiver.click(point(actions[0], (750, 1200), []))
                x, y = receiver.events[0]
                _, boxes, expected = frames[stage]
                selected = next((i for i,(l,t,r,b) in enumerate(boxes) if l <= x <= r and t <= y <= b), -1)
                log["events"].append(dict(ms=round((perf_counter()-started)*1000), action=actions[0],
                                          selected=selected, expected=expected))
                if selected != expected:
                    return
                stage += 1
                if stage == len(frames):
                    log["success"] = True
                    return
                reply = dict(id=calls[0].id, name=calls[0].name, response={"navigation": "complete"})
                if transport == "parts":
                    reply["parts"] = [{"inline_data": {"data": frames[stage][0], "mime_type": "image/jpeg"}}]
                if transport in ("silent", "guided"):
                    reply["scheduling"] = "SILENT"
                await session.send_tool_response(function_responses=[reply])
            if stage == previous:
                if transport == "guided" and not log.get("retry"):
                    log["retry"] = True
                    await send_prompt(session, frames[stage][0], "No action received. Continue: " + task)
                    continue
                log["error"] = "No action"
                return
            if transport in ("turn", "silent"):
                await send_prompt(session, frames[stage][0], "New screen. Continue the original task.")
            elif transport == "guided":
                await send_prompt(session, frames[stage][0], f"Now step {stage+1}. Original task: {task}")


async def run(args):
    receiver = Receiver()
    path = (Path(__file__).resolve().parents[1] / "results") / (args.name + ".jsonl")
    path.parent.mkdir(exist_ok=True)
    with path.open("x", encoding="utf8") as out:
        async with genai.Client(api_key=gemini_key()).aio as client:
            for i in range(args.count):
                result = dict(seed=args.seed+i, transport=args.transport, transfer=args.transfer,
                              events=[], success=False)
                try:
                    await asyncio.wait_for(attempt(client, receiver, result, args.transfer, args.transport), 24)
                except (TimeoutError, ValueError) as exc:
                    result["error"] = type(exc).__name__
                print(json.dumps(result), file=out, flush=True)
                print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--transport", choices=["parts", "turn", "silent", "guided"], default="guided")
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--seed", type=int, default=671)
    parser.add_argument("--count", type=int, default=3)
    asyncio.run(run(parser.parse_args()))
