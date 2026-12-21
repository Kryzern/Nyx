"""Evaluate mirrored weights on the local GPU, never sending desktop input."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from motor import H, W, Motor, atomic, batch, decode, evaluate


def baselines(rgb, goal):
    # Estimate positions from colour matches, extrapolating the last two sightings.
    diff = (rgb - goal[:, None, None, None]).abs().amax(-1)
    weights = (diff < .025).float()
    count = weights.sum((-1, -2))
    x = torch.arange(W, device=rgb.device) + .5
    y = torch.arange(H, device=rgb.device) + .5
    locations = torch.stack((weights.sum(-2) @ x, weights.sum(-1) @ y), 2)
    locations /= count[..., None].clamp_min(1)
    ticks = torch.arange(rgb.shape[1], device=rgb.device)
    last, prev = torch.where(count > 8, ticks, -1).topk(2).values.unbind(1)
    idx = torch.arange(len(rgb), device=rgb.device)
    here = locations[idx, last]
    velocity = (here - locations[idx, prev]) / (last - prev).clamp_min(1)[:, None]
    velocity[prev < 0] = 0
    predicted = here + velocity * (rgb.shape[1] + 1 - last)[:, None]
    return predicted, here


def track_baselines(rgb, goal):
    """Nearest neighbour around the motion estimate, rather than averaging look-alikes."""
    match = (rgb - goal[:, None, None, None]).abs().amax(-1) < .025
    x = torch.arange(W, device=rgb.device)[None, None, :] + .5
    y = torch.arange(H, device=rgb.device)[None, :, None] + .5
    here = torch.zeros((len(rgb), 2), device=rgb.device)
    velocity = torch.zeros_like(here)
    age = torch.zeros_like(here[:, :1])
    for t in range(rgb.size(1)):
        age += 1
        px, py = (here + age * velocity).unbind(1)
        near = (x - px[:, None, None]).square() + (y - py[:, None, None]).square() < 13 ** 2
        weights = (match[:, t] if t == 0 else match[:, t] & near).float()
        count = weights.sum((1, 2))[:, None]
        found = count > 8
        loc = torch.stack([(weights * z).sum((1, 2)) for z in (x, y)], 1) / count.clamp_min(1)
        if t:
            velocity = torch.where(found, (loc - here) / age, velocity)
        here = torch.where(found, loc, here)
        age = torch.where(found, 0, age)
    return here + (age + 2) * velocity, here


@torch.inference_mode()
def run(path):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    model = Motor()
    model.load_state_dict(ck["model"])
    model.to("cuda", memory_format=torch.channels_last).eval()
    if ck["run"].get("identity"):
        res = evaluate(model, 452767, challenge=True, identity=True, baseline=track_baselines, rounds=32)
        res["retention"] = evaluate(model, 892166, challenge=True, rounds=32)
    else:
        res = evaluate(model, 892166, challenge=True, baseline=baselines, rounds=32)
    rgb, goal, _, _ = batch(1, 8, challenge=True)
    times = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(120):
            torch.cuda.synchronize()
            start = time.perf_counter()
            decode(model(rgb, goal))
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
    res.update(ts=time.time(), step=ck["run"]["step"], p50_ms=statistics.median(times[20:]),
               p95_ms=sorted(times[20:])[94], device=torch.cuda.get_device_name())
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.35)
    result = run(args.folder / "latest.pt")
    payload = json.dumps(result, allow_nan=False)
    atomic(args.folder / "local.json", payload.encode())
    with (args.folder / "evaluations.jsonl").open("a", encoding="utf8") as f:
        print(payload, file=f)
    print(payload, flush=True)
