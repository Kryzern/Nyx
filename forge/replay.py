"""Measure true early exits on the RTX host; never dispatch an uncalibrated proposal."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import statistics
import time

from PIL import Image
import torch

from holo import DEPTHS, Holo, REVISION
from pointer import Pointers, inside, points


RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "nyx_ground"


def load_verified():
    m = json.loads((OUT/"verified.json").read_bytes())
    raw = (OUT/"best.pt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != m["files"]["best.pt"]:
        raise IOError("Checkpoint in transit")
    ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if ck["model"] != REVISION or tuple(ck["depth"]) != DEPTHS or ck["samples"] != m["best_step"]:
        raise ValueError("Unmatched probe and model")
    return ck


def pointer(depth, ck):
    head = Pointers(layers=1)
    index = DEPTHS.index(depth)
    head.load_state_dict({k:v[index:index+1] for k,v in ck["weights"].items()})
    return head.cuda().eval()


def propose(xy, nodes, label, window, current, stopped=False):
    """Only propose a point when a fresh, unique, matching UIA control agrees."""
    if stopped or not window or window != current or not label.strip():
        return None
    choices = [n for n in nodes if n["label"].casefold() == label.casefold()]
    if len(choices) != 1:
        return None
    x, y = xy
    left, top, right, bottom = choices[0]["bbox"]
    if left <= x < right and top <= y < bottom:
        return xy
    return None


@torch.no_grad()
def run(ck):
    scores = ck["scores"]
    peak = DEPTHS[scores.index(max(scores))]
    fast = next(d for d,s in zip(DEPTHS, scores) if s >= .9*max(scores))
    model = Holo(RESULTS/"holo_processor")
    data = RESULTS/"windows_grounding"
    rows = [json.loads(l) for l in (data/"grounding.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["split"]=="dev"][:32]
    images = []
    for r in rows:
        with Image.open(data/r["image"]) as im:
            images.append(im.convert("RGB").resize((768,448),Image.Resampling.BILINEAR))
    batch = model.inputs(images[:1], [rows[0]["instruction"]])
    full, grid = model.features(batch)
    report = dict(step=ck["samples"], device=torch.cuda.get_device_name(0), fast=fast, peak=peak,
                  scope="timing sample, overlaps possible; not held-out accuracy", timings={})
    for depth in sorted({8, 16, 32, peak, fast}):
        head = pointer(depth, ck)
        one, dims = model.features(batch, exit_at=depth)
        torch.testing.assert_close(one[0], full[DEPTHS.index(depth)], rtol=0, atol=0)
        assert grid == dims
        elapsed, hits = [], 0
        for image, row in zip(images,rows):
            inp = model.inputs([image], [row["instruction"]])
            torch.cuda.synchronize()
            t = time.perf_counter()
            features, dims = model.features(inp, exit_at=depth)
            xy = points(*head(features), dims)
            torch.cuda.synchronize()
            elapsed.append((time.perf_counter()-t)*1000)
            hits += int(inside(xy.cpu(),torch.tensor(row["bbox"])).item())
        report["timings"][depth] = dict(p50_ms=statistics.median(elapsed), p95_ms=sorted(elapsed)[30],
                                         measured=len(elapsed), sanity_hits=hits)
    report.update(peak_gib=torch.cuda.max_memory_allocated()/2**30,ts=time.time())
    temp = OUT/"replay.part"
    temp.write_text(json.dumps(report))
    temp.replace(OUT/"replay.json")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-final", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.wait_final:
        for _ in range(600):
            state = json.loads((OUT/"ground.json").read_bytes())
            if state["status"] == "failed":
                raise RuntimeError("Remote experiment ended early")
            if state["status"] == "complete" and (OUT/"verified.json").exists():
                if json.loads((OUT/"verified.json").read_bytes())["files"] == state["files"]:
                    break
            time.sleep(60)
        else:
            raise TimeoutError("No final snapshot")
    run(load_verified())
