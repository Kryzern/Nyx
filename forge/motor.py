"""Nyx Forge: pixel-only short-horizon contact prediction, not desktop input."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback

import torch
from torch import nn
from torch.nn import functional as F


W, H, STRIDE = 128, 80, 4
SLOTS = W * H // STRIDE ** 2
SEED = 2171


def batch(n, frames, difficulty=1., challenge=False, device="cuda", varied=False, identity=False):
    """Predict contact two ticks ahead, or abstain. Only RGB + goal colour reach the model."""
    def rand(*shape):
        return torch.rand(*shape, device=device)

    objects = 6 if challenge else (7 if varied else 4)
    size = torch.tensor([W, H], device=device)
    ticks = torch.arange(1 - frames, 3, device=device)[None, :, None, None]
    centers = 8 + rand(n, 1, objects, 2) * (size - 16)
    speed = (rand(n, 1, objects, 2) * 2 - 1) * (2 + 3 * difficulty + int(challenge or varied))
    accel = (rand(n, 1, objects, 2) - .5) * (.6 if challenge or varied else .4) * difficulty
    linear = centers + speed * ticks + .5 * accel * ticks.square()
    # Reflect at the edges. Even the destination label respects the boundaries.
    span = size - 16
    pos = 8 + span - ((linear - 8) % (2 * span) - span).abs()
    target = pos[:, -1, 0]
    xy = pos[:, :frames]
    colour = .22 + .78 * rand(n, objects, 3)
    goal = colour[:, 0].clone()
    if identity:
        # First two frames establish identity. A look-alike enters afterwards.
        colour[:, 1] = goal
    mode = rand(n)
    missing, blocked = mode < .14, (mode >= .14) & (mode < .24)
    occluded = (mode >= .24) & (mode < .24 + .20 * difficulty)
    stale = (mode > .9) if varied else torch.zeros_like(missing)
    valid = ~(missing | blocked | stale)
    radius = 3 + rand(n, objects) * 4
    square = rand(n, 1, 1, 1) < .5 if identity else None
    if identity:
        radius[:, 1] = radius[:, 0]
    y = torch.arange(H, device=device)[None, None, :, None] + .5
    x = torch.arange(W, device=device)[None, None, None, :] + .5
    image = (.015 + .14 * rand(n, 1, 1, 1, 3)).expand(n, frames, H, W, 3)
    # A different theme, shape family and distractor count for the local test.
    if challenge:
        image = image + .055 * (((x // 16 + y // 12) % 2)[..., None])
    if varied:
        # Random panels break the correlation between a busy background and abstention.
        panels = (x > W * rand(n, 1, 1, 1)).float() + (y > H * rand(n, 1, 1, 1)).float()
        image = image + panels[..., None] * .12 * rand(n, 1, 1, 1, 3)
    for i in range(objects):
        dx = (x - xy[:, :, i, 0, None, None]).abs()
        dy = (y - xy[:, :, i, 1, None, None]).abs()
        r = radius[:, None, i, None, None]
        if challenge:
            mask = dx + dy < 1.28 * r
        else:
            shape = square if identity and i < 2 else rand(n, 1, 1, 1) < .5
            mask = torch.where(shape, dx.square() + dy.square() < r.square(),
                               torch.maximum(dx, dy) < r)
        if identity and i == 1:
            mask[:, :2] = False
        if i == 0:
            mask = mask & ~missing[:, None, None, None]
            mask[:, -1] &= ~occluded[:, None, None]
            if varied:
                mask[:, -3:] &= ~stale[:, None, None, None]
        image = torch.where(mask[..., None], colour[:, None, None, None, i, :], image)
    # A striped modal covers the viewport, including all possible click locations.
    stripe = .15 + .17 * (((x + y) // (9 if challenge else 6)) % 2)
    if varied:
        period = 3 + rand(n, 1, 1, 1) * 12
        stripe = .08 + .21 * ((((x + y * (rand(n, 1, 1, 1) * 3 - 1)) / period).floor()) % 2)
    image[:, -1] = torch.where(blocked[:, None, None, None],
                               image[:, -1] * .25 + stripe[:, 0, ..., None], image[:, -1])
    image = (image + .045 * (rand(n, frames, H, W, 1) - .5)).clamp_(0, 1)
    if varied:
        # Match light/dark changes to the goal swatch, without passing positions to the net.
        invert = rand(n, 1, 1, 1, 1) < .35
        image = torch.where(invert, 1 - image, image)
        goal = torch.where(invert.flatten()[:, None], 1 - goal, goal)
    return image, goal, target, valid


class Motor(nn.Module):
    """Shared visual stem, recurrent spatial state, contact, offset and wait heads."""
    def __init__(self, width=64):
        super().__init__()
        c = width
        self.stem = nn.Sequential(
            nn.Conv2d(8, 32, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(32, c, 4, 2, 1), nn.GroupNorm(8, c), nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1), nn.SiLU())
        self.mix = nn.Conv2d(c * 2, 2 * c, 3, padding=1)
        self.candidate = nn.Sequential(nn.Conv2d(2 * c, c, 3, padding=1), nn.GroupNorm(8, c))
        self.read = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(c, c, 3, padding=2, dilation=2), nn.SiLU())
        self.contact = nn.Conv2d(c, 3, 1)
        self.presence = nn.Linear(c * 2, 1)

    def encode(self, frames, goal):
        diff = (frames - goal[:, None, None, None]).abs()
        dist = diff.amax(-1, keepdim=True)
        x = torch.cat((frames, diff, dist, torch.exp(-16 * dist)), -1)
        return self.stem(x.flatten(0, 1).permute(0, 3, 1, 2))

    def update(self, frame, state):
        reset, update = self.mix(torch.cat((frame, state), 1)).sigmoid().chunk(2, 1)
        cand = self.candidate(torch.cat((frame, reset * state), 1)).tanh()
        return state + update * (cand - state)

    def readout(self, state):
        features = self.read(state)
        contact = self.contact(features).float().flatten(2)
        pool = torch.cat((features.mean((2, 3)), features.amax((2, 3))), 1)
        return contact[:, 0], contact[:, 1:], self.presence(pool).float().flatten()

    def forward(self, frames, goal):
        n, length = frames.shape[:2]
        x = self.encode(frames, goal)
        state = torch.zeros_like(x[:n])
        for frame in x.unflatten(0, (n, length)).unbind(1):
            state = self.update(frame, state)
        return self.readout(state)


def cell_xy(index):
    return torch.stack((index % (W // STRIDE), index // (W // STRIDE)), 1)


def offset_at(offsets, index):
    return offsets.gather(2, index[:, None, None].expand(-1, 2, 1)).squeeze(2)


def objective(pred, target, valid):
    scores, offsets, present = pred
    cell = (target / STRIDE).long()
    index = cell[:, 1] * (W // STRIDE) + cell[:, 0]
    shift = target / STRIDE - cell - .5
    delta = F.smooth_l1_loss(offset_at(offsets, index), shift, reduction="none").sum(1)
    spatial = F.cross_entropy(scores, index, reduction="none") + 2 * delta
    return (spatial * valid).sum() / valid.sum().clamp_min(1) + F.binary_cross_entropy_with_logits(
        present, valid.float())


def decode(pred):
    scores, offsets, present = pred
    idx = scores.argmax(1)
    xy = (cell_xy(idx) + .5 + offset_at(offsets, idx).clamp(-.5, .5)) * STRIDE
    return xy, present >= 0


@torch.inference_mode()
def evaluate(model, seed, challenge=False, baseline=None, rounds=12, n=64, varied=False, identity=False):
    model.eval()
    stats = []
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed)
        for _ in range(rounds):
            rgb, goal, target, valid = batch(n, 8, challenge=challenge, varied=varied, identity=identity)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                xy, acts = decode(model(rgb, goal))
            d = (xy - target).norm(dim=1)
            values = [valid.sum(), (~valid).sum(), (valid & acts & (d <= 5)).sum(),
                      (~valid & acts).sum(), (d * valid).sum()]
            if baseline:
                for proposal in baseline(rgb, goal):
                    values.append((valid & ((proposal - target).norm(dim=1) <= 5)).sum())
            stats.append(torch.stack(values))
    yes, no, hits, false, err, *other = torch.stack(stats).sum(0).tolist()
    result = dict(hit=hits / yes, false_action=false / no, err_px=err / yes,
                  positives=int(yes), negatives=int(no))
    if other:
        result.update(baseline_hit=other[0] / yes, static_hit=other[1] / yes)
    return result


def atomic(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


def train(folder, steps, seconds, resume=False, transfer=None, identity=False):
    start = time.time()
    folder.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    model = Motor().to("cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=.0006, fused=True)
    varied = bool(transfer)
    n = 192 if varied else 128
    run = dict(start=start, deadline=start + seconds, step=0, steps=steps, clips=0, batch=n,
               checkpoint=0, params=sum(p.numel() for p in model.parameters()), status="training",
               hit=None, false_action=None, err_px=None, best=-2., best_step=0, varied=varied,
               identity=identity)
    rows = []
    history = folder / "history.json"
    if resume:
        ck = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.cuda.set_rng_state(ck["rng"])
        run = ck["run"]
        varied = run.get("varied", False)
        identity = run.get("identity", False)
        n = run["batch"]
        steps = run["steps"]
        if history.exists():
            rows = [r for r in json.loads(history.read_bytes()) if r["step"] < run["step"]]
        if time.time() >= run["deadline"] or run["status"] != "training":
            raise ValueError("Run ended; resume will not extend its budget.")
    elif history.exists():
        raise FileExistsError("Choose a fresh run directory.")
    elif transfer:
        source = torch.load(transfer, map_location="cpu", weights_only=True)
        model.load_state_dict(source["model"])
        run["source_step"] = source["run"]["step"]
        torch.manual_seed(SEED + 1 + int(identity))
        if identity:
            run["initial"] = evaluate(model, 101003, varied=True, identity=True, rounds=32)

    def save():
        run["checkpoint"] = run["step"]
        tmp = folder / "saving.tmp"
        torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                        run=run.copy(), rng=torch.cuda.get_rng_state()), tmp)
        raw = tmp.read_bytes()
        run["sha256"] = hashlib.sha256(raw).hexdigest()
        os.replace(tmp, folder / "latest.pt")
        if run["step"] == run["best_step"]:
            atomic(folder / "best.pt", raw)

    def report():
        try:
            util = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu",
                                            "--format=csv,noheader,nounits"], timeout=2)
            run["gpu_util"] = int(util.strip())
        except (ValueError, OSError, subprocess.SubprocessError):
            run["gpu_util"] = None
        run.update(ts=time.time(), vram_gb=torch.cuda.max_memory_allocated() / 2**30)
        rows.append(run.copy())
        atomic(history, json.dumps(rows, allow_nan=False).encode())
        print(run["step"], run["status"], run["loss"], run["hit"], flush=True)

    interval = time.monotonic()
    losses = []
    try:
        for step in range(run["step"] + 1, steps + 1):
            length = 4 if step <= 1200 else 8
            phase = "Short tracks" if length == 4 else "Motion and occlusion"
            if varied:
                length = 8 if step <= 6000 or step % 4 else 16
                phase = "Stale targets and theme shifts" if step <= 6000 else "Mixed 8 and 16 frame tracks"
            model.train()
            if identity:
                length = 8 if step < 9000 or step % 3 else 16
                phase = "Look-alikes and target memory" if step < 9000 else "Long tracks with look-alikes"
            rgb, goal, truth, valid = batch(
                n, length, min(1., .5 + step / 4500) if identity else (1. if varied else min(1., .35 + step / 3000)),
                varied=varied and step % 5 != 0, identity=identity and step % 6 != 0)
            lr = (.00025 if varied else .0006) * min(1., step / 150) * (
                .15 + .85 * .5 * (1 + math.cos(math.pi * step / steps)))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = objective(model(rgb, goal), truth, valid)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            losses.append(loss.detach())
            limit = time.time() >= run["deadline"] - 10 or (folder / "STOP").exists()
            validate = step in (1, 100, 250, steps) or step % 500 == 0 or limit
            if not validate and step % 100 and (step % 10 or time.monotonic() - interval < 12):
                continue
            mean = torch.stack(losses).mean().item()
            if not math.isfinite(mean):
                raise FloatingPointError("nonfinite loss")
            elapsed = time.monotonic() - interval
            run.update(step=step, clips=n * step, frames=length, phase=phase, loss=mean,
                       clips_s=len(losses) * n / elapsed, lr=lr)
            losses.clear()
            if validate:
                seed = 101003 if identity else (101002 if varied else 101001)
                run.update(evaluate(model, seed, varied=varied, identity=identity,
                                    rounds=32 if varied else 12), val_step=step)
                score = run["hit"] - run["false_action"]
                if identity:
                    run["retention"] = evaluate(model, 101002, varied=True)
                    score = .75 * score + .25 * (run["retention"]["hit"] - run["retention"]["false_action"])
                if score > run["best"] + .002:
                    run.update(best=score, best_step=step)
                if limit:
                    run.update(status="stopped", reason="Stop requested or time budget reached")
                elif step >= steps:
                    run.update(status="finished", reason="Pilot step target reached")
                elif step >= 10000 and step - run["best_step"] >= 6000:
                    run.update(status="plateau", reason="No validation gain for 6000 steps")
                save()
            report()
            if run["status"] != "training":
                break
            interval = time.monotonic()
    except Exception as exc:
        run.update(status="failed", reason=type(exc).__name__)
        traceback.print_exc()
        report()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--transfer", type=Path)
    parser.add_argument("--identity", action="store_true")
    args = parser.parse_args()
    if not (0 < args.seconds <= 36000 and args.steps > 0):
        parser.error("Expected positive step count and duration of at most ten hours")
    if args.resume and args.transfer:
        parser.error("Choose resume or transfer, not both")
    if args.identity and not args.transfer:
        parser.error("Identity curriculum requires an earlier checkpoint")
    train(args.out, args.steps, args.seconds, args.resume, args.transfer, args.identity)
