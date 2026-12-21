"""Fit a small spatial readout on saved Q/K maps, independent of the probe training run."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from attention import WORK, examples
from holo import DEPTHS, REVISION
from pointer import inside


def cache(part):
    rows = examples(part)
    result = []
    pos = 0
    for path in sorted((WORK/part).glob("*.pt")):
        item = torch.load(path, map_location="cpu", weights_only=True)
        n = len(item["boxes"])
        expected = hashlib.sha256(json.dumps(rows[pos:pos+n]).encode()).hexdigest()
        if int(path.stem) != pos or item["key"] != expected:
            raise ValueError(f"Cache mismatch: {path}")
        result.append(item)
        pos += n
    if not pos or pos != len(rows):
        raise ValueError(f"Incomplete {part} cache: {pos}/{len(rows)}")
    return {k: torch.cat([r[k] for r in result]) for k in ("maps", "boxes", "xy", "confidence")}


class SpatialHead(nn.Module):
    """Local convolution preserves pixel order and estimates sub-patch offsets."""
    def __init__(self, depth):
        super().__init__()
        self.channels = DEPTHS.index(depth)*80+80
        self.project = nn.Conv2d(self.channels, 48, 1)
        self.local = nn.Sequential(nn.GELU(), nn.Conv2d(48,32,3,padding=1),
                                   nn.GELU(), nn.Conv2d(32,3,1))

    def forward(self, maps):
        x = maps[:, :self.channels].float()
        # Remove a head's global activation level without removing the location of its peak.
        x = x - x.mean((2,3), keepdim=True)
        x = x * (x.square().mean((2,3),keepdim=True)+.25).rsqrt()
        pred = self.local(self.project(x)).float()
        logits = pred[:,0].flatten(1)
        shifts = pred[:,1:].flatten(2).transpose(1,2).sigmoid()
        return logits, shifts


def decode(outputs, grid):
    logits, shifts = outputs
    h, w = grid
    index = logits.argmax(1)
    cell = torch.stack((index%w, index//w),1)
    offset = shifts[torch.arange(len(index),device=index.device),index]
    return (cell+offset)/offset.new_tensor([w,h]), logits.softmax(-1).amax(1)


def loss_for(out, boxes, grid):
    logits, shifts = out
    h, w = grid
    center = (boxes[:,:2]+boxes[:,2:])*.5*boxes.new_tensor([w,h])
    cell = center.long()
    idx = cell[:,1]*w + cell[:,0]
    pred = shifts[torch.arange(len(idx),device=idx.device),idx]
    return F.cross_entropy(logits,idx) + 2*F.mse_loss(pred,center-cell)


@torch.no_grad()
def evaluate(model, data):
    preds, confidence = [], []
    for maps in data["maps"].split(32):
        xy, conf = decode(model(maps.cuda()),maps.shape[-2:])
        preds.append(xy.cpu())
        confidence.append(conf.cpu())
    xy = torch.cat(preds)
    return xy, torch.cat(confidence), inside(xy,data["boxes"])


def train(depth, train_data, valid):
    torch.manual_seed(72811)
    head = SpatialHead(depth).cuda()
    opt = torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,18,eta_min=.00015)
    best, weights = -1, None
    maps = train_data["maps"][:, :head.channels].cuda()
    boxes = train_data["boxes"].cuda()
    for epoch in range(18):
        head.train()
        for idx in torch.randperm(len(boxes),device="cuda").split(32):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_for(head(maps[idx]),boxes[idx],maps.shape[-2:])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        schedule.step()
        _, _, hits = evaluate(head.eval(), valid)
        score = hits.sum().item()
        if score > best:
            weights = {k:t.detach().cpu().clone() for k,t in head.state_dict().items()}
            best, selected = score, epoch+1
    print("calibrate",depth,selected,best,len(valid["boxes"]),flush=True)
    return dict(depth=depth, model=REVISION, epoch=selected, weights=weights,
                train=len(boxes), calibration_hits=best, calibration_count=len(valid["boxes"]))


def load_head(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["model"] != REVISION:
        raise ValueError("Unexpected model revision")
    model = SpatialHead(ck["depth"])
    model.load_state_dict(ck["weights"])
    return ck["depth"], model.cuda().eval()


def fit():
    begin = time.monotonic()
    train_data, valid = cache("train"), cache("calibrate")
    if set(r[0] for r in examples("train")) & set(r[0] for r in examples("calibrate")):
        raise ValueError("Duplicate calibration screenshots")
    torch.backends.cudnn.allow_tf32 = True
    candidates = []
    for depth in (16,20,24,28,32):
        ck = train(depth,train_data,valid)
        candidates.append(ck)
    # Freeze before looking at either independent evaluation suite.
    winner = max(candidates,key=lambda c:c["calibration_hits"])
    torch.save(winner, WORK/"attention.pt")
    print("selected",winner["depth"],"seconds",round(time.monotonic()-begin),flush=True)


def score(part):
    depth, head = load_head(WORK/"attention.pt")
    data = cache(part)
    xy, confidence, hits = evaluate(head,data)
    original = inside(data["xy"][:,4], data["boxes"])
    pred = dict(part=part, depth=depth, total=len(hits), hits=int(hits.sum()),
                original_hits=int(original.sum()), xy=xy.tolist(), confidence=confidence.tolist(),
                boxes=data["boxes"].tolist(), correct=hits.tolist())
    (WORK/(part+".json")).write_text(json.dumps(pred))
    print(part, {k:pred[k] for k in ("depth","total","hits","original_hits")},flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("steps",nargs="+",choices=("fit","dev","test","screenspot"))
    args = p.parse_args()
    torch.set_num_threads(3)
    for step in args.steps:
        if step=="fit":
            fit()
        else:
            score(step)
