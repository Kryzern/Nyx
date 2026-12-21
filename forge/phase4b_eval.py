"""Local post-selection evaluation. Merge only the in-memory BF16 inference copy."""
import argparse
from collections import Counter
import io
import json
import time

from PIL import Image
import torch

from adaptive import DETAIL
from attention import examples, images
from lora import Recompute
from phase4 import OUT
from phase4_eval import profile, selected
from phase4b import PARENT
from region_data import atomic, digest
from screenspot_pro import BASE, REV


@torch.no_grad()
def merge(net):
    """Fold the additive rank-32 branch in FP32, then cast once. No disk model edits."""
    for layer in net.model.layers[:net.depth]:
        for key in ("linear_attn","mlp"):
            module = getattr(layer,key,None)
            if isinstance(module,Recompute):
                setattr(layer,key,module.module)
    for path,adapter in net.adapters.items():
        depth,part,key = path.split(".")
        module = getattr(net.model.layers[int(depth)-1],part)
        if getattr(module,key) is not adapter or not adapter.enabled:
            raise ValueError("Unexpected projection before merge")
        base = adapter.base
        merged = torch.addmm(base.weight.float(),adapter.b,adapter.a,alpha=2)
        if not torch.isfinite(merged).all():
            raise FloatingPointError("Invalid merged projection")
        base.weight.copy_(merged)
        setattr(module,key,base)
    net.adapters.clear()


def targets(part):
    if part=="pro":
        for row in json.loads((BASE/"manifest.json").read_bytes()):
            raw = (BASE/"images"/row["image"]).read_bytes()
            if digest(raw)!=row["sha256"]:
                raise ValueError("Changed benchmark image")
            with Image.open(io.BytesIO(raw)) as im:
                yield im.convert("RGB"),row
    else:
        rows = examples(part)
        for (name,_,_),(im,label,box) in zip(rows,images(part,rows),strict=True):
            yield im,dict(image=name,label=label,box=list(box))


def paired(rows,prior):
    wins = losses = 0
    for row,prev in zip(rows,prior,strict=True):
        if any(row[k]!=prev[k] for k in ("image","label","box")):
            raise ValueError("Unpaired evaluation")
        wins+=row["hit"] and not prev["hit"]
        losses+=prev["hit"] and not row["hit"]
    return dict(n=len(rows),hits=sum(r["hit"] for r in rows),baseline=sum(r["hit"] for r in prior),
                wins=wins,losses=losses)


def assess(net,part,folder,merged=True):
    filename = ("merged-" if merged else "local-")+part+".json"
    rows = []
    batch = []
    def predict():
        views = [im.resize(DETAIL,Image.Resampling.LANCZOS) for im,_ in batch]
        points = net.predict(views,[r["label"] for _,r in batch]).tolist()
        for (_,row),(x,y) in zip(batch,points,strict=True):
            l,t,r,b = row["box"]
            if not (0<=x<=1 and 0<=y<=1):
                raise ValueError("Invalid model prediction")
            rows.append(dict(**row,xy=[x,y],hit=l<=x<r and t<=y<b))
        batch.clear()
    for item in targets(part):
        batch.append(item)
        if len(batch)==4:
            predict()
            if len(rows)%300==0:
                print(part,len(rows),flush=True)
    if batch:
        predict()
    if len(rows)!={"test":384,"screenspot":159,"pro":1581,"dev":384}[part]:
        raise ValueError("Unexpected evaluation length")
    path = folder/filename
    atomic(path,rows)
    report = dict(n=len(rows),hits=sum(r["hit"] for r in rows),sha256=digest(path.read_bytes()))
    if folder.name!=PARENT:
        report.update(paired(rows,json.loads((OUT/PARENT/filename).read_bytes())))
    if part=="pro":
        report["revision"] = REV
        report["by_platform"] = {k:dict(n=n,hits=sum(r["hit"] for r in rows if r["platform"]==k))
                                 for k,n in Counter(r["platform"] for r in rows).items()}
    print(filename,report,flush=True)
    return report


def evaluate(folder):
    net,_,_,best = selected(folder)
    if folder.name!=PARENT:
        manifest = json.loads((folder/"mixture.json").read_bytes())
        hashes = {g["sha256"] for g in manifest["groundcua"]["groups"]}
        if any(r["sha256"] in hashes for r in json.loads((BASE/"manifest.json").read_bytes())):
            raise ValueError("Exact GroundCUA file overlap")
    result = dict(run_id=folder.name,best=best,device=torch.cuda.get_device_name(),
                  merged=True,timings={},results={},baseline_run=PARENT)
    result["unmerged_timings"] = profile(net)
    if folder.name!=PARENT:
        result["unmerged"] = {p:assess(net,p,folder,False) for p in ("test","screenspot")}
    merge(net)
    result["timings"] = profile(net)
    print("median ms",result["unmerged_timings"]["median_ms"],result["timings"]["median_ms"],flush=True)
    for part in ("test","screenspot","pro"):
        result["results"][part] = assess(net,part,folder)
        if part!="pro":
            comparison = paired(json.loads((folder/f"merged-{part}.json").read_bytes()),
                                json.loads((folder/f"local-{part}.json").read_bytes()))
            result["results"][part]["versus_unmerged"] = comparison
        atomic(folder/"merged.json",dict(result,ts=time.time(),complete=part=="pro"))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    folder = OUT/(PARENT if args.baseline else json.loads((OUT/"current.json").read_bytes())["run_id"])
    evaluate(folder)
