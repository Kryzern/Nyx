"""Evaluate the dev-selected, unmerged Phase 4 checkpoint locally, without desktop input."""
import json
import statistics
import time

from PIL import Image
import torch

from adaptive import DETAIL, measured
from attention import examples, images
from lora import Student, phase3_inputs
from phase4 import OUT, load
from region_data import ROOT, atomic, digest


def selected(folder):
    state = json.loads((folder/"status.json").read_bytes())
    verified = json.loads((folder/"verified.json").read_bytes())
    if (state["run_id"]!=folder.name or state["status"]!="complete" or
            verified["run_id"]!=folder.name or verified["checkpoints"]!=state["checkpoints"]):
        raise ValueError("Wait for complete, verified Phase 4 artifacts")
    best = max(state["checks"],key=lambda r:r["hits"])
    if best!=state["results"]["dev"] or best["step"]!=state["checkpoints"]["best"]["step"]:
        raise ValueError("Dev selection mismatch")
    _,ck,sha = phase3_inputs()
    if state["source"]!=sha:
        raise ValueError("Phase 3 reference changed")
    base = ROOT/ck["state"]["run_id"]
    for report in state["checks"]:
        trace = json.loads((folder/f"dev-{report['step']}.json").read_bytes())
        for (name,label,box),row in zip(examples("dev"),trace,strict=True):
            if (name,label,box)!=(row["image"],row["label"],row["box"]):
                raise ValueError("Unexpected development example")
    snapshot = load(folder,state,"best")
    net = Student(ck)
    net.restore({**snapshot,"optimizer":net.opt.state_dict()})
    return net,base,ck["state"]["step"],state["checkpoints"]["best"]


def evaluate(net,folder,base,step,part):
    rows = examples(part)
    prior = json.loads((base/f"{part}-{step}.json").read_bytes())
    if len(prior)!=len(rows):
        raise ValueError("Different evaluation lengths")
    trace = []
    for i in range(0,len(rows),4):
        batch = rows[i:i+4]
        ims,labels,boxes = zip(*images(part,batch))
        views = [im.resize(DETAIL,Image.Resampling.LANCZOS) for im in ims]
        points = net.predict(views,labels).tolist()
        for (name,label,_),box,point in zip(batch,boxes,points,strict=True):
            old = prior[len(trace)]
            if (name,label,list(box))!=(old["image"],old["label"],old["box"]):
                raise ValueError("Unpaired target")
            l,t,r,b = box
            x,y = point
            u,v = old["xy"]
            trace.append(dict(image=name,label=label,box=box,xy=point,
                              hit=l<=x<r and t<=y<b,prior=l<=u<r and t<=v<b))
        if i%100==0:
            print(part,len(trace),flush=True)
    path = folder/f"local-{part}.json"
    atomic(path,trace)
    return dict(n=len(rows),hits=sum(r["hit"] for r in trace),
                baseline=sum(r["prior"] for r in trace),
                wins=sum(r["hit"] and not r["prior"] for r in trace),
                losses=sum(r["prior"] and not r["hit"] for r in trace),
                sha256=digest(path.read_bytes()))


def profile(net):
    times = []
    for i,(im,label,_) in enumerate(images("test",examples("test")[:35])):
        _,ms = measured(lambda:net.predict([im.resize(DETAIL,Image.Resampling.LANCZOS)],[label]).tolist())
        if i>=3:
            times.append(ms)
    return dict(n=len(times),median_ms=statistics.median(times),p95_ms=sorted(times)[30],
                mean_ms=statistics.mean(times),raw_ms=times)


if __name__=="__main__":
    torch.set_num_threads(3)
    folder = OUT/json.loads((OUT/"current.json").read_bytes())["run_id"]
    net,base,step,chosen = selected(folder)
    result = dict(run_id=folder.name,best=chosen,device=torch.cuda.get_device_name(),
                  merged=False,timings=profile(net),results={})
    for part in ("test","screenspot"):
        result["results"][part] = evaluate(net,folder,base,step,part)
        print(part,result["results"][part],flush=True)
    atomic(folder/"local.json",dict(result,ts=time.time()))
