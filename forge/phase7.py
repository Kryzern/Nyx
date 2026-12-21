"""Local Phase 7 run store and frozen single-view feature collection."""
import argparse
import hashlib
import json
import re
import time
import uuid

from PIL import Image
import torch

from innerzoom import DETAIL, GRID, WEIGHTS, distributions, engine
from phase4b_eval import targets
from phase6 import Report as Teacher, locked
from phase6_data import ROOT as SIX, training
from region_data import atomic, digest


ROOT = SIX.parent/"nyx_phase7"
PARENT = "9cb8a0abb7774026a63132e060a9d1c8"
SELECTOR = "2fc0d416b7d1fd0d6c1527dbab2525ff7119910863c115bfa9203abe40a3f47f"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


class Report:
    def __init__(self,new=False):
        self.teacher = Teacher()
        if (self.teacher.folder.name!=PARENT or self.teacher.state["status"]!="complete" or
                self.teacher.state["traces"]["selector"]!=SELECTOR):
            raise ValueError("Phase 6 parent changed")
        self.rule = locked(self.teacher)
        if new:
            self.folder = ROOT/uuid.uuid4().hex
            self.folder.mkdir(parents=True)
            self.state = dict(run_id=self.folder.name,parent=PARENT,weights=WEIGHTS,
                              device=torch.cuda.get_device_name(),start=time.time(),results={},
                              traces={},shards={},parent_traces=self.teacher.state["traces"])
            self.update(status="running",phase="Preparing frozen features")
            atomic(ROOT/"current.json",dict(run_id=self.folder.name))
        else:
            key = json.loads((ROOT/"current.json").read_bytes())["run_id"]
            if not re.fullmatch("[0-9a-f]{32}",key):
                raise ValueError("Invalid run")
            self.folder = ROOT/key
            self.state = json.loads((self.folder/"status.json").read_bytes())
            if (self.state["run_id"]!=key or self.state["parent"]!=PARENT or
                    self.state["weights"]!=WEIGHTS or self.state["parent_traces"]!=self.teacher.state["traces"]):
                raise ValueError("Run mismatch")

    def update(self,**fields):
        self.state.update(fields,ts=time.time())
        atomic(self.folder/"status.json",self.state)

    def save(self,key,value):
        path = self.folder/(key+".json")
        atomic(path,value)
        self.state["traces"][key] = sha(path)
        self.update()

    def read(self,key):
        raw = (self.folder/(key+".json")).read_bytes()
        if digest(raw)!=self.state["traces"][key]:
            raise ValueError("Changed "+key)
        return json.loads(raw)

    def checkpoint(self,name,value):
        path = self.folder/(name+".pt")
        tmp = path.with_suffix(".part")
        torch.save(value,tmp)
        checksum = sha(tmp)
        tmp.replace(path)
        self.state["shards"][name] = checksum
        self.update()

    def load(self,name):
        path = self.folder/(name+".pt")
        if sha(path)!=self.state["shards"][name]:
            raise ValueError("Changed "+name)
        return torch.load(path,map_location="cpu",weights_only=True)


@torch.no_grad()
def features(net,image,label):
    view = image.resize(DETAIL,Image.Resampling.LANCZOS)
    data = net.readout.inputs([view],[label])
    maps,states = net.readout.extract(data,net.depth,True)
    prob,shift = distributions(net,maps,states)
    if maps.shape[1:]!=(480,*GRID):
        raise ValueError("Expected Layer 24 Q/K maps")
    return maps,prob,shift


def collect(report,net,part):
    if part not in ("train","dev"):
        raise ValueError("Features for fitting cannot use held-out examples")
    prior = report.teacher.read(part)
    rows = training() if part=="train" else targets(part)
    total = len(prior)
    report.update(phase="Frozen 24-layer maps: "+part,eval_total=total,evaluated=0)
    start = time.monotonic()
    chunk = []
    count = 0
    for i,((image,row),reference) in enumerate(zip(rows,prior,strict=True)):
        if (row["image"],row["label"],list(row["box"]),list(image.size))!=(
                reference["image"],reference["label"],reference["box"],reference["size"]):
            raise ValueError("Teacher example mismatch")
        key = f"{part}-{i//32:03d}"
        if key in report.state["shards"]:
            continue
        chunk.append(tuple(x.cpu() for x in features(net,image,row["label"])))
        count += 1
        if len(chunk)==32 or i+1==total:
            tensors = [torch.cat(xs) for xs in zip(*chunk)]
            if not all(t.isfinite().all() for t in tensors):
                raise ValueError("Non-finite frozen outputs")
            report.checkpoint(key,tensors)
            chunk.clear()
            rate = count/(time.monotonic()-start)
            report.update(evaluated=i+1,eta_s=(total-i-1)/rate,examples_s=rate,
                          peak_gib=torch.cuda.max_memory_allocated()/2**30)
            if (i+1)%256==0 or i+1==total:
                print(part,i+1,round(rate,2),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--new",action="store_true")
    torch.set_num_threads(3)
    report = Report(parser.parse_args().new)
    try:
        report.update(status="running",phase="Loading merged Phase 4B")
        net = engine()
        for part in ("train","dev"):
            collect(report,net,part)
        report.update(status="ready",phase="Frozen features cached",eta_s=None)
    except Exception as exc:
        report.update(status="failed",error=str(exc)[:240])
        raise
