"""One bounded, development-selected continuation of the verified Phase 4 student."""
import argparse
import io
import json
import math
import random
import time
import uuid

import torch
from torch.nn import functional as F

from groundcua import SOURCE, REV
from lora import Student, correction, fused
from phase4 import OUT, Pilot, checkpoint, load
from pointer import inside
from region_data import ROOT, SEED, atomic, digest
from region_train import Pause, outputs, read_group, region_loss, shared_vision


PARENT = "de194b6c863c4e34b3bafb84d2daf144"
PARENT_SHA = "7e44ce52ca3c5cab6e8f5bbf70b11d5415663098f5caaffb9774ef97c05817d0"
ACCUM = 8
SCREENS = 2500


def schedule(step, steps):
    return .1+.9*(1+math.cos(math.pi*step/max(1,steps-1)))/2


def preservation(logits, offset, anchors, boxes):
    reference,shift = anchors
    mask = inside(fused(reference,shift),boxes)
    # Restrict imitation to verified hits, not every confident prediction.
    prob = reference.softmax(-1)
    kl = F.kl_div(logits.log_softmax(-1),prob,reduction="none").sum(-1)
    delta = (prob*(offset-shift).square().sum(-1)).sum(-1)
    return ((kl+delta)*mask).mean(),int(mask.sum())


def mixture(groups):
    extra = ROOT/"groundcua.json"
    data = json.loads(extra.read_bytes()) if extra.exists() else dict(groups=[])
    more = data["groups"]
    if more and (data["source"],data["revision"],data["license"])!=(SOURCE,REV,"mit"):
        raise ValueError("Unreviewed training data")
    # Preserve all screens not yet exposed to the Phase 4 adapter, replacing repeats first.
    train = groups[500:]+groups[:500-len(more)]+more
    if len(train)!=SCREENS or len({g["image"] for g in train})!=SCREENS:
        raise ValueError("Duplicate or incomplete mixture")
    random.Random(SEED+2).shuffle(train)
    return train,data


class Continuation(Pilot):
    def __init__(self, deadline):
        super().__init__(argparse.Namespace(steps=SCREENS,teacher_every=2,microbatch=4,
                                           minutes=120,resume=None))
        self.groups,data = mixture(self.groups)
        parent = json.loads((OUT/PARENT/"status.json").read_bytes())
        if parent["status"]!="complete" or parent["checkpoints"]["best"]["sha256"]!=PARENT_SHA:
            raise ValueError("Incorrect Phase 4 parent")
        self.anchor = load(OUT/PARENT,parent,"best")
        if parent["source"]!=self.state["source"]:
            raise ValueError("Different baseline")
        self.parent_hits = parent["results"]["dev"]["hits"]
        atomic(self.folder/"mixture.json",dict(groundcua=data,order=[g["image"] for g in self.groups]))
        self.state.update(experiment="phase4b",parent=PARENT,parent_sha256=PARENT_SHA,
                          deadline=deadline,seed=SEED+2,accumulation=ACCUM,
                          total_updates=math.ceil(SCREENS/ACCUM),screens=0,protected=0,
                          groundcua=len(data["groups"]),previous_dev=self.parent_hits,
                          mixture_sha256=digest((self.folder/"mixture.json").read_bytes()))

    @torch.no_grad()
    def reference(self, image, labels):
        # Swap only the 25M trainable parameters between backwards. No backbone copy.
        for k,p in self.params.items():
            self.scratch[k].copy_(p)
            p.copy_(self.initial[k])
        try:
            with shared_vision(self.student.model.core):
                return outputs(self.student,image,labels)
        finally:
            for k,p in self.params.items():
                p.copy_(self.scratch[k])

    def update(self, start, count):
        s = self.state
        begin = time.monotonic()
        factor = schedule(s["step"],s["total_updates"])
        for group,lr in zip(self.student.opt.param_groups,(2e-5,3e-5),strict=True):
            group["lr"] = lr*factor
        total = protected = queried = taught = 0
        for index in range(start,start+count):
            self.guard()
            im,labels,boxes = read_group(self.groups[index])
            anchors = self.reference(im,labels)
            teacher = None
            if index%2==0 and not inside(fused(*anchors),boxes).all():
                teacher = self.student.teacher(im,labels)
                queried += len(labels)
            with shared_vision(self.student.model.core):
                logits,offset = outputs(self.student,im,labels,train_backbone=True)
            keep,n = preservation(logits,offset,anchors,boxes)
            protected += n
            loss = region_loss(logits,offset,boxes,(24,42))+.35*keep
            if teacher is not None:
                extra,n = correction(logits,offset,boxes,teacher)
                taught += n
                loss = loss+.2*extra
            (loss/count).backward()
            total += loss.item()/count
        norm = self.student.step()
        torch.cuda.synchronize()
        s.update(step=s["step"]+1,screens=start+count,samples=4*(start+count),
                 grad_norm=norm,loss=total,lr=2e-5*factor,protected=s["protected"]+protected,
                 corrections=s["corrections"]+taught,teacher_labels=s["teacher_labels"]+queried,
                 train_seconds=s["train_seconds"]+time.monotonic()-begin,
                 phase="Training",evaluated=None,eval_total=None)

    def run(self):
        self.guard()
        self.publish()
        self.student = Student(self.ck)
        self.student.restore(dict(weights=self.anchor["weights"],optimizer=self.student.opt.state_dict()))
        self.params = {**self.student.params,**self.student.heads}
        self.initial = {k:p.detach().clone() for k,p in self.params.items()}
        self.scratch = {k:torch.empty_like(p) for k,p in self.params.items()}
        s = self.state
        best = self.parent_hits
        flat = 0
        reason = "all labels"
        try:
            for start in range(0,SCREENS,ACCUM):
                self.update(start,min(ACCUM,SCREENS-start))
                step = s["step"]
                if step in (78,156,234,s["total_updates"]):
                    self.guard()
                    self.evaluate()
                    score = s["checks"][-1]["hits"]
                    flat = 0 if score>best else flat+1
                    best = max(best,score)
                    checkpoint(self.folder,"latest",self.student,s)
                    self.publish()
                    if flat>=2 and s["screens"]<SCREENS:
                        reason = "two development checks without improvement"
                        break
                elif step==1 or step%40==0:
                    checkpoint(self.folder,"latest",self.student,s)
                self.publish()
        except Pause:
            self.student.opt.zero_grad(set_to_none=True)
            if not s["checks"]:
                raise
            reason = "time budget or pause"
        s["stop_reason"] = reason
        s["planned_total"] = s["total"]
        s["total"] = s["samples"]
        checkpoint(self.folder,"latest",self.student,s)
        load(self.folder,s,"best")
        self.publish(status="complete",phase="Phase 4B finished",end=time.time())


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--deadline",type=float,required=True)
    deadline = parser.parse_args().deadline
    if not time.time()<deadline<=time.time()+7200:
        raise ValueError("Outside approved window")
    torch.manual_seed(SEED+2)
    torch.set_num_threads(3)
    pilot = Continuation(deadline)
    atomic(OUT/"current.json",dict(run_id=pilot.folder.name))
    try:
        pilot.run()
    except Exception as exc:
        pilot.publish(status="failed",phase="Stopped",error=type(exc).__name__+": "+str(exc)[:240])
        raise
