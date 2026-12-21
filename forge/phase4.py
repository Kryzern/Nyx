"""Bounded Phase 4 pilot. No VM allocation, desktop actions or automatic model promotion."""
import argparse
import io
import json
import random
import time
import uuid

from PIL import Image
import torch

from adaptive import DETAIL
from attention import examples, images
from holo import REVISION
from lora import DEPTH, RANK, Student, phase3_inputs
from region_data import ROOT, SEED, atomic, digest
from region_train import Pause, gpu, read_group
from replay import RESULTS


OUT = RESULTS/"nyx_phase4"


def checkpoint(folder, key, student, state):
    previous = state["checkpoints"].get(key,{})
    name = key+("-b.pt" if previous.get("file")==key+"-a.pt" else "-a.pt")
    tmp = folder/(name+".part")
    # Never serialize the backbone. The optimizer is only needed for recovery.
    payload = student.snapshot()
    if key=="best":
        del payload["optimizer"]
    torch.save(dict(**payload,meta={k:v for k,v in state.items() if k!="checkpoints"}),tmp)
    sha = digest(tmp.read_bytes())
    tmp.replace(folder/name)
    if digest((folder/name).read_bytes())!=sha:
        raise IOError("Checkpoint changed on disk")
    state["checkpoints"][key] = dict(file=name,sha256=sha,step=state["step"],samples=state["samples"])


def load(folder, state, key):
    info = state["checkpoints"][key]
    if info["file"] not in (key+"-a.pt",key+"-b.pt"):
        raise ValueError("Unexpected snapshot name")
    raw = (folder/info["file"]).read_bytes()
    if digest(raw)!=info["sha256"]:
        raise ValueError("Snapshot verification failed")
    payload = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
    meta = payload["meta"]
    if meta["step"]!=info["step"] or any(meta[k]!=state[k] for k in
            ("run_id","model","source","depth","rank","seed","total","teacher_every","microbatch")):
        raise ValueError("Incompatible adapter checkpoint")
    return payload


class Pilot:
    def __init__(self, args):
        self.groups, self.ck, sha = phase3_inputs()
        random.Random(SEED+1).shuffle(self.groups)
        if args.steps>len(self.groups):
            raise ValueError("Pilot would repeat training data")
        self.args = args
        self.folder = OUT/(args.resume or uuid.uuid4().hex)
        if self.folder.parent.resolve()!=OUT.resolve() or len(self.folder.name)!=32:
            raise ValueError("Invalid run ID")
        self.folder.mkdir(parents=True,exist_ok=bool(args.resume))
        self.status = self.folder/"status.json"
        self.state = dict(run_id=self.folder.name,start=time.time(),status="running",
                          phase="Loading Holo",step=0,samples=0,total=4*args.steps,
                          device=torch.cuda.get_device_name(),model=REVISION,source=sha,
                          depth=DEPTH,rank=RANK,size=list(DETAIL),seed=SEED+1,
                          microbatch=args.microbatch,teacher_every=args.teacher_every,
                          teacher_labels=0,corrections=0,train_seconds=0.,history=[],
                          checks=[],checkpoints={},results={})
        self.resume = None
        if args.resume:
            old = json.loads(self.status.read_bytes())
            if old["status"]=="complete":
                raise ValueError("Completed run")
            self.state["checkpoints"] = old["checkpoints"]
            self.resume = load(self.folder,self.state,"latest")
            self.state.update(self.resume["meta"],status="running",phase="Restoring",error=None)
        self.state["deadline"] = self.state["start"] + args.minutes*60
        self.last = 0

    def publish(self, **updates):
        s = self.state
        s.update(updates)
        s.update(ts=time.time(),gpu=gpu(),peak_gib=torch.cuda.max_memory_allocated()/2**30,
                 train_eta_s=None)
        if s["phase"]=="Training" and s["train_seconds"]:
            rate = s["samples"]/s["train_seconds"]
            s.update(samples_per_s=rate,train_eta_s=(s["total"]-s["samples"])/rate)
            if not s["history"] or s["history"][-1]["step"]!=s["step"]:
                s["history"].append({k:s[k] for k in ("step","ts","samples","loss","grad_norm","samples_per_s")})
        atomic(self.status,s)
        self.last = time.monotonic()
        print(s["phase"],s["samples"],s.get("evaluated"),s.get("loss"),flush=True)

    def guard(self):
        if time.time()>=self.state["deadline"] or (self.folder/"PAUSE").exists():
            raise Pause()

    def evaluate(self):
        rows = examples("dev")
        ref = ROOT/json.loads((ROOT/"current.json").read_bytes())["run_id"]
        prior = json.loads((ref/f"dev-{self.ck['state']['step']}.json").read_bytes())
        if len(prior)!=len(rows):
            raise ValueError("Development reference length differs")
        self.publish(phase="Evaluating dev",evaluated=0,eval_total=len(rows))
        trace = []
        hits = wins = losses = baseline = 0
        for i in range(0,len(rows),4):
            self.guard()
            batch = rows[i:i+4]
            ims, labels, boxes = zip(*images("dev",batch))
            views = [im.resize(DETAIL,Image.Resampling.LANCZOS) for im in ims]
            points = self.student.predict(views,labels).tolist()
            for (name,label,_),box,xy in zip(batch,boxes,points,strict=True):
                old = prior[len(trace)]
                if (old["image"],old["label"],old["box"])!=(name,label,list(box)):
                    raise ValueError("Mismatched development reference")
                l,t,r,b = box
                hit = l<=xy[0]<r and t<=xy[1]<b
                was = l<=old["xy"][0]<r and t<=old["xy"][1]<b
                hits+=hit
                baseline+=was
                wins+=hit and not was
                losses+=was and not hit
                trace.append(dict(image=name,label=label,box=box,xy=xy,hit=hit,prior=was))
            if time.monotonic()-self.last>10:
                self.publish(evaluated=len(trace))
        s = self.state
        atomic(self.folder/f"dev-{s['step']}.json",trace)
        report = dict(step=s["step"],n=len(trace),hits=hits,baseline=baseline,wins=wins,losses=losses)
        s["checks"].append(report)
        if hits>s["results"].get("dev",{}).get("hits",-1):
            s["results"]["dev"] = report
            checkpoint(self.folder,"best",self.student,s)
        s["evaluated"] = len(trace)

    def train_group(self, index):
        s = self.state
        started = time.monotonic()
        image, labels, boxes = read_group(self.groups[index])
        micro = self.args.microbatch
        loss = taught = queried = 0
        for i in range(0,4,micro):
            target = labels[i:i+micro]
            teacher = None
            if self.args.teacher_every and index%self.args.teacher_every==0:
                teacher = self.student.teacher(image,target)
                queried += len(target)
            value,count = self.student.backward(image,target,boxes[i:i+micro],micro/4,teacher)
            loss += value*micro/4
            taught += count
        norm = self.student.step()
        torch.cuda.synchronize()
        s.update(step=index+1,samples=(index+1)*4,loss=loss,grad_norm=norm,phase="Training",
                 train_seconds=s["train_seconds"]+time.monotonic()-started,
                 corrections=s["corrections"]+taught,teacher_labels=s["teacher_labels"]+queried,
                 evaluated=None,eval_total=None)

    def run(self):
        self.guard()
        self.publish()
        self.student = Student(self.ck)
        if self.resume:
            self.student.restore(self.resume)
            self.resume = None
        s = self.state
        end = self.args.steps
        for i in range(s["step"],end+1):
            self.guard()
            if i and i in {end//2,end} and not any(c["step"]==i for c in s["checks"]):
                self.evaluate()
                checkpoint(self.folder,"latest",self.student,s)
                self.publish()
            if i==end:
                break
            self.train_group(i)
            save = (i+1)%100==0 or i==0
            if save:
                checkpoint(self.folder,"latest",self.student,s)
            if save or time.monotonic()-self.last>=10:
                self.publish()
        load(self.folder,s,"best")
        self.publish(phase="Pilot finished",status="complete",end=time.time())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=500)
    parser.add_argument("--minutes",type=int,default=105)
    parser.add_argument("--microbatch",type=int,choices=(1,2,4),default=4)
    parser.add_argument("--teacher-every",type=int,default=4)
    parser.add_argument("--resume")
    args = parser.parse_args()
    if not 1<=args.minutes<=120 or args.steps<1 or args.teacher_every<0:
        parser.error("Expected 1-120 minutes, positive steps and a nonnegative teacher interval")
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    pilot = Pilot(args)
    atomic(OUT/"current.json",dict(run_id=pilot.folder.name))
    try:
        pilot.run()
    except Pause:
        if pilot.state["phase"]=="Training":
            checkpoint(pilot.folder,"latest",pilot.student,pilot.state)
        pilot.publish(status="paused",phase="Paused")
    except Exception as exc:
        pilot.publish(status="failed",phase="Stopped",error=type(exc).__name__+": "+str(exc)[:240])
        raise


if __name__=="__main__":
    main()
