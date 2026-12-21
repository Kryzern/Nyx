"""One local pass over a fixed OS-Atlas manifest. No Colab or desktop actions."""
import argparse
from contextlib import contextmanager
import io
import json
from pathlib import Path
import subprocess
import time
import uuid

from PIL import Image
import torch

from adaptive import DETAIL
from attention import WORK, examples, images
from fast_ground import Grounder
from holo import REVISION
from region_data import ROOT, SCREENS, atomic, digest
from windows_data import ATLAS


def region_loss(logits, shifts, boxes, grid):
    """Soft cross-entropy (KL plus target entropy) and local intersection-center regression."""
    h,w = grid
    cells = torch.arange(h*w, device=boxes.device)
    pos = torch.stack((cells%w,cells//w),-1)
    rects = boxes[:,None,:]*boxes.new_tensor([w,h,w,h])
    lo = torch.maximum(pos, rects[...,:2])
    hi = torch.minimum(pos+1, rects[...,2:])
    area = (hi-lo).clamp_min(0).prod(-1)
    mass = area / area.sum(-1,keepdim=True)
    target = ((lo+hi)*.5-pos).clamp(0,1)
    error = (shifts-target).square().sum(-1)
    return (mass*(error-logits.log_softmax(-1))).sum(-1).mean()


@contextmanager
def shared_vision(core):
    """Only use inside a single worker with a batch built from one image."""
    original = core.get_image_features

    def once(pixel_values,image_grid_thw,**kwargs):
        n = len(image_grid_thw)
        result = original(pixel_values[:len(pixel_values)//n],image_grid_thw[:1],**kwargs)
        result.pooler_output = result.pooler_output*n
        return result

    core.get_image_features = once
    try:
        yield
    finally:
        del core.get_image_features


def read_group(group):
    raw = (SCREENS/(group["image"]+".png")).read_bytes()
    if digest(raw)!=group["sha256"]:
        raise ValueError("Training screenshot integrity failure")
    with Image.open(io.BytesIO(raw)) as im:
        image = im.convert("RGB").resize(DETAIL, Image.Resampling.LANCZOS)
    labels, boxes = zip(*group["targets"])
    return image, labels, torch.tensor(boxes,device="cuda")


def outputs(engine, image, labels, *, train_backbone=False):
    batch = engine.readout.inputs([image]*len(labels),labels)
    extract = engine.readout.features if train_backbone else engine.readout.extract
    maps, states = extract(batch,depth=engine.depth,include_old=True)
    if tuple(maps.shape[-2:])!=(24,42):
        raise ValueError("Wrong high-resolution grid")
    logits, offset = engine.probes(states[engine.layers])
    fine, shift = engine.spatial(maps)
    return torch.cat((logits,fine[None])), torch.cat((offset,shift[None]))


@torch.no_grad()
def parity(engine, group):
    im, labels, _ = read_group(group)
    ref = outputs(engine,im,labels)
    with shared_vision(engine.model.core):
        cached = outputs(engine,im,labels)
    for actual, expected in zip(cached,ref):
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)


def gpu():
    try:
        text = subprocess.check_output(["nvidia-smi","-i","0","--format=csv,noheader,nounits",
            "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"],
            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),text=True,timeout=3)
        fields = ("util_pct","used_mib","total_mib","temperature_c","power_w")
        return {k:float(v) if v.replace(".","",1).isdigit() else None
                for k,v in zip(fields,text.strip().split(", "),strict=True)}
    except (OSError,ValueError,subprocess.SubprocessError):
        return None


class Pause(Exception):
    pass


class Run:
    def __init__(self, folder, resume=False):
        self.folder = folder
        self.status = folder/"status.json"
        self.resume = resume
        raw = (ROOT/"train.json").read_bytes()
        data = json.loads(raw)
        self.groups = data["groups"]
        if data["atlas"]!=ATLAS or not self.groups or any(len(g["targets"])!=4 for g in self.groups):
            raise ValueError("Expected a pinned manifest with four labels per screen")
        self.manifest = digest(raw)
        self.state = dict(run_id=folder.name, status="running",phase="Loading frozen Holo",
                          start=time.time(),device=torch.cuda.get_device_name(),size=list(DETAIL),
                          model=REVISION,manifest=self.manifest,step=0,samples=0,
                          total=4*len(self.groups),history=[],checks=[],results={},train_seconds=0.)
        self.last = 0
        self.deadline = time.monotonic()+3*3600
        self.index = folder/"checkpoints.json"
        self.saved = {}
        if resume:
            self.saved = json.loads(self.index.read_bytes())
            if json.loads(self.status.read_bytes())["status"]=="complete":
                raise ValueError("Already finished")

    def publish(self, **fields):
        s = self.state
        s.update(fields)
        s.update(gpu=gpu(),ts=time.time(),peak_gib=torch.cuda.max_memory_allocated()/2**30,
                 checkpoints=self.saved.copy())
        if s["phase"]=="Training" and s["samples"]:
            rate = s["samples"]/s["train_seconds"]
            s.update(samples_per_s=rate,train_eta_s=(s["total"]-s["samples"])/rate)
            if not s["history"] or s["history"][-1]["step"]!=s["step"]:
                s["history"].append({k:s[k] for k in ("ts","step","samples","loss","samples_per_s")})
        else:
            s["train_eta_s"] = None
        atomic(self.status,s)
        self.last = time.monotonic()
        print(s["phase"],s["samples"],s.get("evaluated"),s.get("loss"),flush=True)

    def guard(self):
        if (self.folder/"PAUSE").exists() or time.monotonic()>=self.deadline:
            raise Pause()

    def save(self, best=False):
        # Alternating slots protect the previous resume point if a write is interrupted.
        previous = self.saved.get("latest",{}).get("file")
        name = "b.pt" if previous=="a.pt" else "a.pt"
        if best:
            name = f"best-{self.state['step']}.pt"
        path = self.folder/name
        tmp = path.with_suffix(".part")
        torch.save(dict(state=self.state,probes=self.g.probes.state_dict(),
                        spatial=self.g.spatial.state_dict(),optimizer=self.opt.state_dict()),tmp)
        sha = digest(tmp.read_bytes())
        tmp.replace(path)
        if digest(path.read_bytes())!=sha:
            raise IOError("Checkpoint hash mismatch")
        self.saved["best" if best else "latest"] = dict(file=name,sha256=sha,
            step=self.state["step"],samples=self.state["samples"])
        atomic(self.index,self.saved)

    def load(self, key):
        meta = self.saved[key]
        raw = (self.folder/meta["file"]).read_bytes()
        if digest(raw)!=meta["sha256"]:
            raise ValueError("Checkpoint verification failed")
        ck = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
        s = ck["state"]
        if (s["run_id"],s["manifest"],s["model"],s["step"])!=(
                self.folder.name,self.manifest,REVISION,meta["step"]):
            raise ValueError("Checkpoint belongs to a different run")
        self.g.probes.load_state_dict(ck["probes"])
        self.g.spatial.load_state_dict(ck["spatial"])
        if key=="latest":
            self.opt.load_state_dict(ck["optimizer"])
            self.state = s
            self.state.update(status="running",error=None)

    @torch.no_grad()
    def evaluate(self, part):
        rows = examples(part)
        previous = [json.loads(l) for l in (WORK/f"{part}_fusion.jsonl").read_text().splitlines()]
        if len(rows)!=len(previous):
            raise ValueError("Unpaired baseline")
        self.g.probes.eval()
        self.g.spatial.eval()
        records = []
        hits = old = wins = losses = 0
        self.publish(phase="Evaluating "+part,evaluated=0,eval_total=len(rows))
        for i in range(0,len(rows),4):
            self.guard()
            batch = rows[i:i+4]
            ims,labels,boxes = zip(*images(part,batch))
            views = [im.resize(DETAIL,Image.Resampling.LANCZOS) for im in ims]
            proposals = self.g.candidates(views,labels)
            for (name,label,_),box,p in zip(batch,boxes,proposals,strict=True):
                base = previous[len(records)]
                if (base["image"],base["label"],base["box"])!=(name,label,list(box)):
                    raise ValueError("Mismatched baseline target")
                l,t,r,b = box
                x,y,c = p[:3]
                u,v = base["candidates"][:2]
                hit,was = l<=x<r and t<=y<b, l<=u<r and t<=v<b
                hits+=hit
                old+=was
                wins+=hit and not was
                losses+=was and not hit
                records.append(dict(image=name,label=label,box=box,xy=[x,y],confidence=c,hit=hit,prior=was))
            if time.monotonic()-self.last>=8:
                self.publish(evaluated=len(records))
        step = self.state["step"] if part=="dev" else self.saved["best"]["step"]
        atomic(self.folder/f"{part}-{step}.json",records)
        report = dict(step=step,n=len(rows),hits=hits,baseline=old,wins=wins,losses=losses)
        self.state["results"][part] = report
        self.publish(evaluated=len(records))
        return report

    def run(self):
        if not self.resume:
            self.publish()
        self.g = Grounder()
        self.params = list(self.g.probes.parameters())+list(self.g.spatial.parameters())
        self.opt = torch.optim.AdamW([dict(params=self.g.probes.parameters(),lr=3e-5),
                                     dict(params=self.g.spatial.parameters(),lr=1e-4)],weight_decay=.01)
        if self.resume:
            self.load("latest")
        s = self.state
        self.publish(phase="Verifying shared vision")
        for group in self.groups[:2]:
            parity(self.g,group)
        s["shared_vision_verified"] = True
        if not self.resume:
            self.save()
        end = len(self.groups)
        milestones = {end//2,end}
        for i in range(s["step"],end+1):
            self.guard()
            if i in milestones and i and not any(c["step"]==i for c in s["checks"]):
                report = self.evaluate("dev")
                if not s["checks"] or report["hits"]>max(c["hits"] for c in s["checks"]):
                    self.save(best=True)
                s["checks"].append(report)
                self.save()
            if i==end:
                break
            self.g.probes.train()
            self.g.spatial.train()
            start = time.monotonic()
            im, labels, boxes = read_group(self.groups[i])
            self.opt.zero_grad(set_to_none=True)
            with shared_vision(self.g.model.core):
                logits,offset = outputs(self.g,im,labels)
            loss = region_loss(logits,offset,boxes,(24,42))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params,2.,error_if_nonfinite=True)
            self.opt.step()
            torch.cuda.synchronize()
            s.update(phase="Training",step=i+1,samples=(i+1)*4,loss=loss.item(),
                     train_seconds=s["train_seconds"]+time.monotonic()-start,evaluated=None,eval_total=None)
            if (i+1)%125==0 or i+1 in milestones:
                self.save()
            if i==0 or time.monotonic()-self.last>=8 or i+1 in milestones:
                self.publish()
        self.load("best")
        for part in ("test","screenspot"):
            self.evaluate(part)
        s["results"]["dev"] = max(s["checks"],key=lambda c:c["hits"])
        self.publish(phase="Finished",status="complete",end=time.time())


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume",type=str)
    args = parser.parse_args()
    torch.set_num_threads(3)
    folder = ROOT/(args.resume or uuid.uuid4().hex)
    if folder.parent.resolve()!=ROOT.resolve():
        raise ValueError("Use the local run ID")
    if not args.resume:
        folder.mkdir()
    run = Run(folder,bool(args.resume))
    atomic(ROOT/"current.json",dict(run_id=folder.name))
    try:
        run.run()
    except Pause:
        if run.state["phase"]=="Training":
            run.save()
        run.publish(status="paused",phase="Paused")
    except Exception as exc:
        run.publish(status="failed",phase="Stopped",error=type(exc).__name__+": "+str(exc)[:240])
        raise
