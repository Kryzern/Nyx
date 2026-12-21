"""Train tile sharing over a frozen screen memory. --alone runs the matched no-sharing control."""
import argparse
import json
import math
from pathlib import Path
import random
import time

from PIL import Image
import torch

from innerzoom import engine, inside
from phase4b_eval import targets
from phase8_data import ROOT as CUA
from phase8_tiles import pro
from region_data import ROOT as ATLAS, SCREENS, atomic
from share_pointer import SharePointer, trim


OUT = Path(__file__).resolve().parents[1]/"results"/"nyx_phase8"/"share"
HELD = 40


def pools(seed):
    atlas = [dict(g,path=str(SCREENS/(g["image"]+".png"))) for g in
             json.loads((ATLAS/"train.json").read_bytes())["groups"]]
    cua = [dict(g,path=str(CUA/(g["image"]+".png"))) for g in
           json.loads((CUA/"train.json").read_bytes())["groups"]]
    held,cua = cua[:HELD],cua[HELD:]
    rng = random.Random(seed)
    large = []
    for g in atlas:
        with Image.open(g["path"]) as im:
            if im.width>1344:
                large.append(g)
    rows = large+cua
    rng.shuffle(rows)
    return rows,held


def read(g):
    with Image.open(g["path"]) as im:
        return im.convert("RGB")


@torch.no_grad()
def score(pointer,rows,limit=None):
    """rows: (image key, image loader, label, box). One look per distinct image."""
    pointer.new.eval()
    last,out = None,[]
    for i,(key,load,label,box) in enumerate(rows):
        if limit and i>=limit:
            break
        if key!=last:
            pointer.look(load())
            last = key
        r = pointer.locate(label)
        w,h = pointer.rects[0][2:]
        x,y = (box[0]+box[2])/2*w,(box[1]+box[3])/2*h
        rect = pointer.rects[r["view"]]
        out.append(dict(image=key,label=label,box=list(box),xy=r["xy"],view=r["view"],views=len(pointer.rects),
                        hit=inside(r["xy"],box),
                        found=rect[0]<=x<rect[2] and rect[1]<=y<rect[3]))
    pointer.new.train()
    n = len(out)
    return dict(n=n,hits=sum(r["hit"] for r in out),rate=round(100*sum(r["hit"] for r in out)/n,1),
                right_view=round(100*sum(r["found"] for r in out)/n,1)),out


def some_views(rects,box,rng,most=6):
    """Fit training in memory: the overview, every tile touching the target, then random others."""
    if len(rects)<=most:
        return None
    w,h = rects[0][2:]
    l,t,r,b = box[0]*w,box[1]*h,box[2]*w,box[3]*h
    near = [i for i,v in enumerate(rects) if i and v[0]<r and v[2]>l and v[1]<b and v[3]>t][:most-1]
    rest = [i for i in range(1,len(rects)) if i not in near]
    return [0]+sorted(near+rng.sample(rest,min(len(rest),most-1-len(near))))


def held_rows(groups):
    return [(g["image"],lambda g=g:read(g),t,b) for g in groups for t,b in g["targets"]]


def part_rows(source):
    return ((r["image"],lambda im=im:im,r["label"],r["box"]) for im,r in source)


def benchmark(args):
    """Score a saved checkpoint. Nothing here selects or tunes."""
    folder = OUT/args.name
    pointer = SharePointer(trim(engine()),alone=args.alone)
    if args.bench!="start":
        ck = torch.load(folder/"best.pt",map_location="cuda",weights_only=True)
        if ck["args"]["alone"]!=args.alone:
            raise ValueError("Wrong sharing mode for this checkpoint")
        pointer.new.load_state_dict(ck["new"])
        pointer.net.probes.load_state_dict(ck["probes"])
        pointer.net.spatial.load_state_dict(ck["spatial"])
    for part in ("pro","dev"):
        source = pro(5) if part=="pro" else targets(part)
        report,trace = score(pointer,part_rows(source))
        atomic(folder/f"{args.bench}-{part}.json",dict(report=report,trace=trace))
        print("BENCH",args.name,args.bench,part,report,flush=True)


def main(args):
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    rows,held = pools(args.seed)
    rows = rows[:args.screens]
    folder = OUT/args.name
    folder.mkdir(parents=True,exist_ok=True)
    pointer = SharePointer(trim(engine()),alone=args.alone)
    net = pointer.net
    heads = [*net.probes.parameters(),*net.spatial.parameters()]
    for p in net.model.net.parameters():
        p.requires_grad_(False)
    for p in heads:
        p.requires_grad_(True)
    new = list(pointer.new.parameters())
    opt = torch.optim.AdamW([dict(params=new,lr=args.lr),dict(params=heads,lr=3e-5)],weight_decay=.01)
    steps = len(rows)//args.accumulate
    sched = torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/40)*(.1+.45*(1+math.cos(math.pi*min(1,s/max(1,steps))))))
    log = dict(args=vars(args),screens=len(rows),labels=sum(min(args.labels,len(g["targets"])) for g in rows),
               parameters=sum(p.numel() for p in new),checks=[])
    print(log,flush=True)
    start = time.time()
    place = view = count = 0.
    def check(i):
        report,_ = score(pointer,held_rows(held))
        report.update(screen=i,minutes=round((time.time()-start)/60,1))
        log["checks"].append(report)
        if report["hits"]>=max(c["hits"] for c in log["checks"]):
            torch.save(dict(new=pointer.new.state_dict(),probes=net.probes.state_dict(),
                            spatial=net.spatial.state_dict(),args=vars(args),screen=i),folder/"best.pt")
        atomic(folder/"log.json",log)
        print("CHECK",report,flush=True)
    check(0)
    rng = random.Random(args.seed+1)
    for i,g in enumerate(rows,1):
        pointer.look(read(g))
        picks = rng.sample(g["targets"],min(args.labels,len(g["targets"])))
        for label,box in picks:
            loss,a,b = pointer.loss(label,box,some_views(pointer.rects,box,rng))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            (loss/len(picks)/args.accumulate).backward()
            place,view,count = place+a.item(),view+b.item(),count+1
        if i%args.accumulate==0:
            torch.nn.utils.clip_grad_norm_([*new,*heads],1.,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
        if i%50==0:
            print(i,"/",len(rows),"place %.3f view %.3f"%(place/count,view/count),
                  "min %.1f"%((time.time()-start)/60),"peak %.1f"%(torch.cuda.max_memory_allocated()/2**30),flush=True)
            place = view = count = 0.
        if i%args.check==0 or i==len(rows):
            check(i)
    print("DONE",args.name,max(c["hits"] for c in log["checks"]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--alone",action="store_true")
    p.add_argument("--screens",type=int,default=1000)
    p.add_argument("--labels",type=int,default=4)
    p.add_argument("--accumulate",type=int,default=2)
    p.add_argument("--check",type=int,default=250)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--bench",choices=("best","start"))
    options = p.parse_args()
    # Windows silently spills past VRAM into system RAM. Recycle cached blocks instead.
    torch.cuda.set_per_process_memory_fraction(.84)
    if options.bench:
        torch.set_num_threads(3)
        benchmark(options)
    else:
        main(options)
