"""Train look, propose, zoom, decide on the exact click-in-box reward. Starts from a phase 8 checkpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch

from innerzoom import engine, inside
from phase8_data import ROOT as CUA
from phase8_tiles import pro
from phase8_train import OUT as SHARE, held_rows, pools, read, some_views
from region_data import atomic
from share_pointer import trim
from zoom_pointer import ZoomPointer, around, jittered


OUT = Path(__file__).resolve().parents[1]/"results"/"nyx_phase9"
WRONG = 2       # Of the model's own mistakes, shown as close-ups per target


def rows_for(seed,fresh):
    """Phase 8's screens plus the later download. The same 40 screens stay held out."""
    rows,held = pools(seed)
    more = CUA/"more.json"
    if fresh and more.exists():
        rows += [dict(g,path=str(CUA/(g["image"]+".png"))) for g in json.loads(more.read_bytes())["groups"]]
    keep = {g["image"] for g in held}
    rows = [g for g in rows if g["image"] not in keep]
    random.Random(seed+2).shuffle(rows)
    return rows,held


def worded(name):
    """Screens whose names were rewritten as requests. Checks use the requests, as people do."""
    load = lambda n:[dict(g,path=str(CUA/(g["image"]+".png"))) for g in
                     json.loads((CUA/"words"/(n+".json")).read_bytes())["groups"]]
    rows,held = load(name),load("held")
    for g in rows:
        g["targets"] = [((name,text),box) for name,box,text in g["targets"]]
    for g in held:
        g["targets"] = [(text or name,box) for name,box,text in g["targets"]]
    if {g["image"] for g in rows}&{g["image"] for g in held}:
        raise ValueError("Held-out screen in training")
    return rows,held


def ahead(rows,n=4):
    """Decode the next screens on other threads, so the GPU does not wait for the disk."""
    with ThreadPoolExecutor(n) as pool:
        jobs = [pool.submit(read,g) for g in rows[:n]]
        for i,g in enumerate(rows):
            image = jobs.pop(0).result()
            if i+n<len(rows):
                jobs.append(pool.submit(read,rows[i+n]))
            yield g,image


def spoken(label,box,rng):
    """People ask for things; interfaces only name them. Vary the wording, never the target."""
    if isinstance(label,(tuple,list)):
        name,text = label
        return text if text and rng.random()<.75 else name
    if rng.random()<.6:
        return label
    text = rng.choice(("click {}","click on {}","open {}","select {}","choose {}","the {} option","{} button",
                       "find {}","go to {}","press the {} control")).format(label)
    x,y = (box[0]+box[2])/2,(box[1]+box[3])/2
    if rng.random()<.3 and (x<.3 or x>.7) and (y<.3 or y>.7):
        text += f" at the {'top' if y<.5 else 'bottom'} {'left' if x<.5 else 'right'}"
    return text[:200]


def small(size,box):
    """Icon-shaped: small and roughly square on screen."""
    w,h = (box[2]-box[0])*size[0],(box[3]-box[1])*size[1]
    return .55<=w/h<=1.8 and w*h/size[0]/size[1]<=.0015


@torch.no_grad()
def score(pointer,rows,k=3,sure=None,clock=False):
    """rows: (image key, image loader, label, box). Labels are only used to mark the answer."""
    pointer.new.eval()
    last,out,looks = None,[],[]
    for key,load,label,box in rows:
        if key!=last:
            image = load()
            torch.cuda.synchronize()
            t = time.perf_counter()
            pointer.look(image)
            torch.cuda.synchronize()
            looks.append((time.perf_counter()-t)*1000)
            last = key
        t = time.perf_counter()
        r = pointer.click(label,k,sure)
        torch.cuda.synchronize()
        ms = (time.perf_counter()-t)*1000
        size = pointer.rects[0][2:]
        x,y = (box[0]+box[2])/2*size[0],(box[1]+box[3])/2*size[1]
        near = [q[0]<=x<q[2] and q[1]<=y<q[3] for q in (around(size,p) for p in r["places"])]
        out.append(dict(image=key,label=label,box=list(box),hit=inside(r["xy"],box),first_hit=inside(r["first"],box),
                        icon=small(size,box),covered=any(near),picked=bool(near) and near[r["pick"]],ms=ms,**r))
    pointer.new.train()
    n = len(out)
    icons = [r["hit"] for r in out if r["icon"]]
    pct = lambda name:round(100*sum(bool(r[name]) for r in out)/n,1)
    return dict(n=n,hits=sum(r["hit"] for r in out),rate=pct("hit"),first=pct("first_hit"),covered=pct("covered"),
                icons=f"{sum(icons)}/{len(icons)}",
                picked=pct("picked"),zoomed=pct("zoomed"),click_ms=round(statistics.median(r["ms"] for r in out)),
                look_ms=round(statistics.median(looks))),out


def restore(pointer,path):
    ck = torch.load(path,map_location="cuda",weights_only=True)
    pointer.new.load_state_dict(ck["new"])
    pointer.net.probes.load_state_dict(ck["probes"])
    pointer.net.spatial.load_state_dict(ck["spatial"])
    return ck


def train(args):
    torch.manual_seed(args.seed)
    if args.click:
        from phase9_click import split
        parts = split(args.seed)
        rows,held = parts["train"],parts["held"]
        if args.icons:
            from phase9_icons import visits
            rows = visits(args.seed,args.screens,args.labels)
        args.held = len(held)
    else:
        rows,held = worded(args.words) if args.words else rows_for(args.seed,not args.old)
    rows = rows[args.skip:args.skip+args.screens]
    held = held[:args.held]
    folder = OUT/args.name
    folder.mkdir(parents=True,exist_ok=True)
    pointer = ZoomPointer(trim(engine()),alone=args.alone)
    net = pointer.net
    restore(pointer,args.init)
    heads = [*net.probes.parameters(),*net.spatial.parameters()]
    for p in net.model.net.parameters():
        p.requires_grad_(False)
    for p in heads:
        p.requires_grad_(True)
    new = list(pointer.new.parameters())
    opt = torch.optim.AdamW([dict(params=new,lr=args.lr),dict(params=heads,lr=args.lr*.3)],weight_decay=.01)
    steps = max(1,len(rows)//args.accumulate)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,lambda s:min(1,(s+1)/40)*(.05+.475*(1+math.cos(math.pi*min(1,s/steps)))))
    log = dict(args={k:str(v) for k,v in vars(args).items()},screens=len(rows),checks=[])
    print(log,flush=True)
    start = time.time()
    totals = [0.]*5
    def check(i):
        report,_ = score(pointer,held_rows(held))
        report.update(screen=i,minutes=round((time.time()-start)/60,1))
        log["checks"].append(report)
        state = dict(new=pointer.new.state_dict(),probes=net.probes.state_dict(),spatial=net.spatial.state_dict(),
                     alone=args.alone,screen=i)
        torch.save(state,folder/"last.pt")
        if report["hits"]>=max(c["hits"] for c in log["checks"]):
            torch.save(state,folder/"best.pt")
        atomic(folder/"log.json",log)
        print("CHECK",report,flush=True)
    if args.check<=len(rows):
        check(0)
    rng = random.Random(args.seed+1)
    for i,(g,image) in enumerate(ahead(rows),1):
        pointer.look(image)
        size = pointer.rects[0][2:]
        picks = [(t if args.click else spoken(t,b,rng),b) for t,b in rng.sample(g["targets"],min(args.labels,len(g["targets"])))]
        share = 1/len(picks)/args.accumulate
        right,wrong = [],[]
        for label,box in picks:
            views = some_views(pointer.rects,box,rng) or list(range(len(pointer.rects)))
            out = pointer.logits(label,views)
            loss,good,choose = pointer.reward_loss(out,box,views)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            # The model's own confident mistakes make the most useful wrong close-ups.
            guesses = [p for p in pointer.points(tuple(t.detach() for t in out),views) if not inside(p[0],box)]
            miss = [around(size,p[0]) for p in pointer.distinct(guesses,size,WRONG)]
            (loss*share).backward()
            totals[0] += loss.item()
            totals[1] += float((choose*good).sum(-1).mean())
            right.append(jittered(size,box,rng))
            wrong.append(miss)
            del out,loss
        numbers = pointer.zoom(right+[r for some in wrong for r in some],keep=False)
        spare = iter(numbers[len(right):])
        traps = [[next(spare) for _ in some] for some in wrong]
        for j,(label,box) in enumerate(picks):
            own = [numbers[j],*traps[j]][:args.views]
            rest = [n for n in numbers if n not in own]
            views = own+rng.sample(rest,min(len(rest),args.views-len(own)))
            rng.shuffle(views)
            views = [0,*views]
            out = pointer.logits(label,views)
            loss,good,choose = pointer.reward_loss(out,box,views)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            (loss*share).backward()
            totals[2] += loss.item()
            totals[3] += float((choose*good).sum(-1).mean())
            totals[4] += 1
            del out,loss
        if i%args.accumulate==0:
            torch.nn.utils.clip_grad_norm_([*new,*heads],1.,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
        if i%50==0 or i==len(rows):
            n = totals[4]
            print(i,"/",len(rows),"tiles loss %.3f reward %.3f | zoom loss %.3f reward %.3f"%tuple(t/n for t in totals[:4]),
                  "min %.1f"%((time.time()-start)/60),"peak %.1f"%(torch.cuda.max_memory_allocated()/2**30),flush=True)
            totals = [0.]*5
        if i%args.check==0 or i==len(rows):
            check(i)
    print("DONE",args.name,max(c["hits"] for c in log["checks"]),flush=True)


def bench(args):
    """Score a finished checkpoint on ScreenSpot-Pro. Nothing here selects or tunes."""
    pointer = ZoomPointer(trim(engine()),alone=args.alone)
    restore(pointer,args.init)
    rows = ((r["image"],lambda im=im:im,r["label"],r["box"]) for im,r in pro(args.every))
    report,trace = score(pointer,rows,args.places,args.sure)
    folder = OUT/args.name
    folder.mkdir(parents=True,exist_ok=True)
    atomic(folder/f"pro-every{args.every}-k{args.places}-{args.sure or 'always'}.json",dict(report=report,trace=trace))
    print("BENCH",args.name,"every",args.every,"places",args.places,report,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--init",type=Path,default=SHARE/"share1"/"best.pt")
    p.add_argument("--alone",action="store_true")
    p.add_argument("--bench",action="store_true")
    p.add_argument("--every",type=int,default=5)
    p.add_argument("--places",type=int,default=3)
    p.add_argument("--sure",type=float)
    p.add_argument("--old",action="store_true",help="skip the later download")
    p.add_argument("--words",default="",help="rewritten labels from phase9_words")
    p.add_argument("--click",action="store_true",help="train on the Click-100k requests")
    p.add_argument("--icons",action="store_true",help="with --click: mostly icon targets from the video apps")
    p.add_argument("--screens",type=int,default=6000)
    p.add_argument("--skip",type=int,default=0)
    p.add_argument("--labels",type=int,default=4)
    p.add_argument("--views",type=int,default=4)
    p.add_argument("--held",type=int,default=40)
    p.add_argument("--accumulate",type=int,default=2)
    p.add_argument("--check",type=int,default=750)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--seed",type=int,default=23)
    options = p.parse_args()
    torch.set_num_threads(3)
    # Windows silently spills past VRAM into system RAM. Recycle cached blocks instead.
    torch.cuda.set_per_process_memory_fraction(.84)
    (bench if options.bench else train)(options)
