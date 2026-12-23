"""Train only the first look: where on a large, crowded screen to zoom in.

Phases 11 and 12 kept it as phase 9 left it, trained on screens of about 2 megapixels. On large desktops its best guess
is right 44% of the time and its three places hold the target 89% of the time. Here a question sees every tile and
learns the exact probability that its click lands, among its tiles and the most tempting others. The close-up side is not touched, nor are the tiles themselves.
`--mode smoke` trains a few of the largest screens for time and memory.
"""
import argparse
import json
import math
import random
import time

import torch

from phase11_data import checks, mix
from phase11_train import OUT, atomic, check, ready, state_of
from phase9_train import ahead, read
from tile_pointer import layout
from innerzoom import DETAIL
from zoom_pointer import around, shown

SHARES = dict(desks=.4,glyphs4k=.1,molmo4k=.15,apps=.2,click=.15)


@torch.no_grad()
def scan(p,sets,every=3):
    """The first look alone, on every third held-out screen: best guess right, and target inside one of three places."""
    p.new.eval()
    out = {}
    for name in ("small","big"):
        groups = [g for k,some in sets.items() if (k=="big")==(name=="big") for g in some][::every]
        first = held = n = 0
        for g in groups:
            p.look(read(g))
            size,views = p.rects[0][2:],list(range(len(p.rects)))
            for t,b in g["targets"]:
                o = p.logits(t,views)
                ranked,best = p.points(o,views),int(o[2].argmax())
                top = next((q for q in ranked if q[2]==best),ranked[0])
                x,y = top[0]
                first += b[0]<=x<=b[2] and b[1]<=y<=b[3]
                cx,cy = (b[0]+b[2])/2*size[0],(b[1]+b[3])/2*size[1]
                held += any(r[0]<=cx<r[2] and r[1]<=cy<r[3] for r in (around(size,q[0]) for q in p.distinct([top,*ranked],size)))
                n += 1
        out[name] = dict(first=int(first),places=int(held),n=n)
    p.new.train()
    return out


def step(p,g,image,args,share,totals):
    p.look(image)
    every,size = list(range(len(p.rects))),p.rects[0][2:]
    picks = g["targets"][:args.labels]
    for label,box in picks:
        views = every
        if len(every)>args.tiles:               # The target's tiles and the ones it finds most tempting
            with torch.no_grad():
                seen = p.logits(label,every)[2]
            part = [shown(r,tuple(box),size)[1] for r in p.rects]
            hold = sorted((v for v in every[1:] if part[v]>=.6),key=lambda v:-part[v])[:3]
            rest = [v for v in seen.argsort(descending=True).tolist() if v and v not in hold]
            views = [0,*hold,*rest][:args.tiles]
        loss,good,choose = p.reward_loss(p.logits(label,views),tuple(box),views)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        (loss*share/len(picks)).backward()
        totals["loss"] += loss.item()
        totals["reward"] += float((choose*good).sum(-1).mean())
        totals["n"] += 1
        del loss,good,choose


def main(args):
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(.86)
    rows = mix(args.seed+args.fresh,args.screens,args.labels,args.icons,shares=SHARES)
    if args.mode=="smoke":
        pieces = lambda g:len(layout(tuple(g["size"]),DETAIL))
        rows = sorted(mix(args.seed+args.fresh,1200,args.labels,args.icons,shares=SHARES),key=pieces)[-3:]+rows[:9]
    folder = OUT/args.name
    folder.mkdir(parents=True,exist_ok=True)
    p = ready(args.init)
    for q in [*p.net.model.net.parameters(),*p.eyes.parameters(),*(q for m in p.late.values() for q in m.parameters())]:
        q.requires_grad_(False)
    params = [*p.new.parameters(),*p.net.probes.parameters(),*p.net.spatial.parameters()]
    for q in params:
        q.requires_grad_(True)
    opt = torch.optim.AdamW(params,lr=args.lr,weight_decay=.01)
    steps = max(1,len(rows)//args.accumulate)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,lambda s:min(1,(s+1)/20)*(.05+.475*(1+math.cos(math.pi*min(1,s/steps)))))
    sets,log = checks(),dict(args={k:str(v) for k,v in vars(args).items()},scans=[],checks=[])
    def look(i):
        t = time.time()
        log["scans"].append(dict(screen=i,**scan(p,sets)))
        atomic(folder/"log.json",log)
        print("SCAN",log["scans"][-1],"seconds %.0f"%(time.time()-t),flush=True)
    if args.mode=="train":
        look(0)
    zero = lambda:dict(loss=0.,reward=0.,n=0)
    totals,start,skipped = zero(),time.time(),0
    for i,(g,image) in enumerate(ahead(rows),1):
        try:
            step(p,g,image,args,1/args.accumulate,totals)
        except torch.OutOfMemoryError:          # One oversized screen must not end a run; its part gradient goes too
            skipped += 1
            print("SKIPPED",i,"pieces",len(p.rects),"total",skipped,flush=True)
            if skipped>max(5,i*.03):
                raise
            opt.zero_grad(set_to_none=True)
            p.state = p.screen = None
            torch.cuda.empty_cache()
        if i%args.accumulate==0:
            if any(q.grad is not None for q in params):
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
        if i%25==0 or i==len(rows) or args.mode=="smoke":
            n = max(1,totals["n"])
            print(i,"/",len(rows),"loss %.3f reward %.3f"%(totals["loss"]/n,totals["reward"]/n),"pieces",len(p.rects),
                  "min %.1f"%((time.time()-start)/60),"peak %.1f"%(torch.cuda.max_memory_allocated()/2**30),flush=True)
            totals = zero()
        if args.mode=="train" and (i%args.scan==0 or i==len(rows)):
            look(i)
            torch.save(state_of(p,screen=i),folder/"last.pt")
    if args.mode=="train":
        log["checks"].append(dict(screen=len(rows),**check(p,sets)))
        atomic(folder/"log.json",log)
        print("CHECK",log["checks"][-1],flush=True)
    print("DONE",args.name,flush=True)


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--mode",choices=("train","smoke"),default="train")
    a.add_argument("--init",default="D:/nyx_data/phase12/keep/own3-219.pt")
    a.add_argument("--screens",type=int,default=1200)
    a.add_argument("--labels",type=int,default=5)
    a.add_argument("--icons",type=float,default=.5)
    a.add_argument("--tiles",type=int,default=7)
    a.add_argument("--accumulate",type=int,default=2)
    a.add_argument("--scan",type=int,default=300)
    a.add_argument("--lr",type=float,default=5e-5)
    a.add_argument("--seed",type=int,default=23)
    a.add_argument("--fresh",type=int,default=13)
    torch.set_num_threads(3)
    main(a.parse_args())
