"""Train both looks together, for long: the scan proposes, and the close-up side practises on what it proposes now.

Each screen is read once. A question first scans every tile without learning, which gives its three places. The scan
then learns on the target's tiles and the most tempting others, and the close-up side on those three places.
Everything is resumable: `--resume` continues from last.pt with the optimizer. `--mode smoke` checks time and memory.
"""
import argparse
import json
import math
import random
import time

import torch

from innerzoom import DETAIL
from phase11_data import checks, mix
from phase11_train import atomic, check, ready, state_of
from phase10_data import DATA
from phase10_train import RESULTS
from phase12_first import scan
from phase9_train import ahead
from tile_pointer import layout
from zoom_pointer import around, jittered, shown

OUT,SAVE = RESULTS/"nyx_phase11",DATA/"phase12"
SHARES = dict(desks=.25,glyphs4k=.08,glyphs=.07,molmo4k=.1,molmo=.1,apps=.2,gta=.05,click=.15)


def step(p,g,image,args,rng,share,totals):
    p.look(image)
    every,size = list(range(len(p.rects))),p.rects[0][2:]
    picks,own = [(t,tuple(b)) for t,b in g["targets"][:args.labels]],[]
    for label,box in picks:
        with torch.no_grad():
            out = p.logits(label,every)
            ranked,best = p.points(out,every),int(out[2].argmax())
            top = next((q for q in ranked if q[2]==best),ranked[0])
            own.append([around(size,q[0]) for q in p.distinct([top,*ranked],size)])
        views = every
        if len(every)>args.tiles:
            part = [shown(r,box,size)[1] for r in p.rects]
            hold = sorted((v for v in every[1:] if part[v]>=.6),key=lambda v:-part[v])[:3]
            views = [0,*hold,*(v for v in out[2].argsort(descending=True).tolist() if v and v not in hold)][:args.tiles]
        del out
        loss,_,_ = p.reward_loss(p.logits(label,views),box,views)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite scan loss")
        (loss*share/len(picks)).backward()
        totals["scan"] += loss.item()
        del loss
    rects,spots = [],[]
    for (_,box),some in zip(picks,own):
        shows = [shown(r,box,size)[1]>=.6 for r in some]
        totals["found"] += any(shows)
        if not any(shows):
            some = some[:2]+[jittered(size,box,rng)]
        elif rng.random()<args.move:
            some = [jittered(size,box,rng) if i==shows.index(True) else r for i,r in enumerate(some)]
        spots.append(list(range(len(rects)+1,len(rects)+1+len(some))))
        rects += some
    if len(every)>10:
        torch.cuda.empty_cache()
    p.zoom(rects,keep=False,learn=True,again=1)
    for (label,box),views in zip(picks,spots):
        rng.shuffle(views)
        views = [0,*views]
        loss,good,choose = p.reward_loss(p.logits(label,views),box,views)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite close-up loss")
        (loss*share/len(picks)).backward()
        totals["loss"] += loss.item()
        totals["reward"] += float((choose*good).sum(-1).mean())
        totals["n"] += 1
        del loss,good,choose
    p.backward_eyes()


def main(args):
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(.86)
    rows = mix(args.seed+args.fresh,args.screens,args.labels,args.icons,shares=SHARES)
    if args.mode=="smoke":
        pieces = lambda g:len(layout(tuple(g["size"]),DETAIL))
        rows = sorted(rows,key=pieces)[-3:]+rows[:9]
    folder = SAVE/args.name
    for f in (folder,OUT/args.name):
        f.mkdir(parents=True,exist_ok=True)
    p = ready(args.init)
    first = [*p.new.parameters(),*p.net.probes.parameters(),*p.net.spatial.parameters()]
    late = [q for m in p.late.values() for q in m.parameters()]
    for q in p.net.model.net.parameters():
        q.requires_grad_(False)
    groups = [dict(params=first,lr=args.scan_lr),dict(params=late,lr=args.lr),dict(params=list(p.eyes.parameters()),lr=args.lr*2.5)]
    params = [q for g in groups for q in g["params"]]
    for q in params:
        q.requires_grad_(True)
    opt = torch.optim.AdamW(groups,weight_decay=.01)
    steps = max(1,len(rows)//args.accumulate)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,lambda s:min(1,(s+1)/40)*(.05+.475*(1+math.cos(math.pi*min(1,s/steps)))))
    sets,log,done,skipped = checks(),dict(args={k:str(v) for k,v in vars(args).items()},scans=[],checks=[]),0,0
    if args.resume:
        ck = torch.load(folder/"last.pt",map_location="cuda",weights_only=True)
        p.new.load_state_dict(ck["new"])
        p.net.probes.load_state_dict(ck["probes"])
        p.net.spatial.load_state_dict(ck["spatial"])
        p.eyes.load_state_dict(ck["eyes"])
        for k,m in p.late.items():
            m.load_state_dict(ck["late"][k])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        done,log = ck["screen"],json.loads((OUT/args.name/"log.json").read_text())
        del ck
    if args.mode=="train":
        atomic(OUT/args.name/"log.json",log)
    def save(name,i,**more):
        torch.save(state_of(p,screen=i,**more),folder/(name+".part"))
        (folder/(name+".part")).replace(folder/(name+".pt"))
    def test(i,full):
        log["scans"].append(dict(screen=i,**scan(p,sets)))
        print("SCAN",log["scans"][-1],flush=True)
        if full:
            log["checks"].append(dict(screen=i,**check(p,sets)))
            if log["checks"][-1]["hits"]>=max(c["hits"] for c in log["checks"]):
                save("best",i)
            print("CHECK",log["checks"][-1],flush=True)
        atomic(OUT/args.name/"log.json",log)
        torch.cuda.empty_cache()
    zero = lambda:dict(loss=0.,reward=0.,scan=0.,found=0,n=0)
    totals,start,rng = zero(),time.time(),random.Random(args.seed+1+done)
    for i,(g,image) in enumerate(ahead(rows[done:]),done+1):
        try:
            step(p,g,image,args,rng,1/args.accumulate,totals)
        except torch.OutOfMemoryError:          # One oversized screen must not end a run; its part gradient goes too
            skipped += 1
            print("SKIPPED",i,"size",g["size"],"total",skipped,flush=True)
            if skipped>max(5,(i-done)*.03):
                raise
            opt.zero_grad(set_to_none=True)
            p.state = p.screen = p.saved = None
            p.again = []
            torch.cuda.empty_cache()
        if i%args.accumulate==0:
            if any(q.grad is not None for q in params):
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
        if i%25==0 or i==len(rows) or args.mode=="smoke":
            n = max(1,totals["n"])
            print(i,"/",len(rows),"loss %.3f reward %.3f scan %.3f found %.2f"%tuple(totals[k]/n for k in ("loss","reward","scan","found")),
                  "min %.1f"%((time.time()-start)/60),"peak %.1f"%(torch.cuda.max_memory_allocated()/2**30),flush=True)
            totals = zero()
        if args.mode=="train":
            if i%200==0 or i==len(rows):
                save("last",i,opt=opt.state_dict(),sched=sched.state_dict())
            if i%args.check==0 or i==len(rows):
                test(i,True)
    print("DONE",args.name,flush=True)


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--mode",choices=("train","smoke"),default="train")
    a.add_argument("--init",default="D:/nyx_data/phase12/keep/own3-219.pt")
    a.add_argument("--resume",action="store_true")
    a.add_argument("--screens",type=int,default=6000)
    a.add_argument("--labels",type=int,default=3)
    a.add_argument("--icons",type=float,default=.4)
    a.add_argument("--move",type=float,default=.3)
    a.add_argument("--tiles",type=int,default=7)
    a.add_argument("--accumulate",type=int,default=4)
    a.add_argument("--check",type=int,default=1500)
    a.add_argument("--lr",type=float,default=3e-5)
    a.add_argument("--scan-lr",type=float,default=5e-5)
    a.add_argument("--seed",type=int,default=23)
    a.add_argument("--fresh",type=int,default=14)
    torch.set_num_threads(3)
    main(a.parse_args())
