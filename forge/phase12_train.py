"""Phase 12: train much more of the 4B, for the first look and the close-ups.

As in phase 11, each question practises on the pointer's own proposals. The first look now learns too, so its
proposals are worked out fresh on every screen. Weights are saved on NYX_DATA, because F: is nearly full.
`--mode smoke` checks equality at step 0, memory, gradients, time per screen, and that a repeated screen is learned.
"""
import argparse
import json
import math
from pathlib import Path
import random
import time

import torch

from deep_pointer import DeepPointer
from fast_attention import quick
from innerzoom import engine
from phase10_data import DATA
from phase10_train import PEAKS, RESULTS, load, mark
from phase11_data import checks, mix
from phase11_train import check, propose
from phase8_tiles import pro
from phase8_train import held_rows, some_views
from phase9_train import ahead, score
from region_data import atomic
from share_pointer import trim
from zoom_pointer import jittered, shown


OUT,SAVE = RESULTS/"nyx_phase12",DATA/"phase12"
START = RESULTS/"nyx_phase11"/"own3"/"best.pt"


def ready(init,hold=24,wide=16):
    p = DeepPointer(quick(trim(engine())))
    load(p,init)
    p.hold = hold
    p.split()
    ck = torch.load(init,map_location="cuda",weights_only=True)
    for k,m in p.late.items():
        if "late" in ck:
            m.load_state_dict(ck["late"][k])
    p.deepen(first=wide if "wide" not in ck else next(iter(ck["wide"].values())).size(0))
    if "deep" in ck:
        p.deep.load_state_dict(ck["deep"])
        p.wide.load_state_dict(ck["wide"])
    return p


def state_of(p,**more):
    return dict(new=p.new.state_dict(),eyes=p.eyes.state_dict(),probes=p.net.probes.state_dict(),
                spatial=p.net.spatial.state_dict(),late={k:m.state_dict() for k,m in p.late.items()},
                deep=p.deep.state_dict(),wide=p.wide.state_dict(),**more)


def groups_of(p,args):
    for q in p.net.model.net.parameters():
        q.requires_grad_(False)
    first = [*p.new.parameters(),*p.net.probes.parameters(),*p.net.spatial.parameters()]
    late = [q for m in p.late.values() for q in m.parameters()]
    groups = [(first,args.lr*.5),(late,args.lr),(list(p.eyes.parameters()),args.deep_lr*.5),
              (list(p.deep.parameters()),args.deep_lr),(list(p.wide.parameters()),args.deep_lr*.5)]
    for some,_ in groups:
        for q in some:
            q.requires_grad_(True)
    return [dict(params=some,lr=lr) for some,lr in groups]


def step(p,g,image,args,rng,share,totals,first=True):
    picks = [(t,tuple(b)) for t,b in g["targets"][:args.labels]]
    p.study(image)
    size,own = p.rects[0][2:],[propose(p,t) for t,_ in picks]
    mark("look")
    if first:
        p.listen()
        used = set()
        for label,box in picks:
            views = some_views(p.rects,box,rng,args.tiles) or list(range(len(p.rects)))
            loss,good,choose = p.reward_loss(p.logits(label,views),box,views)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite first-look loss")
            (loss*share*args.first_share/len(picks)).backward()
            totals["first"] += loss.item()
            totals["nf"] += 1
            used.update(views)
            del loss,good,choose
        mark("first questions")
        p.backward_tiles(used)
        mark("tiles")
    p.tiles = []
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
    p.zoom(rects,keep=False,learn=True,again=1)
    for (label,box),views in zip(picks,spots):
        rng.shuffle(views)
        views = [0,*views]
        loss,good,choose = p.reward_loss(p.logits(label,views),box,views)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        (loss*share/len(picks)).backward()
        totals["loss"] += loss.item()
        totals["reward"] += float((choose*good).sum(-1).mean())
        totals["n"] += 1
        del loss,good,choose
    mark("questions")
    p.backward_eyes()
    mark("close-ups")


ZERO = dict(loss=0.,reward=0.,first=0.,n=0,nf=0,found=0)


def train(args):
    torch.manual_seed(args.seed)
    rows = mix(args.seed+args.fresh,args.screens,args.labels,args.icons)
    folder = SAVE/args.name
    for f in (folder,OUT/args.name):
        f.mkdir(parents=True,exist_ok=True)
    p = ready(args.init,args.hold,args.wide)
    groups = groups_of(p,args)
    params = [q for g in groups for q in g["params"]]
    print("TRAINABLE %.1fM"%(sum(q.numel() for q in params)/1e6),flush=True)
    opt = torch.optim.AdamW(groups,weight_decay=.01)
    steps = max(1,len(rows)//args.accumulate)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,lambda s:min(1,(s+1)/40)*(.05+.475*(1+math.cos(math.pi*min(1,s/steps)))))
    skipped = 0
    sets,log = checks(),dict(args={k:str(v) for k,v in vars(args).items()},checks=[])
    start,rng,totals = time.time(),random.Random(args.seed+1),dict(ZERO)
    for i,(g,image) in enumerate(ahead(rows),1):
        try:
            step(p,g,image,args,rng,1/args.accumulate,totals,i%args.first_every==0)
        except torch.cuda.OutOfMemoryError:     # One oversized screen must not end a night. Its half gradient goes too.
            skipped += 1
            print("SKIPPED",i,"tiles",len(p.rects),"total",skipped,flush=True)
            if skipped>max(5,i*.03):
                raise
            opt.zero_grad(set_to_none=True)
            p.state = p.screen = p.saved = None
            p.tiles,p.again = [],[]
            torch.cuda.empty_cache()
            continue
        if i%args.accumulate==0:
            if any(q.grad is not None for q in params):
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
        if i%25==0 or i==len(rows):
            n = max(1,totals["n"])
            print(i,"/",len(rows),"loss %.3f reward %.3f first %.3f found %.2f"%(
                totals["loss"]/n,totals["reward"]/n,totals["first"]/max(1,totals["nf"]),totals["found"]/n),
                "min %.1f"%((time.time()-start)/60),"peaks",dict(PEAKS),flush=True)
            PEAKS.clear()
            totals = dict(ZERO)
            torch.cuda.empty_cache()            # Blocks of many sizes pile up otherwise
        if i%100==0:
            torch.save(state_of(p,screen=i),folder/"last.part")
            (folder/"last.part").replace(folder/"last.pt")
        if i%args.check==0 or i==len(rows):
            torch.save(state_of(p,screen=i),folder/"last.pt")
            log["checks"].append(dict(screen=i,minutes=round((time.time()-start)/60,1),**check(p,sets)))
            if log["checks"][-1]["hits"]>=max(c["hits"] for c in log["checks"]):
                torch.save(state_of(p,screen=i),folder/"best.pt")
            atomic(OUT/args.name/"log.json",log)
            print("CHECK",log["checks"][-1],flush=True)
            p.state = p.screen = p.saved = None
            torch.cuda.empty_cache()
    print("DONE",args.name,flush=True)


def bench(args):
    p = ready(args.init)
    report,trace = score(p,((r["image"],lambda im=im:im,r["label"],r["box"]) for im,r in pro(args.every)))
    kinds = {(r["image"],r["label"]):r["ui_type"] for r in json.loads(
        next((RESULTS/"screenspot_pro").glob("*/manifest.json")).read_bytes())}
    for kind in ("icon","text"):
        hit = [r["hit"] for r in trace if kinds[(r["image"],r["label"])]==kind]
        report[kind] = f"{sum(hit)}/{len(hit)}"
    (OUT/args.name).mkdir(parents=True,exist_ok=True)
    atomic(OUT/args.name/f"pro-every{args.every}.json",dict(report=report,trace=trace))
    print("BENCH",args.name,report,flush=True)


def smoke(args):
    rows = mix(args.seed+args.fresh,args.screens,args.labels,args.icons)[51:66:4]     # Where the first night run ran out
    p = ready(args.init,args.hold,args.wide)
    groups = groups_of(p,args)
    images = [im for _,im in ahead(rows)]
    label = rows[0]["targets"][0][0]
    with torch.no_grad():
        from contextlib import nullcontext
        p.look(images[0])
        out = p.logits(label,[0,1])
        p.screen,p._seeing = None,nullcontext       # The same screen without any new branch
        p.look(images[0])
        old = p.logits(label,[0,1])
        del p._seeing
        print("SMOKE largest first-look change at step 0",
              max(float((x-y).abs().max()) for x,y in zip(out,old)),flush=True)
    opt = torch.optim.AdamW(groups,weight_decay=.01)
    for turn in range(args.turns):
        torch.cuda.reset_peak_memory_stats()
        totals,rng,t = dict(ZERO),random.Random(5),time.time()
        for g,im in zip(rows,images):
            step(p,g,im,args,rng,1/len(rows),totals)
        torch.cuda.synchronize()
        size = lambda m:sum(float(q.grad.norm()) for q in m.parameters() if q.grad is not None)
        print("SMOKE turn",turn,"loss %.3f first %.3f"%(totals["loss"]/totals["n"],totals["first"]/totals["nf"]),
              "gradients deep %.3f wide %.3f"%(size(p.deep),size(p.wide)),"sec/screen %.1f"%((time.time()-t)/len(rows)),
              "tiles",len(p.rects),"peaks",dict(PEAKS),"held %.1f"%(torch.cuda.memory_allocated()/2**30),flush=True)
        PEAKS.clear()
        torch.nn.utils.clip_grad_norm_([q for g in groups for q in g["params"]],1.,error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--mode",choices=("train","bench","smoke"),default="train")
    a.add_argument("--init",type=Path,default=START)
    a.add_argument("--screens",type=int,default=3600)
    a.add_argument("--labels",type=int,default=3)
    a.add_argument("--icons",type=float,default=.3)
    a.add_argument("--move",type=float,default=.3)
    a.add_argument("--tiles",type=int,default=4,help="views per first-look question")
    a.add_argument("--first-every",type=int,default=2,help="the first look learns on every n-th screen")
    a.add_argument("--first-share",type=float,default=1.)
    a.add_argument("--accumulate",type=int,default=2)
    a.add_argument("--hold",type=int,default=18)
    a.add_argument("--check",type=int,default=600)
    a.add_argument("--every",type=int,default=5)
    a.add_argument("--turns",type=int,default=4)
    a.add_argument("--lr",type=float,default=2e-5)
    a.add_argument("--wide",type=int,default=16,help="rank of the first look's own branches")
    a.add_argument("--deep-lr",type=float,default=1e-4)
    a.add_argument("--seed",type=int,default=23)
    a.add_argument("--fresh",type=int,default=5)
    options = a.parse_args()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.92)
    dict(train=train,bench=bench,smoke=smoke)[options.mode](options)
