"""Phase 10: a cleaner data mix, and close-up reading that learns. Starts from a phase 9 checkpoint."""
import argparse
import json
import math
from pathlib import Path
import random
import time

import torch

from eye_pointer import EyePointer
from innerzoom import engine, inside
from phase10_data import held, visits
from phase8_tiles import pro
from phase8_train import held_rows, some_views
from phase9_train import WRONG, ahead, score
from region_data import atomic
from share_pointer import trim
from zoom_pointer import around, jittered


RESULTS = Path(__file__).resolve().parents[1]/"results"
OUT = RESULTS/"nyx_phase10"


def state_of(p,**more):
    return dict(new=p.new.state_dict(),eyes=p.eyes.state_dict(),probes=p.net.probes.state_dict(),
                spatial=p.net.spatial.state_dict(),**more)


def load(p,path):
    ck = torch.load(path,map_location="cuda",weights_only=True)
    p.new.load_state_dict(ck["new"])
    p.net.probes.load_state_dict(ck["probes"])
    p.net.spatial.load_state_dict(ck["spatial"])
    if "eyes" in ck:
        p.eyes.load_state_dict(ck["eyes"])


PEAKS = {}


def mark(name):
    """Highest memory of each stage, for the probe."""
    if PEAKS is not None:
        PEAKS[name] = max(PEAKS.get(name,0),round(torch.cuda.max_memory_allocated()/2**30,1))
        torch.cuda.reset_peak_memory_stats()


def step(p,g,image,args,rng,share,totals):
    """One screen: the tile questions, then the close-up questions, then the close-ups themselves."""
    p.look(image)
    size = p.rects[0][2:]
    picks = [(t,tuple(b)) for t,b in g["targets"][:args.labels]]
    share = share/len(picks)
    right,wrong = [],[]
    for label,box in picks:
        views = some_views(p.rects,box,rng,args.tiles) or list(range(len(p.rects)))
        out = p.logits(label,views)
        loss,good,choose = p.reward_loss(out,box,views)
        guesses = [q for q in p.points(tuple(t.detach() for t in out),views) if not inside(q[0],box)]
        wrong.append([around(size,q[0]) for q in p.distinct(guesses,size,args.wrong)])
        (loss*share).backward()
        totals[0] += loss.item()
        totals[1] += float((choose*good).sum(-1).mean())
        right.append(jittered(size,box,rng))
        del out,loss
    mark("tiles")
    numbers = p.zoom(right+[r for some in wrong for r in some],batch=args.batch,keep=False,learn=args.eyes)
    spare = iter(numbers[len(right):])
    traps = [[next(spare) for _ in some] for some in wrong]
    for j,(label,box) in enumerate(picks):
        own = [numbers[j],*traps[j]][:args.views]
        rest = [n for n in numbers if n not in own]
        views = own+rng.sample(rest,min(len(rest),args.views-len(own)))
        rng.shuffle(views)
        views = [0,*views]
        loss,good,choose = p.reward_loss(p.logits(label,views),box,views)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        (loss*share).backward()
        totals[2] += loss.item()
        totals[3] += float((choose*good).sum(-1).mean())
        totals[4] += 1
        del loss
    mark("questions")
    if args.eyes:
        p.backward_eyes()
        mark("eyes")


def groups_of(p,args):
    for q in p.net.model.net.parameters():
        q.requires_grad_(False)
    heads = [*p.net.probes.parameters(),*p.net.spatial.parameters()]
    for q in heads:
        q.requires_grad_(True)
    out = [dict(params=list(p.new.parameters()),lr=args.lr),dict(params=heads,lr=args.lr*.3)]
    if args.eyes:
        out.append(dict(params=list(p.eyes.parameters()),lr=args.eye_lr))
    return out


def train(args):
    torch.manual_seed(args.seed)
    rows = visits(args.seed,args.screens,args.labels)
    folder = OUT/args.name
    folder.mkdir(parents=True,exist_ok=True)
    p = EyePointer(trim(engine()))
    groups = groups_of(p,args)
    load(p,args.init)
    params = [q for g in groups for q in g["params"]]
    opt = torch.optim.AdamW(groups,weight_decay=.01)
    steps = max(1,len(rows)//args.accumulate)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,lambda s:min(1,(s+1)/20)*(.05+.475*(1+math.cos(math.pi*min(1,s/steps)))))
    log = dict(args={k:str(v) for k,v in vars(args).items()},checks=[])
    start,rng,totals = time.time(),random.Random(args.seed+1),[0.]*5
    checks = [held_rows(h) for h in held(args.seed)]
    def check(i):
        parts = [score(p,c)[0] for c in checks]
        report = dict(screen=i,hits=sum(r["hits"] for r in parts),n=sum(r["n"] for r in parts),
                      requests=f'{parts[0]["hits"]}/{parts[0]["n"]}',request_icons=parts[0]["icons"],
                      hand_icons=f'{parts[1]["hits"]}/{parts[1]["n"]}',picked=[r["picked"] for r in parts],
                      covered=[r["covered"] for r in parts],minutes=round((time.time()-start)/60,1))
        log["checks"].append(report)
        torch.save(state_of(p,screen=i),folder/"last.pt")
        if report["hits"]>=max(c["hits"] for c in log["checks"]):
            torch.save(state_of(p,screen=i),folder/"best.pt")
        atomic(folder/"log.json",log)
        print("CHECK",report,flush=True)
    if not args.skip_first:
        check(0)
    for i,(g,image) in enumerate(ahead(rows),1):
        step(p,g,image,args,rng,1/args.accumulate,totals)
        if i%args.accumulate==0:
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
        if i%25==0 or i==len(rows):
            n = totals[4]
            print(i,"/",len(rows),"tiles loss %.3f reward %.3f | zoom loss %.3f reward %.3f"%tuple(t/n for t in totals[:4]),
                  "min %.1f"%((time.time()-start)/60),"peaks",dict(PEAKS),flush=True)
            totals = [0.]*5
        if i%args.check==0 or i==len(rows):
            check(i)
    print("DONE",args.name,flush=True)


def bench(args):
    p = EyePointer(trim(engine()))
    load(p,args.init)
    rows = ((r["image"],lambda im=im:im,r["label"],r["box"]) for im,r in pro(args.every))
    report,trace = score(p,rows)
    kinds = {(r["image"],r["label"]):r["ui_type"] for r in json.loads(
        next((RESULTS/"screenspot_pro").glob("*/manifest.json")).read_bytes())}
    for kind in ("icon","text"):
        hit = [r["hit"] for r in trace if kinds[(r["image"],r["label"])]==kind]
        report[kind] = f"{sum(hit)}/{len(hit)}"
    (OUT/args.name).mkdir(parents=True,exist_ok=True)
    atomic(OUT/args.name/f"pro-every{args.every}.json",dict(report=report,trace=trace))
    print("BENCH",args.name,report,flush=True)


def probe(args):
    """Same answers before training, live gradients, and a loss that falls on two repeated screens."""
    p = EyePointer(trim(engine()))
    groups = groups_of(p,args)
    load(p,args.init)
    rows = visits(args.seed,40,args.labels)[:2]
    images = [im for _,im in ahead(rows)]
    p.look(images[0])
    size = p.rects[0][2:]
    box = tuple(rows[0]["targets"][0][1])
    rects = [around(size,((box[0]+box[2])/2,(box[1]+box[3])/2)),around(size,(.3,.3))]
    with torch.no_grad():
        mine = p.zoom(rects) and p.logits(rows[0]["targets"][0][0])
        super(EyePointer,p).zoom(rects)
        old = p.logits(rows[0]["targets"][0][0])
    print("PROBE largest difference from phase 9",max(float((a-b).abs().max()) for a,b in zip(mine,old)),flush=True)
    opt = torch.optim.AdamW(groups)
    for turn in range(6):
        torch.cuda.reset_peak_memory_stats()
        totals,rng,t = [0.]*5,random.Random(5),time.time()
        for g,im in zip(rows,images):
            step(p,g,im,args,rng,.5,totals)
        torch.cuda.synchronize()
        eye = sum(float(q.grad.norm()) for q in p.eyes.parameters() if q.grad is not None)
        print("PROBE turn",turn,"zoom loss %.3f tiles %.3f"%(totals[2]/totals[4],totals[0]/totals[4]),"eye gradient %.4f"%eye,
              "sec/screen %.1f"%((time.time()-t)/2),"peaks",dict(PEAKS),"idle %.1f"%(torch.cuda.memory_allocated()/2**30),flush=True)
        PEAKS.clear()
        opt.step()
        opt.zero_grad(set_to_none=True)


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--mode",choices=("train","bench","probe"),default="train")
    a.add_argument("--init",type=Path,default=RESULTS/"nyx_phase9"/"click1"/"best.pt")
    a.add_argument("--no-eyes",dest="eyes",action="store_false",help="control: same data, frozen close-ups")
    a.add_argument("--screens",type=int,default=500)
    a.add_argument("--labels",type=int,default=4)
    a.add_argument("--wrong",type=int,default=1)
    a.add_argument("--views",type=int,default=4)
    a.add_argument("--batch",type=int,default=2,help="close-ups read at once")
    a.add_argument("--tiles",type=int,default=5,help="views per first-look question")
    a.add_argument("--accumulate",type=int,default=2)
    a.add_argument("--check",type=int,default=250)
    a.add_argument("--every",type=int,default=5)
    a.add_argument("--lr",type=float,default=5e-5)
    a.add_argument("--eye-lr",type=float,default=1e-4)
    a.add_argument("--seed",type=int,default=23)
    a.add_argument("--skip-first",action="store_true")
    options = a.parse_args()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.88)
    dict(train=train,bench=bench,probe=probe)[options.mode](options)
