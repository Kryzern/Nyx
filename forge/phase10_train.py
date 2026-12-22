"""Phase 10: a cleaner data mix, and close-up reading that learns. Starts from a phase 9 checkpoint."""
import argparse
import json
import math
from pathlib import Path
import random
import time

import torch

from eye_pointer import EyePointer
from fast_attention import quick
from fast_fp8 import pick, swap
from innerzoom import engine, inside
from phase10_data import held, visits
from phase8_tiles import pro
from phase8_train import held_rows, some_views
from phase9_train import WRONG, ahead, score
from region_data import atomic, digest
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
    picks = [(t,tuple(b)) for t,b in g["targets"][:args.labels]]
    keys = [json.dumps([g["image"],t,b]) for t,b in picks]
    known = args.lock and all(k in args.guesses for k in keys)
    p.glance(image) if known else p.look(image)
    size = p.rects[0][2:]
    share = share/len(picks)
    right,wrong = [],[]
    if args.lock:                               # The first look cannot change: its wrong guesses are kept on disk.
        with torch.no_grad():
            views = list(range(len(p.rects)))
            outs = () if known else (p.logits(t,views) for t,_ in picks)      # Too many tiles to ask at once
            for key,(_,box),out in zip(keys,picks,outs):
                guesses = [q for q in p.points(out,views) if not inside(q[0],box)]
                args.guesses[key] = [around(size,q[0]) for q in p.distinct(guesses,size,args.wrong)]
            wrong = [[tuple(r) for r in args.guesses[k]] for k in keys]
            right = [jittered(size,box,rng) for _,box in picks]
    for label,box in [] if args.lock else picks:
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
    numbers = p.zoom(right+[r for some in wrong for r in some],keep=False,learn=args.eyes,again=args.batch)
    spare = iter(numbers[len(right):])
    traps = [[next(spare) for _ in some] for some in wrong]
    asked = []
    for j in range(len(picks)):
        own = [numbers[j],*traps[j]][:args.views]
        rest = [n for n in numbers if n not in own]
        views = own+rng.sample(rest,min(len(rest),args.views-len(own)))
        rng.shuffle(views)
        asked.append([0,*views])
    mark("close-ups")
    for i in range(0,len(picks),args.together):
        some,views = picks[i:i+args.together],asked[i:i+args.together]
        parts = [p.reward_loss(out,box,v) for out,(_,box),v in zip(p.many([t for t,_ in some],views),some,views)]
        loss = torch.stack([x[0] for x in parts])
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Non-finite loss")
        (loss.sum()*share).backward()
        totals[2] += loss.sum().item()
        totals[3] += float(sum((choose*good).sum(-1).mean() for _,good,choose in parts))
        totals[4] += len(some)
        del loss,parts
    mark("questions")
    if args.eyes:
        p.backward_eyes()
        mark("eyes")


def engine_for(args):
    """The pointer with the fast paths on, and any first-look guesses already saved for this checkpoint."""
    p = EyePointer(quick(trim(engine())))
    load(p,args.init)
    p.hold = args.hold
    for _,_,m in pick(p.net,args.fp8) if getattr(args,"fp8",None) else ():
        swap(m,learn=args.mode=="train")
    args.saved = OUT/"guesses"/f"{digest(args.init.read_bytes())[:16]}-{args.wrong}.json"
    args.guesses = json.loads(args.saved.read_bytes()) if args.saved.exists() else {}
    return p


def groups_of(p,args):
    for q in p.net.model.net.parameters():
        q.requires_grad_(False)
    heads = [*p.net.probes.parameters(),*p.net.spatial.parameters()]
    if args.lock:
        for q in [*p.new.parameters(),*heads]:
            q.requires_grad_(False)
        return [dict(params=list(p.eyes.parameters()),lr=args.eye_lr)]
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
    p = engine_for(args)
    groups = groups_of(p,args)
    params = [q for g in groups for q in g["params"]]
    opt = torch.optim.AdamW(groups,weight_decay=.01)
    steps = max(1,len(rows)//args.accumulate)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,lambda s:min(1,(s+1)/20)*(.05+.475*(1+math.cos(math.pi*min(1,s/steps)))))
    log = dict(args={k:str(v) for k,v in vars(args).items() if k!="guesses"},checks=[])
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
        if args.lock and (i%100==0 or i==len(rows)):
            args.saved.parent.mkdir(parents=True,exist_ok=True)
            atomic(args.saved,args.guesses)
        if i%args.check==0 or i==len(rows):
            check(i)
    print("DONE",args.name,flush=True)


def bench(args):
    p = engine_for(args)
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
    p = engine_for(args)
    groups = groups_of(p,args)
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
    a.add_argument("--batch",type=int,default=1,help="close-ups learned from at once")
    a.add_argument("--fp8",choices=("mlp","all"),help="run frozen language layers in block-scaled FP8")
    a.add_argument("--hold",type=int,default=24,help="layers kept in memory, not recomputed, while a close-up learns")
    a.add_argument("--together",type=int,default=1,help="questions asked at once; two need 13 GB")
    a.add_argument("--tiles",type=int,default=5,help="views per first-look question")
    a.add_argument("--accumulate",type=int,default=2)
    a.add_argument("--check",type=int,default=250)
    a.add_argument("--every",type=int,default=5)
    a.add_argument("--lr",type=float,default=5e-5)
    a.add_argument("--eye-lr",type=float,default=1e-4)
    a.add_argument("--seed",type=int,default=23)
    a.add_argument("--skip-first",action="store_true")
    a.add_argument("--lock",action="store_true",help="train only the close-up branches; everything else is frozen")
    options = a.parse_args()
    if options.lock and not options.eyes:
        a.error("--lock with --no-eyes leaves nothing to train")
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.88)
    dict(train=train,bench=bench,probe=probe)[options.mode](options)
