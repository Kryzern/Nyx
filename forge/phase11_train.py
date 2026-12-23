"""Phase 11: practise the real second decision.

At click time the pointer compares three close-ups of its own choosing. Phase 9 and 10 trained on the right
close-up beside one wrong guess and unrelated ones, which is easier. Here every question sees its own three
proposals. If none shows the target, the last is replaced by one that does. The objective is unchanged: the exact
probability that the final click lands. Only the close-up branches and the second-look modules train.
"""
import argparse
import json
import math
from pathlib import Path
import random
import time

import torch

from fast_attention import quick
from innerzoom import GRID, engine
from deep_pointer import DeepPointer
from late_pointer import LatePointer
from phase10_train import RESULTS, load
from phase11_data import checks, mix
from phase8_tiles import pro
from phase8_train import held_rows
from phase9_train import ahead, read, score
from region_data import atomic, digest
from share_pointer import trim
from sight_pointer import SightPointer
from zoom_pointer import around, jittered, shown


OUT = RESULTS/"nyx_phase11"


def ready(init,hold=24,deep=0,sight=0):
    """deep: rank of extra branches on every main projection, for close-ups only. A checkpoint that has them keeps them."""
    ck = torch.load(init,map_location="cpu",weights_only=True)
    if "deep" in ck:
        deep = next(iter(ck["deep"].values())).size(0)
    if "sight" in ck:
        sight = next(iter(ck["sight"].values())).size(0)
    p = (SightPointer if sight else DeepPointer if deep else LatePointer)(quick(trim(engine())))
    load(p,init)
    p.hold = hold
    p.split()
    if "late" in ck:
        for k,m in p.late.items():
            m.load_state_dict(ck["late"][k])
    if deep:
        p.deepen(close=deep,first=0)
        if "deep" in ck:
            p.deep.load_state_dict(ck["deep"])
    if sight:
        if not deep:
            p.deep = torch.nn.ModuleDict()      # The reader keeps only the branches it already has
            p.wide,p.where_all = torch.nn.ModuleDict(),{}
        p.open(rank=sight)
        if "sight" in ck:
            p.sight.load_state_dict(ck["sight"])
    return p


def state_of(p,**more):
    return dict(new=p.new.state_dict(),eyes=p.eyes.state_dict(),probes=p.net.probes.state_dict(),
                spatial=p.net.spatial.state_dict(),late={k:m.state_dict() for k,m in p.late.items()},
                **{k:getattr(p,k).state_dict() for k in ("deep","sight") if len(getattr(p,k,()))},**more)


@torch.no_grad()
def propose(p,label):
    """The same three windows `click` would read."""
    size,views = p.rects[0][2:],list(range(len(p.rects)))
    out = p.logits(label,views)
    ranked,best = p.points(out,views),int(out[2].argmax())
    first = next((q for q in ranked if q[2]==best),ranked[0])
    return [around(size,q[0]) for q in p.distinct([first,*ranked],size)]


class Places:
    """Proposals depend only on the frozen first look, so they are worked out once per checkpoint."""
    def __init__(self,init):
        self.path = OUT/"places"/f"{digest(Path(init).read_bytes())[:16]}.json"
        self.known = json.loads(self.path.read_bytes()) if self.path.exists() else {}

    def save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        atomic(self.path,self.known)

    def get(self,p,g,image,picks):
        keys = [json.dumps([g["image"],t]) for t,_ in picks]
        if all(k in self.known for k in keys):
            p.glance(image)
        else:
            p.look(image)
            for k,(t,_) in zip(keys,picks):
                self.known[k] = propose(p,t)
            if image.width*image.height>4e6:    # A 4K screen's tiles leave blocks too odd for the training pass
                p.glance(image)
                torch.cuda.empty_cache()
        return [[tuple(r) for r in self.known[k]] for k in keys]


def step(p,g,image,args,rng,share,places,totals):
    picks = [(t,tuple(b)) for t,b in g["targets"][:args.labels]]
    own = places.get(p,g,image,picks)
    size = p.rects[0][2:]
    rects,spots = [],[]
    for (_,box),some in zip(picks,own):
        shows = [shown(r,box,size)[1]>=.6 for r in some]
        totals["found"] += any(shows)
        if not any(shows):
            some = some[:2]+[jittered(size,box,rng)]
        elif rng.random()<args.move:            # The same choice, with the target elsewhere in its window
            some = [jittered(size,box,rng) if i==shows.index(True) else r for i,r in enumerate(some)]
        spots.append(list(range(len(rects)+1,len(rects)+1+len(some))))
        rects += some
    p.zoom(rects,keep=False,learn=True,again=1)
    learned = 0
    for (label,box),views in zip(picks,spots):
        rng.shuffle(views)
        views = [0,*views]
        loss,good,choose = p.reward_loss(p.logits(label,views),box,views)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        chance = float((choose*good).sum(-1).mean())
        totals["loss"] += loss.item()
        totals["reward"] += chance
        totals["n"] += 1
        # --hard: a click it already lands teaches little. Keep a few so they are not forgotten.
        if args.hard and chance>args.hard and rng.random()>args.easy:
            del loss
            continue
        (loss*share/(1 if args.hard else len(picks))).backward()
        learned += 1
    totals["learned"] = totals.get("learned",0)+learned
    if learned:                                 # Reading the close-ups again is most of the cost
        p.backward_eyes()
    else:
        p.state,p.again,p.patches = None,[],[]
    return learned


def check(p,sets):
    parts = {k:score(p,held_rows(g))[0] for k,g in sets.items()}
    return dict(hits=sum(r["hits"] for r in parts.values()),n=sum(r["n"] for r in parts.values()),
                **{k:{n:r[n] for n in ("hits","n","icons","covered","picked","first")} for k,r in parts.items()})


@torch.no_grad()
def exam(p,sets,places,every=3):
    """A quick fixed test on every third unseen practice screen: the average chance that a click lands, and clicks right.

    For watching only. It never picks a checkpoint; `check` does that.
    """
    p.new.eval()
    chance,right,n = 0.,0,0
    h,w = GRID
    for g in [g for some in sets.values() for g in some][::every]:
        picks = [(t,tuple(b)) for t,b in g["targets"]]
        own = places.get(p,g,read(g),picks)
        for (label,box),rects in zip(picks,own):
            views = [0,*p.zoom(rects)]
            out = p.logits(label,views)
            _,good,choose = p.reward_loss(out,box,views)
            chance += float((choose*good).sum(-1).mean())
            seen,prob = out[2].clone(),out[0].softmax(-1)
            seen[0] = -torch.inf
            v = int(seen.argmax())
            c = int(prob[:,v].mean(0).argmax())
            d = (prob[:,v,c,None]*out[1][:,v,c]).sum(0)/prob[:,v,c].sum().clamp_min(1e-8)
            x,y = p.to_screen(views[v],((c%w+float(d[0]))/w,(c//w+float(d[1]))/h))
            right += box[0]<=x<=box[2] and box[1]<=y<=box[3]
            n += 1
            p.forget()
    p.new.train()
    return dict(chance=round(chance/n,4),right=int(right),n=n)


def train(args):
    if (OUT/args.name/"skip").exists():         # A queued run that is no longer wanted
        return print("NOT RUN",args.name,flush=True)
    torch.manual_seed(args.seed)
    # Past the card's own memory Windows spills into system RAM and training crawls. Hitting a limit frees the cache instead.
    torch.cuda.set_per_process_memory_fraction(.86)
    rows = mix(args.seed+args.fresh,args.screens,args.labels,args.icons,
               **(dict(shares={k:float(v) for k,v in (q.split("=") for q in args.shares.split(","))}) if args.shares else {}))
    folder = OUT/args.name
    folder.mkdir(parents=True,exist_ok=True)
    p,places = ready(args.init,args.hold,args.deep,args.sight),Places(args.init)
    for q in [*p.net.model.net.parameters(),*p.new.parameters(),*p.net.probes.parameters(),*p.net.spatial.parameters()]:
        q.requires_grad_(False)
    late = [q for m in p.late.values() for q in m.parameters()]
    for q in late:
        q.requires_grad_(True)
    groups = [dict(params=late,lr=args.lr),dict(params=list(p.eyes.parameters()),lr=args.eye_lr)]
    for k,lr in (("deep",args.deep_lr),("sight",args.sight_lr)):
        if len(getattr(p,k,())):
            groups.append(dict(params=list(getattr(p,k).parameters()),lr=lr))
    params = [q for g in groups for q in g["params"]]
    opt = torch.optim.AdamW(groups,weight_decay=.01)
    steps,done = max(1,len(rows)//args.accumulate),0
    sets,log = checks(),dict(args={k:str(v) for k,v in vars(args).items()},checks=[],exams=[])
    zero = lambda:dict(loss=0.,reward=0.,n=0,found=0)
    def quiz(i):
        t = time.time()
        log["exams"].append(dict(screen=i,**exam(p,sets,places)))
        atomic(folder/"log.json",log)
        print("EXAM",log["exams"][-1],"seconds %.0f"%(time.time()-t),flush=True)
    if args.exam:                               # The starting model sets the mark to beat
        quiz(0)
        places.save()
    if args.resume:                             # The same screens, from where the save was made
        ck = torch.load(args.resume,map_location="cuda",weights_only=True)
        p.eyes.load_state_dict(ck["eyes"])
        for k,m in p.late.items():
            m.load_state_dict(ck["late"][k])
        for k in ("deep","sight"):
            if k in ck:
                getattr(p,k).load_state_dict(ck[k])
        done = ck["screen"]
        del ck
        if args.exam:
            quiz(done)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,lambda s:min(1,(s+1)/20)*(.05+.475*(1+math.cos(math.pi*min(1,(s+done//args.accumulate)/steps)))))
    start,rng = time.time(),random.Random(args.seed+1)
    totals = zero()
    def test(i):
        log["checks"].append(dict(screen=i,minutes=round((time.time()-start)/60,1),**check(p,sets)))
        if log["checks"][-1]["hits"]>=max(c["hits"] for c in log["checks"]):
            torch.save(state_of(p,screen=i),folder/"best.pt")
        atomic(folder/"log.json",log)
        print("CHECK",log["checks"][-1],flush=True)
    if args.first:
        test(0)
    waiting = 0
    for i,(g,image) in enumerate(ahead(rows[done:]),done+1):
        waiting += step(p,g,image,args,rng,1/(args.batch if args.hard else args.accumulate),places,totals) or 0
        if i%args.accumulate==0:
            sched.step()                        # By screens read, so the rate still falls to the end
        if (waiting>=args.batch) if args.hard else i%args.accumulate==0:
            waiting = 0
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
        if i%25==0 or i==len(rows):
            n = totals["n"]
            print(i,"/",len(rows),"loss %.3f reward %.3f found %.2f"%(totals["loss"]/n,totals["reward"]/n,totals["found"]/n),
                  "learned %d of %d"%(totals.get("learned",0),n),"min %.1f"%((time.time()-start)/60),"peak %.1f"%(torch.cuda.max_memory_allocated()/2**30),flush=True)
            totals = zero()
        if i%100==0 or i==len(rows):
            places.save()
            torch.save(state_of(p,screen=i),folder/"last.pt")
        if args.exam and (i%args.exam==0 or i==len(rows)):
            quiz(i)
        if args.check and (i%args.check==0 or i==len(rows)):
            test(i)
    print("DONE",args.name,flush=True)


def trace(args):
    """Answers on the practice checks, one by one, for paired comparisons and for `phase11_careful.py`."""
    p,out = ready(args.init),{}
    (OUT/args.name).mkdir(parents=True,exist_ok=True)
    for k,g in checks().items():
        report,rows = score(p,held_rows(g))
        out[k] = dict(report=report,trace=rows)
        print("TRACE",args.name,k,report,flush=True)
    atomic(OUT/args.name/"checks.json",out)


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


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--mode",choices=("train","bench","trace"),default="train")
    a.add_argument("--init",type=Path,default=RESULTS/"nyx_phase9"/"click1"/"best.pt")
    a.add_argument("--screens",type=int,default=500)
    a.add_argument("--labels",type=int,default=3)
    a.add_argument("--move",type=float,default=.3)
    a.add_argument("--accumulate",type=int,default=2)
    a.add_argument("--check",type=int,default=500)
    a.add_argument("--every",type=int,default=5)
    a.add_argument("--lr",type=float,default=3e-5)
    a.add_argument("--eye-lr",type=float,default=1e-4)
    a.add_argument("--deep",type=int,default=0,help="rank of extra close-up branches on every main projection")
    a.add_argument("--deep-lr",type=float,default=2e-5)
    a.add_argument("--sight",type=int,default=0,help="rank of close-up branches inside the image encoder")
    a.add_argument("--sight-lr",type=float,default=3e-5)
    a.add_argument("--exam",type=int,default=0,help="a one-minute fixed test every this many screens")
    a.add_argument("--resume",help="continue from this save; --init stays the starting model")
    a.add_argument("--shares",help="part of the screens from each source, such as apps=.35,gta=.15,click=.4,molmo=.1")
    a.add_argument("--hold",type=int,default=24)
    a.add_argument("--seed",type=int,default=23)
    a.add_argument("--hard",type=float,default=0,help="learn only from clicks whose chance to land is below this")
    a.add_argument("--easy",type=float,default=.15,help="share of the easy ones to keep")
    a.add_argument("--batch",type=int,default=4,help="learned questions per update with --hard")
    a.add_argument("--first",action="store_true",help="score the starting point too")
    a.add_argument("--icons",type=float,default=.6,help="icon-shaped share of each screen's targets")
    a.add_argument("--fresh",type=int,default=0,help="another draw of training screens")
    options = a.parse_args()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.88)
    dict(train=train,bench=bench,trace=trace)[options.mode](options)
