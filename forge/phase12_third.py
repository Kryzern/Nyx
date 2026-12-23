"""A third look: 4x around the click he is about to make, read by its own copy of the question side.

The first two looks and the image reading are frozen, so their answers cannot change. Training crops imitate where his
clicks fall: mostly on or beside the target, sometimes far enough that the target is near an edge.
`--mode smoke` checks time and memory. The practice clicks never choose anything but the go-ahead for Pro.
"""
import argparse
import copy
import json
import math
import random
import time

import torch

from phase10_data import DATA
from phase11_data import checks, mix
from phase11_train import OUT, atomic, ready
from phase9_train import ahead, read
from phase12_sharp import off
from zoom_pointer import GRID, around

SAVE = DATA/"phase12"
SHARES = dict(desks=.2,glyphs4k=.1,glyphs=.1,molmo4k=.15,molmo=.1,apps=.2,click=.15)
WIDE = 336
tall = lambda w:round(w*4/7)
hits = lambda xy,b:bool(b[0]<=xy[0]<=b[2] and b[1]<=xy[1]<=b[3])


def crop(size,box,rng):
    width = rng.uniform(290,400)
    if rng.random()<.25 and (box[2]-box[0])*size[0]<width*.8 and (box[3]-box[1])*size[1]<tall(width)*.8:
        return off(size,box,round(width),rng)
    at = [rng.uniform(a,b)+rng.gauss(0,14)/n for a,b,n in zip(box[:2],box[2:],size)]
    return around(size,at,(round(width),tall(width)))


@torch.no_grad()
def third(p,modules,label,xy):
    """The answer of the third look. Leaves the pointer on its cached screen."""
    size,(h,w) = p.rects[0][2:],GRID
    p.zoom([around(size,xy,(WIDE,tall(WIDE)))])
    was,p.late = p.late,modules
    try:
        logits,offset,_ = p.logits(label,[0,1])
    finally:
        p.late = was
    q = logits[:,1].softmax(-1)
    c = int(q.mean(0).argmax())
    d = (q[:,c,None]*offset[:,1,c]).sum(0)/q[:,c].sum().clamp_min(1e-8)
    out = p.to_screen(1,((c%w+float(d[0]))/w,(c//w+float(d[1]))/h))
    p.forget()
    return out,float(q[:,c].mean())


def exam(p,modules,sets,known,every):
    """Second-look clicks are worked out once and kept; the third look is asked again each time."""
    for m in modules.values():
        m.eval()
    rows = []
    for k,some in sets.items():
        for g in some[::every]:
            todo = [t for t,_ in g["targets"] if json.dumps([k,str(g["image"]),t]) not in known]
            image = read(g)
            if todo:
                p.look(image)
                for t in todo:
                    r = p.click(t)
                    p.forget()
                    known[json.dumps([k,str(g["image"]),t])] = dict(xy=r["xy"],trust=r["trust"])
            else:
                p.glance(image)
            size = p.rects[0][2:]
            for t,b in g["targets"]:
                was = known[json.dumps([k,str(g["image"]),t])]
                xy,sure = third(p,modules,t,was["xy"])
                rows.append(dict(set=k,label=t,side=max((b[2]-b[0])*size[0],(b[3]-b[1])*size[1]),before=hits(was["xy"],b),
                                 after=hits(xy,b),sure=sure,trust=was["trust"]))
    for m in modules.values():
        m.train()
    n = lambda s:[sum(r["before"] for r in s),sum(r["after"] for r in s),len(s)]
    return dict(all=n(rows),small=n([r for r in rows if r["set"]!="big"]),big=n([r for r in rows if r["set"]=="big"]),
                under40=n([r for r in rows if r["side"]<40]),fixes=sum(r["after"]>r["before"] for r in rows),
                breaks=sum(r["after"]<r["before"] for r in rows)),rows


def main(args):
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(.86)
    rows = mix(args.seed+args.fresh,args.screens,args.labels,args.icons,shares=SHARES)
    folder = SAVE/args.name
    for f in (folder,OUT/args.name):
        f.mkdir(parents=True,exist_ok=True)
    p = ready(args.init)
    p.new.eval()
    for q in [*p.net.model.net.parameters(),*p.eyes.parameters(),*p.new.parameters(),*p.net.probes.parameters(),
              *p.net.spatial.parameters(),*(q for m in p.late.values() for q in m.parameters())]:
        q.requires_grad_(False)
    modules = {k:copy.deepcopy(m).train() for k,m in p.late.items()}
    params = [q for m in modules.values() for q in m.parameters()]
    for q in params:
        q.requires_grad_(True)
    opt = torch.optim.AdamW(params,lr=args.lr,weight_decay=.01)
    steps = max(1,len(rows)//args.accumulate)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,lambda s:min(1,(s+1)/20)*(.05+.475*(1+math.cos(math.pi*min(1,s/steps)))))
    sets,log,memo = checks(),dict(args={k:str(v) for k,v in vars(args).items()},exams=[]),OUT/"clicks-own3.json"
    known = json.loads(memo.read_text()) if memo.exists() else {}
    def test(i,every):
        t = time.time()
        report,trace = exam(p,modules,sets,known,every)
        atomic(memo,known)
        log["exams"].append(dict(screen=i,n=report["all"][2],right=report["all"][1],chance=report["all"][1]/report["all"][2],**report))
        atomic(OUT/args.name/"log.json",log)
        atomic(OUT/args.name/f"trace-{i}.json",trace)
        print("THIRD",i,"[before, after, of]",report,"seconds %.0f"%(time.time()-t),flush=True)
        torch.save(dict(third={k:m.state_dict() for k,m in modules.items()},screen=i),folder/"last.pt")
        torch.cuda.empty_cache()
    if args.mode=="train":
        test(0,args.every)
    rng,start,totals = random.Random(args.seed+1),time.time(),[0.,0.,0]
    for i,(g,image) in enumerate(ahead(rows if args.mode=="train" else rows[:12]),1):
        p.glance(image)
        size = p.rects[0][2:]
        picks = [(t,tuple(b)) for t,b in g["targets"][:args.labels]]
        p.zoom([crop(size,b,rng) for _,b in picks],keep=False)
        was,p.late = p.late,modules
        for v,(label,box) in enumerate(picks,1):
            logits,offset,seen = p.logits(label,[0,v])
            loss,good,_ = p.reward_loss((logits[:,1:],offset[:,1:],seen[1:]),box,[v])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            (loss/args.accumulate/len(picks)).backward()
            totals = [totals[0]+loss.item(),totals[1]+float(good.mean()),totals[2]+1]
        p.late = was
        if i%args.accumulate==0:
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
        if i%25==0 or args.mode=="smoke":
            print(i,"/",len(rows),"loss %.3f reward %.3f min %.1f peak %.1f"%(totals[0]/totals[2],totals[1]/totals[2],
                  (time.time()-start)/60,torch.cuda.max_memory_allocated()/2**30),flush=True)
            totals = [0.,0.,0]
        if args.mode=="train" and (i%args.exam==0 or i==len(rows)):
            test(i,1 if i==len(rows) else args.every)
    print("DONE",args.name,flush=True)


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--mode",choices=("train","smoke"),default="train")
    a.add_argument("--init",default="D:/nyx_data/phase12/keep/own3-219.pt")
    a.add_argument("--screens",type=int,default=1800)
    a.add_argument("--labels",type=int,default=5)
    a.add_argument("--icons",type=float,default=.6)
    a.add_argument("--accumulate",type=int,default=2)
    a.add_argument("--exam",type=int,default=600)
    a.add_argument("--every",type=int,default=2)
    a.add_argument("--lr",type=float,default=1e-4)
    a.add_argument("--seed",type=int,default=23)
    a.add_argument("--fresh",type=int,default=15)
    torch.set_num_threads(3)
    main(a.parse_args())
