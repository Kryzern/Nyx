"""Combine the first look with the close-ups instead of letting the close-ups answer alone.

`save` stores the top candidates of both looks. `fit` picks the weights on held-out practice screens only,
then reports them unchanged on ScreenSpot-Pro.
"""
import argparse
import itertools
import json
import math

import torch

from innerzoom import engine, inside
from phase8_tiles import pro
from phase8_train import held_rows
from phase9_click import split
from phase9_train import OUT, restore, worded
from region_data import atomic
from share_pointer import trim
from zoom_pointer import ZoomPointer, around


def rows_of(part,every):
    if part=="pro":
        return ((r["image"],lambda im=im:im,r["label"],r["box"]) for im,r in pro(every))
    return iter(held_rows(split(23)["held"] if part=="click" else worded("ask1")[1][:40]))


@torch.no_grad()
def looks(p,label,k):
    p.forget()
    size,views = p.rects[0][2:],list(range(len(p.rects)))
    out = p.logits(label)
    ranked = p.points(out,views,8)
    best = int(out[2].argmax())
    first = next((q for q in ranked if q[2]==best),ranked[0])
    places = p.distinct([first,*ranked],size,k)
    new = p.zoom([around(size,q[0]) for q in places])
    views = [0,*new]
    near = p.points(p.logits(label,views),views,8)
    return dict(first=[(q[0],q[1]) for q in ranked],near=[(q[0],q[1],views.index(q[2])) for q in near])


def save(name,part,every,k):
    pointer = ZoomPointer(trim(engine()))
    restore(pointer,OUT/name/"best.pt")
    pointer.new.eval()
    last,out = None,[]
    for key,load,label,box in rows_of(part,every):
        if key!=last:
            pointer.look(load())
            last = key
        out.append(dict(image=key,label=label,box=list(box),size=pointer.rects[0][2:],**looks(pointer,label,k)))
    atomic(OUT/name/f"looks-{part}.json",out)
    print("SAVED",name,part,len(out),flush=True)


def fused(r,a,wide,floor,whole):
    """Close-up score times first-look support around the same spot. a=0 ignores the first look."""
    w,h = r["size"]
    best,answer = -math.inf,None
    for xy,s,v in r["near"]:
        if v==0 and not whole:
            continue
        support = sum(q*math.exp(-(((xy[0]-p[0])*w)**2+((xy[1]-p[1])*h)**2)/(2*wide*wide)) for p,q in r["first"])
        total = math.log(max(s,1e-12))+a*math.log(support+floor)
        if total>best:
            best,answer = total,xy
    return answer


GRID = list(itertools.product((0,.25,.5,.75,1.,1.5),(12,25,50),(1e-4,1e-3,1e-2),(False,True)))


def fit(name):
    load = lambda part:json.loads((OUT/name/f"looks-{part}.json").read_bytes())
    held = [load("click"),load("ask")]
    hits = lambda rows,g:sum(inside(fused(r,*g),r["box"]) for r in rows)
    table = {g:[hits(h,g) for h in held] for g in GRID}
    best = max(GRID,key=lambda g:sum(n/len(h) for n,h in zip(table[g],held)))
    plain = (0,25,1e-3,False)
    test = load("pro")
    print("FUSE",name,"held",[len(h) for h in held],"plain",table[plain],"best",best,table[best],
          "| pro",len(test),"plain",hits(test,plain),"best",hits(test,best),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=("save","fit"))
    p.add_argument("name")
    p.add_argument("--part",default="click",choices=("click","ask","pro"))
    p.add_argument("--every",type=int,default=5)
    p.add_argument("--places",type=int,default=3)
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(.84)
    save(a.name,a.part,a.every,a.places) if a.mode=="save" else fit(a.name)
