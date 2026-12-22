"""Does a closer third look help? No training. Every variant answers the same held-out requests."""
import statistics
import sys
import time

import torch

from innerzoom import GRID, engine, inside
from phase9_fuse import rows_of
from phase9_train import OUT, restore, small
from region_data import atomic
from share_pointer import trim
from zoom_pointer import ZoomPointer, around


@torch.no_grad()
def answer(p,label,rects):
    """Read these windows and click in the best one."""
    new = p.zoom(rects)
    out = p.logits(label,[0,*new])
    seen = out[2].clone()
    seen[0] = -torch.inf
    v = int(seen.argmax())
    prob = out[0].softmax(-1)
    c = int(prob[:,v].mean(0).argmax())
    d = (prob[:,v,c,None]*out[1][:,v,c]).sum(0)/prob[:,v,c].sum().clamp_min(1e-8)
    h,w = GRID
    l,t,r,b = rects[v-1]
    W,H = p.rects[0][2:]
    return ((l+(c%w+float(d[0]))/w*(r-l))/W,(t+(c//w+float(d[1]))/h*(b-t))/H)


def main(name,part,only):
    p = ZoomPointer(trim(engine()))
    restore(p,OUT/name/"best.pt")
    p.new.eval()
    last,out,ms = None,[],{}
    for key,load,label,box in rows_of(part,5):
        if key!=last:
            p.look(load())
            last = key
        size = p.rects[0][2:]
        r = p.click(label)
        got = dict(two=r["xy"])
        plans = {"third448":[around(size,r["xy"],(448,256))],"third336":[around(size,r["xy"],(336,192))],
                 "third560":[around(size,r["xy"],(560,320))],
                 "close448":[around(size,q,(448,256)) for q in r["places"]],
                 "both":[around(size,r["xy"],(672,384)),around(size,r["xy"],(448,256))]}
        for n,rects in plans.items():
            if only and n not in only:
                continue
            torch.cuda.synchronize()
            t = time.perf_counter()
            got[n] = answer(p,label,rects)
            ms.setdefault(n,[]).append((time.perf_counter()-t)*1000)
        out.append(dict(image=key,label=label,box=list(box),icon=small(size,box),xy=got))
    atomic(OUT/name/f"third-{part}.json",out)
    for n in out[0]["xy"]:
        hit = [inside(r["xy"][n],r["box"]) for r in out]
        icon = [h for h,r in zip(hit,out) if r["icon"]]
        print("THIRD",part,n,sum(hit),"/",len(hit),"icons",sum(icon),"/",len(icon),"added ms",
              round(statistics.median(ms[n])) if n in ms else 0,flush=True)


if __name__=="__main__":
    torch.cuda.set_per_process_memory_fraction(.84)
    main(sys.argv[1],sys.argv[2],sys.argv[3:])
