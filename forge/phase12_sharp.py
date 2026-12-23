"""Would a sharper close-up help on small targets? Practice clicks only, nothing trained.

`handed` crops show the target off-centre at three magnifications: a ceiling, since the label placed them.
`third` crops are centred on the click he already made: what a third look would really do.
"""
import collections
import json
import random
import sys
import time

import torch

from phase11_data import checks
from phase11_train import OUT, ready
from phase9_train import read
from zoom_pointer import GRID, around, shown

WIDTHS = (672,448,336)


def off(size,box,width,rng):
    """A window of this width that keeps the whole target, wherever it falls."""
    tile,out = (width,round(width*4/7)),[]
    for n,d,a,b in zip(size,tile,box[:2],box[2:]):
        lo,hi = max(0,b*n-d),min(n-d,a*n)
        out.append(rng.uniform(lo,hi) if hi>lo else min(max((a+b)/2*n-d/2,0),max(0,n-d)))
    x,y = map(round,out)
    return (x,y,min(size[0],x+tile[0]),min(size[1],y+tile[1]))


@torch.no_grad()
def main(init,every=3):
    torch.cuda.set_per_process_memory_fraction(.86)
    p,(h,w),rng,rows,start = ready(init),GRID,random.Random(7),[],time.time()
    p.new.eval()
    hits = lambda xy,b:bool(b[0]<=xy[0]<=b[2] and b[1]<=xy[1]<=b[3])
    def spots(label,rects):
        views = [0,*p.zoom(rects)]
        out = []
        for v in range(1,len(views)):               # Each crop on its own beside the overview
            logits,offset,_ = p.logits(label,[0,views[v]])
            q = logits[:,1].softmax(-1)
            c = int(q.mean(0).argmax())
            d = (q[:,c,None]*offset[:,1,c]).sum(0)/q[:,c].sum().clamp_min(1e-8)
            out.append(p.to_screen(views[v],((c%w+float(d[0]))/w,(c//w+float(d[1]))/h)))
        p.forget()
        return out
    jobs = [(k,g) for k,some in checks().items() for g in some][::every]
    for g_i,(k,g) in enumerate(jobs):
        p.look(read(g))
        size = p.rects[0][2:]
        for label,box in g["targets"]:
            r = p.click(label)
            p.forget()
            a = spots(label,[off(size,box,n,rng) for n in WIDTHS])
            b = spots(label,[around(size,r["xy"],(n,round(n*4/7))) for n in WIDTHS])
            side = max((box[2]-box[0])*size[0],(box[3]-box[1])*size[1])
            rows.append(dict(set=k,label=label,side=side,now=hits(r["xy"],box),handed=[hits(x,box) for x in a],
                             third=[hits(x,box) for x in b],
                             near=shown(around(size,r["xy"],(336,192)),box,size)[1]>=.6))
        if g_i%20==0:
            print("at",g_i,"of",len(jobs),"min %.1f"%((time.time()-start)/60),flush=True)
    (OUT/"sharp.json").write_text(json.dumps(rows))
    for name,lo,hi in (("under 24",0,24),("24 to 40",24,40),("40 to 64",40,64),("64 and up",64,1e9),("all",0,1e9)):
        s = [r for r in rows if lo<=r["side"]<hi]
        print("SHARP",name,"of",len(s),"now",sum(r["now"] for r in s),"target near his click",sum(r["near"] for r in s),
              "handed 2x 3x 4x",[sum(r["handed"][i] for r in s) for i in range(3)],
              "third look 2x 3x 4x",[sum(r["third"][i] for r in s) for i in range(3)],flush=True)


if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "D:/nyx_data/phase12/keep/own3-219.pt",int(sys.argv[2]) if len(sys.argv)>2 else 3)
