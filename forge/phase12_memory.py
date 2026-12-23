"""Can the pointer learn a handful of screens by heart? If not, something in what we train is blocking it.

`python phase12_memory.py small|deep|sight|all [screens] [rounds]`: the same screens, questions and close-ups every round.
small: the parts trained so far. deep: plus rank-64 branches on every projection. sight: small plus the image encoder.
Prints the share of questions whose click lands, measured before each update. This says nothing about new screens.
"""
import json
import random
import sys
import time

import torch

from fast_attention import quick
from innerzoom import engine
from phase10_train import load
from phase11_data import mix
from phase11_train import OUT, Places, propose
from phase12_train import RESULTS
from phase9_train import read, small
from share_pointer import trim
from sight_pointer import SightPointer
from zoom_pointer import jittered, shown

START = "D:/nyx_data/phase12/keep/own3-219.pt"


def lands(p,out,box):
    """The click `ZoomPointer.click` would make from these views."""
    from innerzoom import GRID
    seen,prob = out[2].detach().clone(),out[0].detach().softmax(-1)
    seen[0] = -torch.inf
    v = int(seen.argmax())
    c = int(prob[:,v].mean(0).argmax())
    d = (prob[:,v,c,None]*out[1][:,v,c].detach()).sum(0)/prob[:,v,c].sum().clamp_min(1e-8)
    h,w = GRID
    return v,((c%w+float(d[0]))/w,(c//w+float(d[1]))/h)


@torch.no_grad()
def missed(p,want):
    """Practice screens reduced to the questions this pointer gets wrong. Chosen once, shared by every arm."""
    path = OUT/f"memory-missed-{want}.json"
    if path.exists():
        return json.loads(path.read_text())
    out,seen = [],0
    for g in mix(41,400,3,.6):
        p.look(read(g))
        bad = []
        for t,b in g["targets"][:3]:
            x,y = p.click(t)["xy"]
            seen += 1
            if not (b[0]<=x<=b[2] and b[1]<=y<=b[3]):
                bad.append([t,b])
        if bad:
            out.append(dict(g,targets=bad))
        if len(out)==want:
            break
    print("MISSED",sum(len(g["targets"]) for g in out),"of",seen,"questions on",len(out),"screens",flush=True)
    path.write_text(json.dumps(out))
    return out


def main():
    arm,count,rounds = sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
    torch.manual_seed(1)
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.9)
    p = SightPointer(quick(trim(engine())))
    load(p,START)
    p.hold = 24 if arm=="small" else 14
    p.split()
    late = torch.load(START,map_location="cuda",weights_only=True)["late"]
    for k,m in p.late.items():
        m.load_state_dict(late[k])
    p.deepen(close=64 if arm in ("deep","all") else 1,first=0)
    p.open(rank=32 if arm in ("sight","all") else 1)
    for q in [*p.net.model.net.parameters(),*p.new.parameters(),*p.net.probes.parameters(),*p.net.spatial.parameters()]:
        q.requires_grad_(False)
    groups = [dict(params=[q for m in p.late.values() for q in m.parameters()],lr=5e-5),dict(params=list(p.eyes.parameters()),lr=1e-4)]
    for name,part,on in (("deep",p.deep,arm in ("deep","all")),("sight",p.sight,arm in ("sight","all"))):
        for q in part.parameters():
            q.requires_grad_(on)
        if on:
            groups.append(dict(params=list(part.parameters()),lr=1e-4))
    params = [q for g in groups for q in g["params"]]
    opt = torch.optim.AdamW(groups,weight_decay=0)
    rows,places = missed(p,count),Places(START)
    images = [read(g) for g in rows]
    log,start = [],time.time()
    for turn in range(rounds):
        hits = icons = n = ni = 0
        marks = []
        total = 0.
        for i,(g,image) in enumerate(zip(rows,images)):
            rng = random.Random(i)                                  # The same close-ups in the same order each round
            picks = [(t,tuple(b)) for t,b in g["targets"][:3]]
            own = places.get(p,g,image,picks)
            size,rects,spots = p.rects[0][2:],[],[]
            for (_,box),some in zip(picks,own):
                if not any(shown(r,box,size)[1]>=.6 for r in some):
                    some = some[:2]+[jittered(size,box,rng)]
                spots.append(list(range(len(rects)+1,len(rects)+1+len(some))))
                rects += some
            p.zoom(rects,keep=False,learn=True,again=1)
            for (label,box),views in zip(picks,spots):
                rng.shuffle(views)
                views = [0,*views]
                out = p.logits(label,views)
                loss,_,_ = p.reward_loss(out,box,views)
                v,at = lands(p,out,box)
                x,y = p.to_screen(views[v],at)
                good = box[0]<=x<=box[2] and box[1]<=y<=box[3]
                icon = small(g["size"],box)
                hits += good; n += 1; icons += good and icon; ni += icon
                total += loss.item()
                marks.append([i,label,bool(good),bool(icon),v,round(x,4),round(y,4)])
                (loss/len(picks)).backward()
                del out,loss
            p.backward_eyes()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
        log.append(dict(round=turn,hits=hits,n=n,icons=icons,icon_n=ni,loss=total/n,marks=marks))
        print("MEMORY",arm,"round",turn,"right %d/%d icons %d/%d loss %.2f"%(hits,n,icons,ni,total/n),
              "min %.1f peak %.1f"%((time.time()-start)/60,torch.cuda.max_memory_allocated()/2**30),flush=True)
        (OUT/f"memory-{arm}.json").write_text(json.dumps(log))


if __name__=="__main__":
    main()
