"""Train only the choice between the three close-ups, from features worked out once.

Everything that reads the screen is frozen, so each question is read a single time (`harvest`): for the overview and
each close-up, the vector the present chooser sees, the vector at the cell it would click, and whether that click
would land. `fit` then trains a small chooser on those in seconds. It starts as the present chooser exactly.
`python phase12_pick.py harvest <checkpoint> <name> --screens N`, then `fit <name>`. Practice only; never Pro.
"""
import argparse
import json
import random
import time

import torch
from torch import nn

from phase10_data import DATA
from phase11_data import checks, mix
from phase9_train import read
from zoom_pointer import GRID, around

ROOT = DATA/"phase12"/"pick"
SHARES = dict(desks=.3,glyphs4k=.1,glyphs=.05,molmo4k=.15,molmo=.05,apps=.2,click=.15)
NUMBERS = 10


class Watch:
    """Keeps what the chooser and the last probe were given."""
    def __init__(self,p):
        self.first = self.near = self.cells = None
        p.new.where.register_forward_pre_hook(lambda m,a:setattr(self,"first",a[0].detach()))
        p.late["new"].where.register_forward_pre_hook(lambda m,a:setattr(self,"near",a[0].detach()))
        p.late["probes"].register_forward_pre_hook(lambda m,a:setattr(self,"cells",a[0][-1].detach()))


@torch.no_grad()
def ask(p,w,label,box=None,k=3,chooser=None):
    """As `click`, but answers for every close-up. With a chooser it returns the click itself."""
    p.forget()
    size,tiles = p.rects[0][2:],list(range(len(p.rects)))
    out = p.logits(label)
    ranked,best = p.points(out,tiles),int(out[2].argmax())
    first = next((q for q in ranked if q[2]==best),ranked[0])
    places = p.distinct([first,*ranked],size,k)
    tile = out[2].softmax(-1)
    views = [0,*p.zoom([around(size,q[0]) for q in places])]
    logits,offset,seen = p.logits(label,views)
    prob,(h,wide) = logits.softmax(-1),GRID
    cell = prob.mean(0).argmax(-1)
    rows,lands,vectors,points = [],[],[],[]
    for v in range(len(views)):
        c = int(cell[v])
        d = (prob[:,v,c,None]*offset[:,v,c]).sum(0)/prob[:,v,c].sum().clamp_min(1e-8)
        xy = p.to_screen(views[v],((c%wide+float(d[0]))/wide,(c//wide+float(d[1]))/h))
        points.append(xy)
        lands.append(box is not None and bool(box[0]<=xy[0]<=box[2] and box[1]<=xy[1]<=box[3]))
        at = places[v-1] if v else first
        q = prob[:,v]
        rows.append([float(seen[v]),float(q[:,c].mean().clamp_min(1e-6).log()),float(q[:,c].min().clamp_min(1e-6).log()),
                     float(q[:,c].std()),float(-(q.mean(0)*q.mean(0).clamp_min(1e-9).log()).sum()),
                     float(torch.tensor(at[1]).clamp_min(1e-9).log()),float(tile[at[2]].clamp_min(1e-9).log()),
                     ((xy[0]-at[0][0])*size[0]/336),((xy[1]-at[0][1])*size[1]/192),float(v==1)])
        vectors.append(torch.stack((w.near[v],w.cells[v,c])))
    rows,vectors = torch.tensor(rows),torch.stack(vectors).half()
    if chooser is None:
        p.forget()
        return rows,torch.tensor(lands),vectors.cpu()
    choice = rows[1:,0]
    if len(rows)==4:                            # It learned on three places; with fewer the present choice stands
        choice = chooser(rows[None].cuda(),vectors[None].float())[0].cpu()
    v = 1+int(choice.argmax())
    return dict(xy=points[v],first=first[0],score=first[1],zoomed=True,places=[q[0] for q in places],pick=v-1,
                trust=float(choice.softmax(-1)[v-1]))


def attach(p,name,use):
    """Give the pointer the average of the choosers trained from different seeds."""
    group = []
    for f in sorted(ROOT.glob(f"{name}-{use}-[0-9].pt")):
        ck = torch.load(f,map_location="cuda",weights_only=True)
        m = Chooser(ck["state"]["mean"],ck["state"]["std"],use=tuple(ck["use"])).cuda().eval()
        m.load_state_dict(ck["state"])
        group.append(m)
    if not group:
        raise ValueError("No trained chooser")
    w = Watch(p)
    p.click = lambda label,k=3,sure=None:ask(p,w,label,k=k,chooser=lambda *a:sum(m(*a) for m in group)/len(group))
    print("CHOOSER",name,use,"of",len(group),flush=True)
    return p


def bench(args):
    """The whole click with the chooser on all 784 practice clicks. Pro only with --pro, after a practice win."""
    from phase11_train import OUT, atomic, check, pro, ready
    from phase9_train import score
    p = attach(ready(args.init),args.name,args.use)
    if not args.pro:
        print("CHECK",args.name,args.use,check(p,checks()),flush=True)
        return
    report,trace = score(p,((r["image"],lambda im=im:im,r["label"],r["box"]) for im,r in pro(5)))
    (OUT/f"pick-{args.name}").mkdir(parents=True,exist_ok=True)
    atomic(OUT/f"pick-{args.name}"/"pro-every5.json",dict(report=report,trace=trace))
    print("BENCH",args.name,args.use,report,flush=True)


def harvest(args):
    from phase11_train import ready
    torch.cuda.set_per_process_memory_fraction(.86)
    ROOT.mkdir(parents=True,exist_ok=True)
    p = ready(args.init)
    p.new.eval()
    w,start = Watch(p),time.time()
    jobs = [(k,g) for k,some in checks().items() for g in some][::args.every]
    jobs += [("train",g) for g in mix(args.seed,args.screens,args.labels,.5,shares=SHARES)]
    keep = []
    def save():
        full = [r for r in keep if len(r["lands"])==4]
        torch.save(dict(where=[(r["set"],r["image"],r["label"]) for r in full],
                        **{n:torch.stack([r[n] for r in full]) for n in ("rows","lands","vectors")}),ROOT/(args.name+".part"))
        (ROOT/(args.name+".part")).replace(ROOT/(args.name+".pt"))
    for i,(k,g) in enumerate(jobs,1):
        try:
            p.look(read(g))
            for label,box in g["targets"]:
                rows,lands,vectors = ask(p,w,label,box)
                keep.append(dict(set=k,image=str(g["image"]),label=label,rows=rows,lands=lands,vectors=vectors))
        except torch.OutOfMemoryError:
            print("SKIPPED",i,g["size"],flush=True)
            p.state = p.screen = p.saved = None
            torch.cuda.empty_cache()
        if i%50==0 or i==len(jobs):
            t = [r for r in keep if len(r["lands"])==4]
            now = sum(bool(r["lands"][1+int(r["rows"][1:,0].argmax())]) for r in t)
            print(i,"/",len(jobs),"questions",len(keep),"with three places",len(t),"right now",now,"any of three",
                  sum(bool(r["lands"][1:].any()) for r in t),"min %.1f"%((time.time()-start)/60),flush=True)
        if i%400==0 or i==len(jobs):
            save()
    print("DONE harvest",args.name,flush=True)


class Chooser(nn.Module):
    """A correction to the present choice. The last layer starts at zero, so it begins as no correction."""
    def __init__(self,mean,std,width=96,drop=.3,use=("numbers","word","cell")):
        super().__init__()
        self.use = use
        self.register_buffer("mean",mean)
        self.register_buffer("std",std)
        self.numbers = nn.Linear(NUMBERS,width)
        self.word = nn.Sequential(nn.LayerNorm(2560),nn.Dropout(drop),nn.Linear(2560,width))
        self.cell = nn.Sequential(nn.LayerNorm(2560),nn.Dropout(drop),nn.Linear(2560,width))
        self.mixer = nn.TransformerEncoderLayer(width,4,width*2,drop,batch_first=True,norm_first=True)
        self.out = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def forward(self,rows,vectors):
        x = 0
        if "numbers" in self.use:
            x = x+self.numbers((rows-self.mean)/self.std)
        if "word" in self.use:
            x = x+self.word(vectors[:,:,0])
        if "cell" in self.use:
            x = x+self.cell(vectors[:,:,1])
        return (rows[:,:,0]+self.out(self.mixer(x))[:,:,0])[:,1:]


def fit(args):
    """Held-out screens choose how long to train; the practice checks are only reported."""
    d = torch.load(ROOT/(args.name+".pt"),weights_only=True)
    dev = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    where = d["where"]
    rows,lands,vectors = d["rows"].float().to(dev),d["lands"][:,1:].to(dev),d["vectors"].float().to(dev)
    sets = {k:torch.tensor([i for i,r in enumerate(where) if r[0]==k],device=dev) for k in sorted({r[0] for r in where})}
    images = sorted({r[1] for r in where if r[0]=="train"})
    random.Random(args.seed).shuffle(images)
    held = set(images[:len(images)//5])
    dev_i = torch.tensor([i for i,r in enumerate(where) if r[0]=="train" and r[1] in held],device=dev)
    tr = torch.tensor([i for i,r in enumerate(where) if r[0]=="train" and r[1] not in held],device=dev)
    useful = tr[lands[tr].any(1)&~lands[tr].all(1)]
    right = lambda s,i:int(lands[i].gather(1,s.argmax(1,keepdim=True)).sum())
    base = {k:right(rows[i,1:,0],i) for k,i in {**sets,"held":dev_i}.items()}
    top = {k:int(lands[i].any(1).sum()) for k,i in {**sets,"held":dev_i}.items()}
    print("questions",{k:len(i) for k,i in sets.items()},"held",len(dev_i),"useful",len(useful))
    print("%-26s"%"now",base)
    print("%-26s"%"perfect choice",top)
    for use in (("numbers",),("numbers","word"),("numbers","cell"),("numbers","word","cell")):
        total,mean = {k:[] for k in base},{k:0 for k in base}
        for seed in range(args.repeats):
            torch.manual_seed(seed)
            m = Chooser(rows[tr].mean((0,1)),rows[tr].std((0,1)).clamp_min(1e-3),use=use).to(dev)
            opt,best = torch.optim.AdamW(m.parameters(),lr=args.lr,weight_decay=.05),(-1,None)
            for e in range(args.epochs):
                m.train()
                for b in useful[torch.randperm(len(useful),device=dev)].split(128):
                    s = m(rows[b],vectors[b])
                    loss = -((s.softmax(1)*lands[b]).sum(1).clamp_min(1e-6).log()).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                m.eval()
                with torch.no_grad():
                    now = right(m(rows[dev_i],vectors[dev_i]),dev_i)
                    if now>best[0]:
                        best = now,{k:right(m(rows[i],vectors[i]),i) for k,i in {**sets,"held":dev_i}.items()},\
                            {k:v.detach().clone() for k,v in m.state_dict().items()}
            for k,v in best[1].items():
                total[k].append(v)
            m.load_state_dict(best[2])
            with torch.no_grad():
                for k,i in {**sets,"held":dev_i}.items():
                    mean[k] = mean[k]+m(rows[i],vectors[i])
            torch.save(dict(use=use,seed=seed,state=best[2]),ROOT/f"{args.name}-{'-'.join(use)}-{seed}.pt")
        print("%-26s"%"+".join(use),{k:v for k,v in total.items() if k!="train"},
              "TOGETHER",{k:right(mean[k],i) for k,i in {**sets,"held":dev_i}.items() if k!="train"},flush=True)


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode",choices=("harvest","fit","bench"))
    a.add_argument("name")
    a.add_argument("--init",default="D:/nyx_data/phase12/keep/own3-219.pt")
    a.add_argument("--screens",type=int,default=1200)
    a.add_argument("--labels",type=int,default=6)
    a.add_argument("--every",type=int,default=1)
    a.add_argument("--seed",type=int,default=61)
    a.add_argument("--repeats",type=int,default=3)
    a.add_argument("--epochs",type=int,default=20)
    a.add_argument("--lr",type=float,default=3e-4)
    a.add_argument("--cpu",action="store_true")
    a.add_argument("--use",default="numbers")
    a.add_argument("--pro",action="store_true")
    torch.set_num_threads(4)
    options = a.parse_args()
    dict(harvest=harvest,fit=fit,bench=bench)[options.mode](options)
