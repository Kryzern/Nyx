"""Careful mode: when the pointer is unsure, stock Holo reads the same three close-ups and the answers are compared.

`read` saves Holo's answers for the practice checks or the ScreenSpot-Pro slice. `fit` picks the rule on practice only.
`apply` reports that one rule on the slice. The fast pointer alone answers every click it is sure about.
"""
import json
import math
import statistics
import sys
import time

from PIL import Image
import torch

from innerzoom import DETAIL
from phase11_data import checks
from phase8_base import Stock, hit
from phase8_tiles import pro
from phase9_reader import read
from region_data import atomic
from phase10_train import RESULTS
from zoom_pointer import around


OUT = RESULTS/"nyx_phase11"


def load(name,part):
    if part=="pro":
        return json.loads((OUT/name/"pro-every5.json").read_bytes())["trace"]
    d = json.loads((OUT/name/"checks.json").read_bytes())
    return [dict(t,part=k) for k in d for t in d[k]["trace"]]


def pictures(part):
    if part=="pro":
        yield from (im for im,_ in pro(5))
        return
    for groups in checks().values():
        for g in groups:
            with Image.open(g["path"]) as im:
                im = im.convert("RGB")
            for _ in g["targets"]:
                yield im


ASK = .6      # Holo only ever reads the least trusted 60%, by the practice cut-off, fixed before looking at Pro


def cutoff(name,q=ASK):
    trust = sorted(t["trust"] for t in load(name,"checks"))
    return trust[int(len(trust)*q)]


def reading(name,part):
    limit = cutoff(name)
    model,out,start = Stock("4b"),[],time.time()
    rows = load(name,part)
    for i,(t,image) in enumerate(zip(rows,pictures(part),strict=True),1):
        if t["trust"]>=limit:
            out.append(None)
            continue
        rects = [around(image.size,p) for p in t["places"]]
        clock = time.perf_counter()
        said = read(model,[image.crop(r).resize(DETAIL,Image.Resampling.LANCZOS) for r in rects],t["label"])
        ms = (time.perf_counter()-clock)*1000
        points = [None if a is None else [(r[k]+a[k]*(r[k+2]-r[k]))/image.size[k] for k in (0,1)]
                  for r,(a,_) in zip(rects,said)]
        out.append(dict(image=t["image"],label=t["label"],points=points,logp=[v for _,v in said],size=list(image.size),ms=ms))
        if i%50==0:
            print("READ",part,i,"/",len(rows),"min %.1f"%((time.time()-start)/60),flush=True)
    atomic(OUT/name/f"holo-{part}.json",out)


def choose(t,h,sure,near):
    """The pointer's answer, unless it is unsure, Holo disagrees with it, and Holo is confident somewhere else."""
    if t["trust"]>=sure or h is None:
        return t["xy"],False
    far = lambda p:math.hypot((p[0]-t["xy"][0])*h["size"][0],(p[1]-t["xy"][1])*h["size"][1])
    said = [(v,p) for v,p in zip(h["logp"],h["points"]) if p]
    if not said or any(far(p)<=near for _,p in said):
        return t["xy"],True
    return max(said)[1],True


def grade(name,part,sure,near):
    rows = list(zip(load(name,part),json.loads((OUT/name/f"holo-{part}.json").read_bytes()),strict=True))
    got = [(*choose(t,h,sure,near),t) for t,h in rows]
    return sum(hit(p,t["box"]) for p,_,t in got),sum(a for _,a,_ in got)/len(got),len(got)


if __name__=="__main__":
    mode,name = sys.argv[1:3]
    torch.set_num_threads(3)
    if mode=="read":
        torch.cuda.set_per_process_memory_fraction(.84)
        reading(name,sys.argv[3])
    else:
        cuts = [0.]+[cutoff(name,q) for q in (.1,.2,.3,.4,.5,ASK)]
        best = None
        for sure in cuts:
            for near in (15,30,60):
                hits,asked,n = grade(name,"checks",sure,near)
                best = max(best or (0,),(hits,-asked,sure,near))
                print("FIT sure %.4f near %d: %d / %d, asks Holo %.0f%%"%(sure,near,hits,n,100*asked),flush=True)
        print("RULE",best,flush=True)
        if mode=="apply":
            hits,asked,n = grade(name,"pro",*best[2:])
            print("CAREFUL",hits,"/",n,"%.1f%%"%(100*hits/n),"asks Holo %.0f%%"%(100*asked),
                  "alone",sum(t["hit"] for t in load(name,"pro")),flush=True)
