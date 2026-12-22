"""Icon practice: hand-labelled icons plus the icon-shaped targets of phase9_click.

The dense tutorial frames of 60+ pro apps are staged but unused by default. Many of their boxes are off by a
button or a line, and a run that leaned on them made held-out accuracy fall.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
import json
import random

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from phase8_data import ROOT as CUA
from phase8_tiles import BASE
from phase9_click import request, sketch, split
from phase9_train import small
from region_data import atomic, digest


ROOT = CUA.parent/"videoapps"


def shard(path):
    rows = pq.read_table(path,columns=["image_path","easyr1_prompt","bbox","image_width","image_height"]).to_pylist()
    first,found = {},defaultdict(dict)
    for i,r in enumerate(rows):
        label,(l,t,x,y),w,h = request(r["easyr1_prompt"]),r["bbox"],r["image_width"],r["image_height"]
        if not (0<=l<x<=w and 0<=t<y<=h) or not 2<=len(label)<=160 or (x-l)*(y-t)/w/h>=.08:
            continue
        first.setdefault(r["image_path"],i)
        found[r["image_path"]].setdefault(label,[]).append((l/w,t/h,x/w,y/h))
    raw = pq.read_table(path,columns=["images"]).take(list(first.values())).to_pylist()
    out = []
    for name,r in zip(first,raw):
        with Image.open(io.BytesIO(r["images"][0]["bytes"])) as im:
            im = im.convert("RGB")
        key = digest(im.tobytes())
        file = ROOT/"screens"/(key+".png")
        if not file.exists():
            im.save(file,compress_level=1)
        # The same request for two places has no single right answer.
        targets = [[t,b[0]] for t,b in found[name].items() if len(set(b))==1]
        out.append((dict(image=key,name=name,size=list(im.size),path=str(file),targets=targets,
                         source="icons" if path.name.startswith("icons") else "video"),sketch(im)))
    return out


def stage():
    (ROOT/"screens").mkdir(parents=True,exist_ok=True)
    guard = [Image.open(p) for p in sorted((BASE/"images").rglob("*.png"))]
    guard = guard+[Image.open(g["path"]) for g in split(23)["held"]]
    near = [20]*(len(guard)-len(split(23)["held"]))+[45]*len(split(23)["held"])
    with ThreadPoolExecutor(8) as pool:
        bits = np.stack(list(pool.map(sketch,guard)))
        found = [x for some in pool.map(shard,sorted(ROOT.glob("*.parquet"))) for x in some]
    groups,dropped = {},0
    for g,b in found:
        if (np.unpackbits(bits^b,axis=1).sum(1)<=np.array(near)).any():
            dropped += 1
            continue
        old = groups.setdefault(g["image"],g)
        if old is not g:
            old["targets"] += [t for t in g["targets"] if t[0] not in {u[0] for u in old["targets"]}]
    rows = [g for g in groups.values() if g["targets"]]
    atomic(ROOT/"all.json",dict(source="mlfoundations-cua-dev",license="none stated",groups=rows))
    t = [small(g["size"],b) for g in rows for _,b in g["targets"]]
    print("DONE",len(rows),"screens",len(t),"targets",sum(t),"iconic; dropped",dropped,Counter(g["source"] for g in rows),flush=True)


def visits(seed,count,labels=4,share=.7,video=False):
    """One visit is a screen with a few targets. Targets never repeat across visits; icons come first."""
    rng = random.Random(seed+31)
    out = []
    extra = json.loads((ROOT/"all.json").read_bytes())["groups"]
    clean = [g for g in extra if g["source"]=="icons"]+[g for g in split(seed)["train"] if g["source"] in ("element","pro")]
    parts = ((extra,.68),(split(seed)["train"],.32)) if video else ((clean,1),)
    for rows,want in parts:
        pool = []
        for g in rows:
            targets = g["targets"][:]
            rng.shuffle(targets)
            icons = [t for t in targets if small(g["size"],t[1])]
            rest = [t for t in targets if not small(g["size"],t[1])]
            for turn in range(20):
                take = icons[:round(labels*share)]
                del icons[:len(take)]
                more = rest[:labels-len(take)]
                del rest[:len(more)]
                if not take:
                    break
                pool.append((0 if g["source"]=="icons" else 1+turn+rng.random(),dict(g,targets=take+more)))
        pool.sort(key=lambda p:p[0])
        out += [g for _,g in pool[:round(count*want)]]
    rng.shuffle(out)
    return out


if __name__=="__main__":
    stage()
    v = visits(23,1550)
    t = [(g["source"],small(g["size"],b)) for g in v for _,b in g["targets"]]
    print("VISITS",len(v),Counter(g["source"] for g in v),"targets",len(t),"iconic",sum(i for _,i in t))
    held = [(g["size"],b) for g in split(23)["held"] for _,b in g["targets"]]
    print("HELD iconic",sum(small(*h) for h in held),"of",len(held))
