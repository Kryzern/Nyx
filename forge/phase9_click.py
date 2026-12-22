"""Stage the useful parts of Click-100k: written requests on professional desktop apps.

Reads parquet shards from NYX_DATA/click100k. Drops any screen that looks like a ScreenSpot-Pro image.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
import json
import random
import re

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from phase8_data import ROOT as CUA
from phase8_tiles import BASE
from region_data import atomic, digest


ROOT = CUA.parent/"click100k"
# In order: tutorial-video frames, element functions, recorded Windows use, mixed desktop.
SOURCES = {"professional-apps-grounding-images":"pro","element_grounding":"element",
           "pc-agent-e-images":"pcagent","omniact-images/desktop":"omniact"}
HELD = 160
RIDDLE = re.compile(r"\bclosest\b|\bnearest\b|immediately (to|above|below)|directly (vertical|horizontal)|adjacent",re.I)


def sketch(im):
    """256-bit difference hash: survives rescaling and recompression."""
    a = np.asarray(im.convert("L").resize((17,16),Image.Resampling.BOX),dtype=np.int16)
    return np.packbits(a[:,1:]>a[:,:-1])


def kind(path):
    return next((v for k,v in SOURCES.items() if k in path.replace("\\","/")),None)


def request(prompt):
    return " ".join(prompt.split("<image>")[-1].split()).strip()


def work(row):
    part,path,label,box,raw = row
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im = im.convert("RGB")
    except OSError:
        return None
    w,h = im.size
    return part,path,label,box,im,(w,h),digest(im.tobytes()),sketch(im)


def split(seed):
    """Training screens and held-out ones. Near-copies of a held-out screen leave training."""
    path = ROOT/f"split{seed}.json"
    if path.exists():
        return json.loads(path.read_bytes())
    rng = random.Random(seed+9)
    rows = json.loads((ROOT/"all.json").read_bytes())["groups"]
    for g in rows:
        g["path"] = str(ROOT/"screens"/(g["image"]+".png"))
        # Position riddles ("closest element below X") are not how people ask. Keep a few.
        g["targets"] = [t for t in g["targets"] if not RIDDLE.search(t[0]) or rng.random()<.15]
    rows = [g for g in rows if g["targets"]]
    with ThreadPoolExecutor(8) as pool:
        bits = np.stack(list(pool.map(lambda g:sketch(Image.open(g["path"])),rows)))
    order = [i for i,g in enumerate(rows) if g["source"] in ("pro","element")]
    rng.shuffle(order)
    held,near,n = [],np.zeros(len(rows),bool),0
    for i in order:
        if n>=HELD:
            break
        if near[i]:
            continue
        near |= np.unpackbits(bits^bits[i],axis=1).sum(1)<=45
        rows[i]["targets"] = rows[i]["targets"][:6]
        held.append(rows[i])
        n += len(rows[i]["targets"])
    train = [g for g,x in zip(rows,near) if not x and (g["source"]!="pcagent" or rng.random()<.3)]
    rng.shuffle(train)
    out = dict(train=train,held=held)
    atomic(path,out)
    return out


def main():
    with ThreadPoolExecutor(8) as pool:
        names = sorted((BASE/"images").rglob("*.png"))
        test = np.stack(list(pool.map(lambda p:sketch(Image.open(p)),names)))
        print("PRO",len(test),flush=True)
        groups,seen,why = {},{},Counter()
        out = ROOT/"screens"
        out.mkdir(parents=True,exist_ok=True)
        for shard in sorted(ROOT.glob("train-*.parquet")):
            table = pq.read_table(shard,columns=["image_path","easyr1_prompt"]).to_pylist()
            keep = [i for i,r in enumerate(table) if kind(r["image_path"])]
            if not keep:
                continue
            rows = pq.read_table(shard,columns=["images","image_path","easyr1_prompt","bbox","image_width","image_height"]).take(keep).to_pylist()
            todo = []
            for r in rows:
                label,(l,t,x,y) = request(r["easyr1_prompt"]),r["bbox"]
                w,h = r["image_width"],r["image_height"]
                if not (0<=l<x<=w and 0<=t<y<=h) or not 2<=len(label)<=160 or (x-l)*(y-t)/w/h>=.08:
                    why["bad box or label"] += 1
                    continue
                todo.append((kind(r["image_path"]),r["image_path"],label,(l/w,t/h,x/w,y/h),r["images"][0]["bytes"]))
            for got in pool.map(work,todo):
                if got is None:
                    why["unreadable"] += 1
                    continue
                part,path,label,box,im,size,key,bits = got
                far = int(np.unpackbits(test^bits,axis=1).sum(1).min())
                if far<=20:
                    why["looks like a test image"] += 1
                    continue
                why[part] += 1
                if key not in groups:
                    file = out/(key+".png")
                    if not file.exists():
                        im.save(file,compress_level=1)
                    groups[key] = dict(image=key,name=path,size=list(size),source=part,far=far,targets=[])
                if [label,box] not in groups[key]["targets"]:
                    groups[key]["targets"].append([label,box])
            print("SHARD",shard.name,len(groups),dict(why),flush=True)
    rows = list(groups.values())
    atomic(ROOT/"all.json",dict(source="mlfoundations/Click-100k",license="none stated",counts=dict(why),groups=rows))
    print("DONE",len(rows),"screens",sum(len(g["targets"]) for g in rows),"targets",Counter(g["source"] for g in rows),dict(why),
          "nearest test distance",np.percentile([g["far"] for g in rows],[0,1,5,50]).tolist())


if __name__=="__main__":
    main()
