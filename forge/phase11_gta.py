"""Stage icon-shaped controls from the Office, browser and settings screens of Click-100k (its `gta-images`).

Each request is a control's own accessibility name, so an icon is paired with what the program calls it.
No licence is stated. `python phase11_gta.py` reads NYX_DATA/click100k/gta.
"""
from collections import Counter, defaultdict
import hashlib
import io
import json
import random
import re

from PIL import Image
import pyarrow.parquet as pq

from phase10_data import DATA, ROOT, keep
from phase9_click import request
from phase9_train import small
from region_data import atomic


COUNT = 20000


def stage(count=COUNT,seed=23):
    where = defaultdict(list)
    files = [pq.ParquetFile(f) for f in sorted((DATA/"click100k"/"gta").glob("*.parquet"))]
    cols = ["image_path","easyr1_prompt","bbox","image_width","image_height"]
    for n,f in enumerate(files):
        for i,r in enumerate(f.read(columns=cols).to_pylist()):
            if "gta-images" not in r["image_path"]:
                continue
            (l,t,x,y),w,h = r["bbox"],r["image_width"],r["image_height"]
            text = re.sub(r'^Click on "(.*)"$',r"\1",request(r["easyr1_prompt"]))
            box = [l/w,t/h,x/w,y/h]
            if small((w,h),box) and re.search(r"[A-Za-z]{3}",text) and len(text)<=60:
                where[r["image_path"]].append((n,i,text,box))
    names = sorted(where)
    names = random.Random(seed).sample(names,min(count,len(names)))
    print("SCREENS with icon-shaped targets",len(where),"taking",len(names),flush=True)
    per = defaultdict(list)
    for name in names:
        per[where[name][0][0]].append(name)
    for n,f in enumerate(files):                # The pictures are read one row group at a time to spare memory
        at = {where[k][0][1]:k for k in per[n]}
        start = 0
        for g in range(f.metadata.num_row_groups):
            rows = f.metadata.row_group(g).num_rows
            local = sorted(i-start for i in at if start<=i<start+rows)
            if local:
                col = f.read_row_group(g,columns=["images"]).column(0).take(local).to_pylist()
                for i,v in zip(local,col):
                    yield v[0]["bytes"],[[t,b] for _,_,t,b in where[at[i+start]]]
            start += rows


def tidy(cap=3):
    """Drop names that say nothing about the picture, and stop common toolbar buttons from filling the mix."""
    path = ROOT/"gta.json"
    seen,out = Counter(),[]
    for g in json.loads(path.read_bytes())["groups"]:
        good = []
        for t,b in g["targets"]:
            key = " ".join(re.findall(r"[a-z]+",t.casefold())[:3])
            if re.match(r"class:|ad choice|system$|stop$",t.casefold()) or " - " in t or seen[key]>=cap:
                continue
            seen[key] += 1
            good.append([t,b])
        if good:
            out.append(dict(g,targets=good))
    atomic(path,dict(groups=out))
    print("TIDY",len(out),"screens",len(seen),"different names",flush=True)


def merged():
    """The same screenshot appears once per control; put its controls back together."""
    screens = {}
    for raw,targets in stage():
        have = screens.setdefault(hashlib.sha256(raw).digest(),(raw,[]))[1]
        have += [t for t in targets if t not in have]
    print("MERGED",len(screens),"screens",sum(len(t) for _,t in screens.values()),"targets",flush=True)
    return screens.values()


if __name__=="__main__":
    keep("gta",[lambda raw=raw,t=t:(Image.open(io.BytesIO(raw)),t) for raw,t in merged()])
    tidy()
