"""More GroundCUA training screens (MIT), up to eight labels each. Holdouts are excluded by image.

Screens live outside the repo drive: set NYX_DATA, default D:/nyx_data.
"""
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import random
import re
import sys
from urllib.parse import quote

from PIL import Image
import requests

from groundcua import APPS, REV, SOURCE
from phase6_data import DATA as PHASE6, PARENT, holdouts
from region_data import SEED, atomic, digest
from windows_data import box


ROOT = Path(os.environ.get("NYX_DATA","D:/nyx_data"))/"groundcua"
LABELS = 8
VAGUE = {"cursor","icon","button","text","unknown"}


def get(name,limit=12<<20):
    url = f"https://huggingface.co/datasets/{SOURCE}/resolve/{REV}/"+quote(name)
    with requests.get(url,stream=True,timeout=(5,20)) as r:
        r.raise_for_status()
        raw = r.raw.read(limit+1,decode_content=True)
    if len(raw)>limit:
        raise ValueError("File too large")
    return raw


def fetch(stem):
    try:
        rows = json.loads(get("data/"+stem+".json"))
        raw = get("images/"+stem+".png")
        with Image.open(io.BytesIO(raw)) as im:
            if im.format!="PNG" or im.width*im.height>16000000:
                return None
            size = im.size
            key = digest(im.convert("RGB").tobytes())
        unique = {}
        for row in rows:
            text = " ".join((row["text"] or "").split())
            if (row["image_path"]!=stem+".png" or not 2<=len(text)<=100
                    or "<|" in text or text.casefold() in VAGUE):
                continue
            try:
                rect = tuple(box(row["bbox"],size))
            except (ValueError,TypeError):
                continue
            unique.setdefault(text.casefold(),{}).setdefault(rect,text)
        # A label that names two places on screen has no single right answer.
        found = [(next(iter(r.values())),next(iter(r))) for r in unique.values() if len(r)==1]
        random.Random(key).shuffle(found)
        chosen = {}
        for text,(l,t,r,b) in found:
            if (r-l)*(b-t)<.08:
                chosen.setdefault((l,t,r,b),text)
        if len(chosen)<4:
            return None
        return dict(image=key,sha256=digest(raw),name=stem+".png",size=list(size),source="groundcua",
                    targets=[(t,rect) for rect,t in list(chosen.items())[:LABELS]]),raw
    except (requests.RequestException,KeyError,ValueError,TypeError,OSError,AttributeError):
        return None


def stage(count,name="train"):
    ROOT.mkdir(parents=True,exist_ok=True)
    index = ROOT/(name+".json")
    groups = json.loads(index.read_bytes())["groups"] if index.exists() else []
    meta = requests.get(f"https://huggingface.co/api/datasets/{SOURCE}/revision/{REV}",timeout=40)
    meta.raise_for_status()
    meta = meta.json()
    if meta["sha"]!=REV or meta["cardData"]["license"]!="mit":
        raise ValueError("Changed GroundCUA revision or license")
    seen,pro = holdouts()
    used = {g["name"][:-4] for g in groups}
    used |= {g["name"][:-4] for g in json.loads((PARENT/"mixture.json").read_bytes())["groundcua"]["groups"]}
    used |= {g["name"][:-4] for g in json.loads((PHASE6/"train.json").read_bytes())["groups"]
             if g["source"]=="groundcua"}
    seen |= {g["image"] for g in groups}
    # A second index lets a download run while a comparison still trains from the first.
    for other in ROOT.glob("*.json"):
        if other!=index:
            earlier = json.loads(other.read_bytes())["groups"]
            used |= {g["name"][:-4] for g in earlier}
            seen |= {g["image"] for g in earlier}
    files = {r["rfilename"] for r in meta["siblings"]}
    rng = random.Random(SEED+8)
    per_app = []
    for app in APPS:
        stems = sorted(s[5:-5] for s in files if s.startswith("data/"+app+"/")
                       and re.fullmatch(r"data/[^/]+/[0-9a-f]{64}\.json",s)
                       and s[5:-5] not in used and "images/"+s[5:-5]+".png" in files)
        rng.shuffle(stems)
        per_app.append(stems)
    order = [items[i] for i in range(max(map(len,per_app))) for items in per_app if i<len(items)]
    with ThreadPoolExecutor(8) as pool:
        for i in range(0,len(order),32):
            for item in pool.map(fetch,order[i:i+32]):
                if item and item[0]["image"] not in seen and item[0]["sha256"] not in pro:
                    group,raw = item
                    seen.add(group["image"])
                    (ROOT/(group["image"]+".png")).write_bytes(raw)
                    groups.append(group)
            atomic(index,dict(revision=REV,license="mit",groups=groups))
            print(len(groups),"screens",sum(len(g["targets"]) for g in groups),"labels",flush=True)
            if len(groups)>=count:
                return


if __name__=="__main__":
    stage(int(sys.argv[1]) if len(sys.argv)>1 else 1500,*sys.argv[2:3])
