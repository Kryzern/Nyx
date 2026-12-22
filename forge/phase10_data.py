"""Phase 10 practice mix: labels whose boxes come from the interface itself, drawn from five sources.

molmo   MolmoPoint-GUISyn, rendered desktops (Apache 2.0)     requests, mostly icons; pages by Claude Sonnet
atlas   OS-Atlas Windows, real screens (Apache 2.0)            names, mostly icons
click   the Click-100k part that worked in phase 9             requests
desk    DeskForge-1M preview clicks (MIT)                      requests
mac     Screen2AX-Tree (Apache 2.0)                            names

`python phase10_data.py <source>` stages one source; `check` prints the mix. The hand-labelled icon screens
never train: they are a second held-out check.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
import itertools
import json
import random
import re
import sys
import tarfile
import threading
import urllib.request
import zipfile

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from phase8_data import ROOT as CUA
from phase8_tiles import BASE
from phase9_click import sketch, split
from phase9_icons import ROOT as VIDEO
from phase9_train import small, spoken
from region_data import atomic, digest


DATA = CUA.parent
ROOT = DATA/"phase10"
HUB = "https://huggingface.co/datasets/"
# OS-Atlas is staged but unused: about 6 names in 20 cannot be answered from the screen.
SHARES = dict(molmo=.50,click=.25,desk=.20,mac=.05)
NAMES = ("atlas","mac")                        # Interface names, not requests
JUNK = re.compile(r"^(Class|AutomationID|tab-?\d|#)|https?:|[\ue000-\uf8ff]|^[\d\s.,:%/+-]+$",re.I)
LOOK = re.compile(r"^(note|see|identify|check (the|that|how|if)|view the|read|observe|notice|look|review|confirm|verify|understand)\b",re.I)


def fetch(url,path):
    if not path.exists():
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(url,part)
        part.replace(path)
    return path


def guard():
    """Sketches that training must avoid: test images loosely, held-out screens strictly."""
    test = sorted((BASE/"images").rglob("*.png"))
    held = [g["path"] for g in split(23)["held"]]+[g["path"] for g in icon_screens()]
    with ThreadPoolExecutor(8) as pool:
        bits = np.stack(list(pool.map(lambda p:sketch(Image.open(p)),[*test,*held])))
    return bits,np.array([20]*len(test)+[45]*len(held))


def icon_screens():
    return [g for g in json.loads((VIDEO/"all.json").read_bytes())["groups"] if g["source"]=="icons"]


def keep(name,items):
    """items: callables giving (image, [[label, normalized box], ...]). Filters, saves and indexes them."""
    bits,limit = guard()
    out = ROOT/name
    out.mkdir(parents=True,exist_ok=True)
    seen,lock,why = {},threading.Lock(),Counter()
    def one(job):
        try:
            got = job()
        except Exception as e:                  # One bad download must not lose the rest; it is counted.
            with lock:
                why[type(e).__name__] += 1
            return
        if got is None:
            return
        im,targets = got
        im = im.convert("RGB")
        size,by = im.size,defaultdict(set)
        for text,box in targets:
            by[" ".join(text.split()).casefold()].add(tuple(round(v,3) for v in box))
        good = [[" ".join(t.split()),[float(v) for v in b]] for t,b in targets
                if 2<=len(t)<=140 and 0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1 and (b[2]-b[0])*(b[3]-b[1])<.08
                and (b[2]-b[0])*size[0]>=7 and (b[3]-b[1])*size[1]>=7
                and len(by[" ".join(t.split()).casefold()])==1]       # One name, one place
        if not good:
            return
        near = (np.unpackbits(bits^sketch(im),axis=1).sum(1)<=limit).any()
        key = digest(im.tobytes())
        with lock:
            if near or key in seen:
                why["near a test or held-out screen" if near else "repeat"] += 1
                return
            seen[key] = dict(image=key,path=str(out/(key+".png")),size=list(size),source=name,targets=good)
        if not (out/(key+".png")).exists():
            im.save(out/(key+".png"),compress_level=1)
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(one,items))
    rows = list(seen.values())
    atomic(ROOT/(name+".json"),dict(groups=rows))
    n = [small(g["size"],b) for g in rows for _,b in g["targets"]]
    print("STAGED",name,len(rows),"screens",len(n),"targets",sum(n),"icon-shaped",dict(why),flush=True)


def molmo(files=3):
    base = DATA/"molmogui"
    base.mkdir(exist_ok=True)
    url = HUB+"allenai/MolmoPoint-GUISyn/resolve/main/desktop/train-%05d-of-00018.parquet"
    with ThreadPoolExecutor(3) as pool:
        paths = list(pool.map(lambda i:fetch(url%i,base/f"d{i}.parquet"),range(files)))
    # phase10_boxes.mjs: the whole control around each label, or null where its page renders differently here.
    whole = {r["key"]:r["boxes"] for r in map(json.loads,(base/"boxes.jsonl").read_text().splitlines())}
    def job(raw,notes,boxes):
        im = Image.open(io.BytesIO(raw))
        w,h = im.size
        out = []
        for a,box in zip(notes,boxes,strict=True):
            ask = [t for t in a["intent"] or [] if not LOOK.search(t)]
            if ask and box:
                l,t,r,b = (min(max(v,0),n) for v,n in zip(box,(w,h,w,h)))
                out.append([ask[len(a["name"])%len(ask)],[l/w,t/h,r/w,b/h]])
        return im,out
    def jobs():
        for i,p in enumerate(paths):
            count = itertools.count()
            for batch in pq.ParquetFile(p).iter_batches(32,columns=["image","annotation"]):
                for r in batch.to_pylist():
                    yield lambda r=r,key=f"{i}-{next(count)}":job(r["image"]["bytes"],r["annotation"],whole[key])
    # The pool would queue every image at once, so feed it in blocks.
    everything = list(jobs()) if files<=3 else jobs()
    keep("molmo",everything)


class Remote(io.RawIOBase):
    """A zip split over several URLs, read by range."""
    def __init__(self,parts):
        self.parts,self.pos,self.size,self.buf = parts,0,sum(n for _,n in parts),(0,b"")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self,offset,whence=0):
        self.pos = (0,self.pos,self.size)[whence]+offset
        return self.pos

    def get(self,at,n):
        out,base = b"",0
        for url,size in self.parts:
            lo,hi = max(at,base),min(at+n,base+size)
            if lo<hi:
                ask = urllib.request.Request(url,headers={"Range":f"bytes={lo-base}-{hi-base-1}"})
                out += urllib.request.urlopen(ask,timeout=60).read()
            base += size
        return out

    def read(self,n=-1):
        n = self.size-self.pos if n<0 else min(n,self.size-self.pos)
        at,buf = self.buf
        if not at<=self.pos<=self.pos+n<=at+len(buf):
            self.buf = at,buf = self.pos,self.get(self.pos,max(n,1<<20))
        out = buf[self.pos-at:self.pos-at+n]
        self.pos += len(out)
        return out


def atlas(count=1500):
    base = HUB+"OS-Copilot/OS-Atlas-data/resolve/main/desktop_domain/"
    (DATA/"atlas").mkdir(exist_ok=True)
    labels = json.loads(fetch(base+"windows_splited.json",DATA/"atlas"/"windows.json").read_bytes())
    parts = []
    for c in "abcd":
        ask = urllib.request.Request(base+"windows_image_a"+c,headers={"Range":"bytes=0-0"})
        size = urllib.request.urlopen(ask,timeout=60).headers["Content-Range"].split("/")[1]
        parts.append((base+"windows_image_a"+c,int(size)))
    where = {i.filename.split("/")[-1]:i for i in zipfile.ZipFile(Remote(parts)).infolist()}
    local = threading.local()
    rng = random.Random(4)
    rng.shuffle(labels)
    names,picked,scene = Counter(),[],set()
    for g in labels:
        screen = re.sub(r"_sub\d+","",g["img_filename"])
        if g["img_filename"] not in where or screen in scene:
            continue
        good = [(e["instruction"],e["bbox"]) for e in g["elements"]
                if not JUNK.search(e["instruction"]) and e["instruction"].isascii() and len(e["instruction"])<=60]
        icons = [t for t in good if small((16,9),t[1])]
        # Browsers and taskbars repeat the same few buttons on every screen. Favour rarer names.
        fresh = sum(names[t]<12 for t,_ in icons)
        if fresh<3:
            continue
        good = [(t,b) for t,b in good if names[t]<40]
        names.update({t for t,_ in good})
        scene.add(screen)
        picked.append((g["img_filename"],good))
        if len(picked)==count:
            break
    def job(name,targets):
        if not hasattr(local,"zip"):
            local.zip = Remote(parts)
        info = where[name]
        local.zip.seek(info.header_offset)
        head = local.zip.read(30)
        skip = 30+int.from_bytes(head[26:28],"little")+int.from_bytes(head[28:30],"little")
        local.zip.seek(info.header_offset+skip)
        raw = local.zip.read(info.compress_size)
        if info.compress_type==zipfile.ZIP_DEFLATED:
            import zlib
            raw = zlib.decompress(raw,-15)
        return Image.open(io.BytesIO(raw)),targets
    keep("atlas",[lambda n=n,t=t:job(n,t) for n,t in picked])


def desk():
    base = DATA/"deskforge"
    base.mkdir(exist_ok=True)
    url = HUB+"docling-project/DeskForge-1M/resolve/main/demo/transitions/"
    names = ("train","val","test_id","test_app","test_theme","test_resolution")
    with ThreadPoolExecutor(6) as pool:
        paths = list(pool.map(lambda n:fetch(url+n+".tar",base/(n+".tar")),names))
    items = []
    for p in paths:
        found = defaultdict(dict)
        with tarfile.open(p) as t:
            for m in t:
                key,_,kind = m.name.partition(".")
                if kind in ("before.png","transition.json"):
                    found[key][kind] = t.extractfile(m).read()
        for f in found.values():
            r = json.loads(f["transition.json"])
            ask = [v["text"] for v in r["instruction"]["variants"]] or [r["instruction"]["text"]]
            w,h = r["scene"]["width"],r["scene"]["height"]
            l,t,x,y = r["action"]["target"]["bbox_px"]
            items.append(lambda raw=f["before.png"],ask=ask[0],box=[l/w,t/h,x/w,y/h]:(Image.open(io.BytesIO(raw)),[[ask,box]]))
    keep("desk",items)


def mac():
    base = DATA/"screen2ax"
    base.mkdir(exist_ok=True)
    url = HUB+"macpaw-research/Screen2AX-Tree/resolve/main/data/train-%05d-of-00002.parquet"
    with ThreadPoolExecutor(2) as pool:
        paths = list(pool.map(lambda i:fetch(url%i,base/f"{i}.parquet"),range(2)))
    pair = lambda s:[float(v) for v in s.split(";")]
    roles = {"AXButton","AXMenuButton","AXPopUpButton","AXCheckBox","AXRadioButton"}
    def walk(node,out):
        for c in node.get("children") or []:
            name = str(c.get("description") or c.get("name") or "").replace("_"," ").strip()
            if name and c.get("position") and c.get("size") and c.get("role") in roles and name.isascii() and not JUNK.search(name):
                out.append((name,pair(c["position"])+pair(c["size"])))
            walk(c,out)
    def job(raw,tree):
        root,found = json.loads(tree),[]
        walk(root,found)
        w,h = pair(root["size"])
        return Image.open(io.BytesIO(raw)),[[n,[x/w,y/h,(x+a)/w,(y+b)/h]] for n,(x,y,a,b) in found]
    items = []
    for p in paths:
        for r in pq.read_table(p).to_pylist():
            items.append(lambda r=r:job(r["image"]["bytes"],r["accessibility"]))
    keep("mac",items)


def held(seed=23,per=7):
    """The phase 9 held-out requests, then up to `per` hand-labelled icons on each of 16 screens."""
    rng = random.Random(seed+5)
    icons = [dict(g,targets=rng.sample(g["targets"],min(per,len(g["targets"])))) for g in icon_screens()]
    return split(seed)["held"],icons


def visits(seed,count,labels=4,share=.7):
    """Screens with a few targets each, icon-shaped first. Targets never repeat."""
    rng = random.Random(seed+77)
    clean = {g["image"] for g in icon_screens()}
    out = []
    for name,part in SHARES.items():
        rows = split(seed)["train"] if name=="click" else json.loads((ROOT/(name+".json")).read_bytes())["groups"]
        pool = []
        for g in rows:
            if g["image"] in clean:
                continue
            targets = rng.sample(g["targets"],len(g["targets"]))
            icons = [t for t in targets if small(g["size"],t[1])]
            rest = [t for t in targets if not small(g["size"],t[1])]
            for turn in range(6):
                take,icons = icons[:round(labels*share)],icons[round(labels*share):]
                more,rest = rest[:labels-len(take)],rest[labels-len(take):]
                if not take and (turn or not more):
                    break
                chosen = [[spoken(t,b,rng) if name in NAMES else t,b] for t,b in take+more]
                pool.append((turn+rng.random(),dict(g,targets=chosen)))
        pool.sort(key=lambda p:p[0])
        out += [g for _,g in pool[:round(count*part)]]
    rng.shuffle(out)
    return out


if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    if sys.argv[1]=="check":
        v = visits(23,int(sys.argv[2]))
        t = [(g["source"],small(g["size"],b)) for g in v for _,b in g["targets"]]
        print("MIX",len(v),Counter(g["source"] for g in v),"targets",len(t),"icon-shaped",sum(i for _,i in t),
              "held",[sum(len(g["targets"]) for g in h) for h in held()])
    else:
        dict(molmo=molmo,atlas=atlas,desk=desk,mac=mac)[sys.argv[1]]()
