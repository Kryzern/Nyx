"""Bounded GroundCUA sample from the MIT-labelled upstream dataset, training only."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
import random
import re
import time
from urllib.parse import quote

from PIL import Image
import requests

from region_data import ROOT, SCREENS, SEED, atomic, digest
from windows_data import box


REV = "5d6845b0116029d46ec762e734701c5b8ce207c3"
SOURCE = "ServiceNow/GroundCUA"
APPS = ("Blender","GIMP","FreeCAD","QGIS","Krita","Inkscape","Scribus","Audacity",
        "LibreOffice Calc","LibreOffice Draw","LibreOffice Impress","LibreOffice Writer",
        "VSCode","RStudio","PyCharm","Qt Creator","OBS Studio","OpenShot","Darktable",
        "MuseScore","Shotcut","Gnumeric","Zotero","GNU Octave","OpenToonz")


def fetch(stem):
    def get(name):
        url = f"https://huggingface.co/datasets/{SOURCE}/resolve/{REV}/"+quote(name)
        with requests.get(url,stream=True,timeout=(5,12)) as r:
            r.raise_for_status()
            raw = r.raw.read((10<<20)+1,decode_content=True)
            if len(raw)>10<<20:
                raise ValueError("File too large")
            return raw
    try:
        labels = json.loads(get("data/"+stem+".json"))
        raw = get("images/"+stem+".png")
        with Image.open(io.BytesIO(raw)) as im:
            if im.format!="PNG" or im.width*im.height>16000000:
                return
            key = digest(im.convert("RGB").tobytes())
            unique = {}
            for row in labels:
                text = " ".join((row["text"] or "").casefold().split())
                if (row["image_path"]!=stem+".png" or not 2<=len(text)<=100
                        or "<|" in text or text in {"cursor","icon","button","text","unknown"}):
                    continue
                try:
                    rect = tuple(box(row["bbox"],im.size))
                except (ValueError,TypeError):
                    continue
                unique.setdefault(text,set()).add(rect)
        choices = [(t,next(iter(rs))) for t,rs in unique.items() if len(rs)==1]
        random.Random(key).shuffle(choices)
        chosen = {}
        for t,(l,u,r,b) in choices:
            if (r-l)*(b-u)<.08:
                chosen.setdefault((l,u,r,b),t)
        if len(chosen)<4:
            return
        targets = [(t,rect) for rect,t in list(chosen.items())[:4]]
        return dict(image=key,sha256=digest(raw),targets=targets,name=stem+".png"),raw
    except (requests.RequestException,KeyError,ValueError,TypeError,OSError,AttributeError):
        return


def stage():
    url = f"https://huggingface.co/api/datasets/{SOURCE}/revision/{REV}"
    d = requests.get(url,timeout=35).json()
    if d["sha"]!=REV or d["cardData"]["license"]!="mit":
        raise ValueError("Unverified dataset revision or license")
    files = {i["rfilename"] for i in d["siblings"]}
    rng = random.Random(SEED)
    sources = {}
    for app in APPS:
        stems = sorted(s[5:-5] for s in files if s.startswith("data/"+app+"/")
                       and re.fullmatch(r"data/[^/]+/[0-9a-f]{64}\.json",s)
                       and "images/"+s[5:-5]+".png" in files)
        rng.shuffle(stems)
        sources[app] = stems[:18]
    order = [stems[i] for i in range(18) for stems in sources.values() if i<len(stems)]
    seen = {row["image"] for row in json.loads((ROOT/"train.json").read_bytes())["groups"]}
    for path in (ROOT.parent/"atlas_eval").glob("*.png"):
        with Image.open(path) as im:
            seen.add(digest(im.convert("RGB").tobytes()))
    groups = []
    until = time.monotonic()+165
    with ThreadPoolExecutor(8) as pool:
        for i in range(0,len(order),32):
            for item in pool.map(fetch,order[i:i+32]):
                if item and item[0]["image"] not in seen:
                    group,raw = item
                    seen.add(group["image"])
                    (SCREENS/(group["image"]+".png")).write_bytes(raw)
                    groups.append(group)
            print(i,len(groups),flush=True)
            atomic(ROOT/"groundcua.json",dict(source=SOURCE,revision=REV,license="mit",groups=groups[:320]))
            if len(groups)>=320 or time.monotonic()>until:
                break


if __name__=="__main__":
    stage()
