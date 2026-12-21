"""Stage disjoint selector supervision, never feed test rows to the selector fit."""
from concurrent.futures import ThreadPoolExecutor
import json
import random
import re
from zipfile import ZipFile

from PIL import Image
import requests

from groundcua import APPS, REV, SOURCE, fetch
from region_data import ROOT as ATLAS_ROOT, SCREENS, SEED, atomic, digest
from screenspot_pro import BASE


ROOT = ATLAS_ROOT.parent/"nyx_phase6"
DATA = ROOT/"data"
PARENT = ATLAS_ROOT.parent/"nyx_phase4/d85f9f9139d24e85a67508df6fa2a0c8"
COUNT = 192


def candidates():
    url = f"https://huggingface.co/api/datasets/{SOURCE}/revision/{REV}"
    result = requests.get(url,timeout=40)
    result.raise_for_status()
    d = result.json()
    if d["sha"]!=REV or d["cardData"]["license"]!="mit":
        raise ValueError("Changed GroundCUA revision or license")
    files = {r["rfilename"] for r in d["siblings"]}
    previously = json.loads((PARENT/"mixture.json").read_bytes())["groundcua"]["groups"]
    used = {row["name"][:-4] for row in previously}
    rng = random.Random(SEED+6)
    per_app = []
    for app in APPS:
        paths = sorted(s[5:-5] for s in files if s.startswith("data/"+app+"/")
                       and re.fullmatch(r"data/[^/]+/[0-9a-f]{64}\.json",s)
                       and s[5:-5] not in used and "images/"+s[5:-5]+".png" in files)
        rng.shuffle(paths)
        per_app.append(paths[:14])
    return [items[i] for i in range(14) for items in per_app if i<len(items)]


def holdouts():
    # Exclusion only. Read filenames and image digests, never target coordinates.
    seen = set()
    for path in (ATLAS_ROOT.parent/"atlas_eval").glob("*.png"):
        with Image.open(path) as im:
            seen.add(digest(im.convert("RGB").tobytes()))
    spot = ATLAS_ROOT.parent/"screenspot_v2"
    with ZipFile(spot/"screenspotv2_image.zip") as archive:
        for row in json.loads((spot/"screenspot_desktop_v2.json").read_bytes()):
            if row["data_source"]=="windows":
                with archive.open("screenspotv2_image/"+row["img_filename"]) as f,Image.open(f) as im:
                    seen.add(digest(im.convert("RGB").tobytes()))
    pro = {r["sha256"] for r in json.loads((BASE/"manifest.json").read_bytes())}
    return seen,pro


def stage():
    DATA.mkdir(exist_ok=True,parents=True)
    if (DATA/"train.json").exists():
        raise FileExistsError("Reuse the existing selector training pool")
    seen,pro = holdouts()
    groups = json.loads((ATLAS_ROOT/"train.json").read_bytes())["groups"]
    random.Random(SEED+6).shuffle(groups)
    atlas = []
    for g in groups:
        bucket = int(digest(g["name"][:12].encode())[:8],16)%20
        if bucket>=2 and g["image"] not in seen and g["sha256"] not in pro:
            atlas.append(dict(g,source="atlas"))
            seen.add(g["image"])
        if len(atlas)==COUNT:
            break
    previous = json.loads((PARENT/"mixture.json").read_bytes())
    seen.update(previous["order"])
    order = candidates()
    extra = []
    with ThreadPoolExecutor(6) as pool:
        for i in range(0,len(order),24):
            for item in pool.map(fetch,order[i:i+24]):
                if not item:
                    continue
                group,raw = item
                if group["image"] in seen or group["sha256"] in pro:
                    continue
                seen.add(group["image"])
                (DATA/(group["image"]+".png")).write_bytes(raw)
                extra.append(dict(group,source="groundcua"))
                if len(extra)==COUNT:
                    break
            print("GroundCUA",len(extra),flush=True)
            if len(extra)==COUNT:
                break
    if not atlas or len(extra)<COUNT//2:
        raise ValueError("Not enough verified examples")
    groups = atlas+extra
    random.Random(SEED+7).shuffle(groups)
    atomic(DATA/"train.json",dict(seed=SEED+6,groundcua_revision=REV,groups=groups))
    print("Ready",len(groups),"screens",4*len(groups),"labels",flush=True)


def training():
    for group in json.loads((DATA/"train.json").read_bytes())["groups"]:
        folder = DATA if group["source"]=="groundcua" else SCREENS
        path = folder/(group["image"]+".png")
        if digest(path.read_bytes())!=group["sha256"]:
            raise ValueError("Changed training image")
        with Image.open(path) as im:
            screen = im.convert("RGB")
        for text,box in group["targets"]:
            yield screen,dict(image=group["image"],label=text,box=box,source=group["source"])


if __name__=="__main__":
    stage()
