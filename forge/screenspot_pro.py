"""Pinned English ScreenSpot-Pro benchmark. Evaluation-only, separate from training."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import time
from urllib.parse import quote

from PIL import Image
import requests

from windows_data import box


REPO = "likaixin/ScreenSpot-Pro"
REV = "210e78d3844251110bff86c95835ebd37a6930fa"
BASE = Path(__file__).resolve().parents[1]/"results"/"screenspot_pro"/REV


def fetch(meta):
    name = meta["rfilename"]
    target = BASE/name
    if not target.resolve().is_relative_to(BASE.resolve()) or meta["size"]>50<<20:
        raise ValueError("Unexpected benchmark file")
    def valid(raw):
        if len(raw)!=meta["size"]:
            return False
        if "lfs" in meta:
            return hashlib.sha256(raw).hexdigest()==meta["lfs"]["sha256"]
        header = f"blob {len(raw)}\0".encode()
        return hashlib.sha1(header+raw).hexdigest()==meta["blobId"]
    if target.exists() and valid(target.read_bytes()):
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"+quote(name)
    for i in range(6):
        try:
            with requests.get(url,stream=True,timeout=(8,50)) as res:
                res.raise_for_status()
                raw = res.raw.read(meta["size"]+1,decode_content=True)
                if valid(raw):
                    tmp = target.with_suffix(".part")
                    tmp.write_bytes(raw)
                    tmp.replace(target)
                    return
        except (requests.RequestException,OSError):
            pass
        time.sleep(2**i)
    raise IOError(name)


def stage():
    url = f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true"
    res = requests.get(url,timeout=30)
    res.raise_for_status()
    data = res.json()
    if data["sha"]!=REV:
        raise ValueError("Benchmark revision mismatch")
    files = {f["rfilename"]:f for f in data["siblings"]}
    labels = sorted(name for name in files if name.startswith("annotations/") and name.endswith(".json"))
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch,[files[n] for n in labels]))
        rows = [row for name in labels for row in json.loads((BASE/name).read_bytes())]
        names = sorted({"images/"+r["img_filename"] for r in rows})
        print(len(rows),"examples",len(names),"screens",sum(files[n]["size"] for n in names),flush=True)
        for i,_ in enumerate(pool.map(fetch,[files[n] for n in names]),1):
            if i%100==0:
                print(i,flush=True)
    records = []
    for r in rows:
        name = r["img_filename"]
        raw = (BASE/"images"/name).read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            if list(im.size)!=r["img_size"]:
                raise ValueError("Image size mismatch: "+name)
            bounds = r["bbox"]
            # The pinned Inventor target starts one pixel above the screen.
            # Clipping it preserves exactly the same set of hittable screen pixels.
            if r["id"]=="inventor_windows_60" and bounds==[135,-1,151,19]:
                bounds = [135,0,151,19]
            rect = box(bounds,im.size)
        records.append(dict(image=name,label=r["instruction"],box=rect,application=r["application"],
                            platform=r["platform"],ui_type=r["ui_type"],id=r["id"],
                            sha256=hashlib.sha256(raw).hexdigest()))
    tmp = BASE/"manifest.part"
    tmp.write_text(json.dumps(records))
    tmp.replace(BASE/"manifest.json")
    print("Verified",len(records),flush=True)


if __name__=="__main__":
    stage()
