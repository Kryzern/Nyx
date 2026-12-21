"""Stage four unique targets per training screen without downloading the 71 GB archive."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import random
import re
import struct
import time
import zipfile
import zlib

from PIL import Image

from atlas_replay import Archive, RESULTS, read_range
from windows_data import ATLAS, atlas_labels, box, prefix


ROOT = RESULTS/"nyx_region"
SCREENS = ROOT/"screens"
SEED = 80931
GROUPS = 2500
BLOCK = 32 << 20


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def atomic(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def candidates():
    rng = random.Random(SEED)
    labels = {}
    for name, elements in atlas_labels(prefix("windows_splited.json",32 << 20)):
        group = re.split(r"_(?:before|after|sub\d+)",name,maxsplit=1)[0]
        if not re.fullmatch(r"\d{8}_\d{6}",group):
            continue
        # Match ground.py's ten-minute split; neither test nor dev is eligible.
        if int(digest(group[:12].encode())[:8],16)%20 < 2:
            continue
        unique = {}
        for item in elements:
            instruction = " ".join((item["instruction"] or "").split()).casefold()
            if not instruction or len(instruction)>180 or "<|" in instruction:
                continue
            try:
                coords = tuple(box(item["bbox"]))
            except (TypeError,ValueError):
                continue
            unique.setdefault(instruction,set()).add(coords)
        targets = [(text,next(iter(rects))) for text,rects in unique.items() if len(rects)==1]
        rng.shuffle(targets)
        distinct = {coords:text for text,coords in targets}
        if len(distinct)>=4:
            labels[name] = [(text,coords) for coords,text in list(distinct.items())[:4]]
    with zipfile.ZipFile(Archive()) as archive:
        entries = sorted((i for i in archive.infolist() if i.filename in labels and
                          not i.compress_type and i.file_size < 12<<20),key=lambda i:i.header_offset)
    print("eligible screens",len(entries),flush=True)
    return entries,labels


def pixels(raw):
    with Image.open(io.BytesIO(raw)) as im:
        if im.width*im.height>24000000:
            raise ValueError("Oversized image")
        return digest(im.convert("RGB").tobytes())


def extract(block, start, entry):
    pos = entry.header_offset-start
    if block[pos:pos+4]!=b"PK\x03\x04":
        raise ValueError("Unexpected ZIP header")
    n,extra = struct.unpack_from("<HH",block,pos+26)
    if block[pos+30:pos+30+n].decode()!=entry.filename:
        raise ValueError("Unexpected image name")
    pos += 30+n+extra
    raw = block[pos:pos+entry.file_size]
    if len(raw)!=entry.file_size or zlib.crc32(raw)!=entry.CRC:
        raise IOError("Image integrity check failed")
    return raw


def stage():
    SCREENS.mkdir(exist_ok=True,parents=True)
    if (ROOT/"train.json").exists():
        raise FileExistsError("Dataset already staged")
    entries,labels = candidates()
    holdout = json.loads((RESULTS/"nyx_ground/splits.json").read_bytes())
    seen = {pixels((RESULTS/"atlas_eval"/name).read_bytes())
            for part in ("dev","test") for name,_,_ in holdout[part]}
    groups = []
    def get(block):
        start,end,items = block
        raw = read_range(0,start,end-start)
        return [(item.filename,extract(raw,start,item)) for item in items]
    blocks = []
    for item in entries:
        end = item.header_offset+item.file_size+512
        if end>6<<30:
            break
        if not blocks or end-blocks[-1][0]>BLOCK:
            blocks.append([item.header_offset,end,[]])
        blocks[-1][1] = end
        blocks[-1][2].append(item)
    with ThreadPoolExecutor(max_workers=4) as workers:
        for i in range(0,len(blocks),4):
            for batch in workers.map(get,blocks[i:i+4]):
                for name,raw in batch:
                    key = pixels(raw)
                    if key in seen:
                        continue
                    seen.add(key)
                    (SCREENS/(key+".png")).write_bytes(raw)
                    groups.append(dict(name=name,image=key,sha256=digest(raw),targets=labels[name]))
                    if len(groups)==GROUPS:
                        random.Random(SEED).shuffle(groups)
                        atomic(ROOT/"train.json",dict(atlas=ATLAS,seed=SEED,groups=groups))
                        print("ready",len(groups),flush=True)
                        return
                atomic(ROOT/"stage.json",dict(ts=time.time(),screens=len(groups),total=GROUPS))
                print("screens",len(groups),flush=True)
    raise ValueError(f"Only {len(groups)} eligible unique screenshots within staging budget")


if __name__=="__main__":
    stage()
