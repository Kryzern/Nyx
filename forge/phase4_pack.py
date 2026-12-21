"""Build an allowlisted, hash-checked pilot bundle. No cloud calls or credentials."""
import hashlib
import json
from pathlib import Path
import time
from zipfile import ZIP_STORED, ZipFile

from region_data import RESULTS, ROOT, atomic, digest


CODE = ("adaptive", "atlas_replay", "attention", "fast_ground", "holo", "lora",
        "phase4", "phase4_check", "pointer", "region_data", "region_train",
        "replay", "spatial_head", "windows_data")
OUT = RESULTS/"nyx_phase4"


def inputs():
    for name in CODE:
        yield Path(__file__).with_name(name+".py")
    source = ROOT/json.loads((ROOT/"current.json").read_bytes())["run_id"]
    index = json.loads((source/"checkpoints.json").read_bytes())
    best = index["best"]
    if digest((source/best["file"]).read_bytes())!=best["sha256"]:
        raise ValueError("Source checkpoint mismatch")
    yield ROOT/"current.json"
    yield source/"checkpoints.json"
    yield source/best["file"]
    yield source/f"dev-{best['step']}.json"
    yield ROOT/"train.json"
    groups = json.loads((ROOT/"train.json").read_bytes())["groups"]
    splits = RESULTS/"nyx_ground/splits.json"
    held = json.loads(splits.read_bytes())
    excluded = {name[:12] for part in ("dev","test") for name,_,_ in held[part]}
    if len({g["image"] for g in groups})!=len(groups):
        raise ValueError("Duplicate training images")
    for group in groups:
        path = ROOT/"screens"/(group["image"]+".png")
        if group["name"][:12] in excluded or digest(path.read_bytes())!=group["sha256"]:
            raise ValueError("Invalid split or training screenshot")
        yield path
    for name,_,_ in held["dev"]:
        yield RESULTS/"atlas_eval"/name


def build():
    OUT.mkdir(exist_ok=True)
    tmp = OUT/"pilot.part"
    dest = OUT/"pilot.zip"
    with ZipFile(tmp,"w",compression=ZIP_STORED) as bundle:
        for path in inputs():
            bundle.write(path,path.resolve().relative_to(RESULTS.parent).as_posix())
        dev = json.loads((RESULTS/"nyx_ground/splits.json").read_bytes())["dev"]
        bundle.writestr("results/nyx_ground/splits.json",json.dumps({"dev":dev}))
    with ZipFile(tmp) as bundle:
        if bundle.testzip() is not None:
            raise IOError("Transfer archive failed CRC check")
        count = len(bundle.namelist())
    with tmp.open("rb") as f:
        sha = hashlib.file_digest(f,"sha256").hexdigest()
    tmp.replace(dest)
    meta = dict(ts=time.time(),sha256=sha,bytes=dest.stat().st_size,files=count)
    atomic(OUT/"bundle.json",meta)
    print(dest,meta)


if __name__=="__main__":
    build()
