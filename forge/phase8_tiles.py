"""Collect every cached view's guesses for one split. Resumable; labels are stored, never used."""
import argparse
import json
from pathlib import Path
import statistics
import time

from PIL import Image
import torch

from adaptive import measured
from innerzoom import engine
from phase4b_eval import targets
from phase6_data import training
from phase8_base import subset
from screenspot_pro import BASE
from tile_pointer import TilePointer


OUT = Path(__file__).resolve().parents[1]/"results"/"nyx_phase8"/"tiles"
TILES = {"native":(1344,768),"close":(896,512),"closer":(672,384)}


def pro(every):
    for r in subset(json.loads((BASE/"manifest.json").read_bytes()),every):
        with Image.open(BASE/"images"/r["image"]) as im:
            yield im.convert("RGB"),r


def source(part,every):
    if part=="pro":
        return pro(every)
    rows = training() if part=="train" else targets(part)
    return (x for i,x in enumerate(rows) if i%every==0)


def collect(net,part,tile,every,limit):
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/f"{part}-{tile}-every{every}.jsonl"
    done = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    pointer = TilePointer(net,TILES[tile])
    looks,asks = [],[]
    last = None
    with path.open("a",encoding="utf8") as f:
        for i,(image,r) in enumerate(source(part,every)):
            if limit and i>=limit:
                break
            if i<len(done):
                if (done[i]["image"],done[i]["label"])!=(r["image"],r["label"]):
                    raise ValueError("Incompatible partial results")
                continue
            if r["image"]!=last:
                read,ms = measured(lambda:pointer.look(image))
                looks.append(ms)
                last = r["image"]
            points,ms = measured(lambda:pointer.ask(r["label"]))
            asks.append(ms)
            f.write(json.dumps(dict(image=r["image"],label=r["label"],box=list(r["box"]),
                                    size=list(image.size),rects=pointer.rects,points=points,ask_ms=ms))+"\n")
            f.flush()
            if (i+1)%40==0:
                print(part,tile,i+1,"look ms",round(statistics.median(looks)),"ask ms",
                      round(statistics.median(asks)),flush=True)
    print("DONE",part,tile,"looks",len(looks),"peak GiB",
          round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part",choices=("train","dev","test","screenspot","pro"))
    p.add_argument("tiles",nargs="+",choices=TILES)
    p.add_argument("--every",type=int,default=1)
    p.add_argument("--limit",type=int)
    args = p.parse_args()
    torch.set_num_threads(3)
    net = engine()
    for tile in args.tiles:
        collect(net,args.part,tile,args.every,args.limit)
