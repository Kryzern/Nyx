"""Where does accuracy go? Stock Holo on tiles that contain the target, and on its own zooms.

The "oracle" modes choose the tile with the label box. They are ceilings, never achievable scores.
"""
import argparse
import json
import statistics
import time

from PIL import Image
import torch

from innerzoom import DETAIL
from phase8_base import BASE, OUT, Stock, hit, subset
from phase8_tiles import TILES
from tile_pointer import layout


def oracle(size,box,tile):
    """The tile whose middle is nearest the target, among tiles that contain its center."""
    x,y = (box[0]+box[2])/2*size[0],(box[1]+box[3])/2*size[1]
    rects = layout(size,tile)
    inside = [r for r in rects[1:] if r[0]<=x<r[2] and r[1]<=y<r[3]] or rects[:1]
    return min(inside,key=lambda r:abs((r[0]+r[2])/2-x)+abs((r[1]+r[3])/2-y))


def around(size,xy,tile):
    l,t = (min(max(round(n*v)-d//2,0),max(0,n-d)) for n,v,d in zip(size,xy,tile))
    return (l,t,min(size[0],l+tile[0]),min(size[1],t+tile[1]))


def run(model,mode,tile,every):
    rows = subset(json.loads((BASE/"manifest.json").read_bytes()),every)
    first = [json.loads(l) for l in (OUT/f"4b-16777216-every{every}.jsonl").read_text().splitlines()]
    path = OUT/f"diag-{mode}-{tile}-every{every}.jsonl"
    done = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    with path.open("a",encoding="utf8") as f:
        for i in range(len(done),len(rows)):
            row,prior = rows[i],first[i]
            if row["id"]!=prior["id"]:
                raise ValueError("Unpaired baseline")
            with Image.open(BASE/"images"/row["image"]) as im:
                image = im.convert("RGB")
            rect = (oracle(image.size,row["box"],TILES[tile]) if mode=="oracle"
                    else around(image.size,prior["xy"],TILES[tile]))
            view = image.crop(rect).resize(DETAIL,Image.Resampling.LANCZOS)
            start = time.perf_counter()
            xy,_,_ = model.locate(view,row["label"],DETAIL[0]*DETAIL[1])
            ms = (time.perf_counter()-start)*1000
            if xy is not None:
                xy = [(rect[k]+xy[k]*(rect[k+2]-rect[k]))/image.size[k] for k in (0,1)]
            done.append(dict(id=row["id"],box=row["box"],rect=rect,xy=xy,ms=ms,hit=hit(xy,row["box"])))
            f.write(json.dumps(done[-1])+"\n")
            f.flush()
    n = sum(r["hit"] for r in done)
    print("DONE",mode,tile,n,"/",len(done),round(100*n/len(done),1),"median ms",
          round(statistics.median(r["ms"] for r in done)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("jobs",nargs="+",help="mode:tile, e.g. oracle:native zoom:close")
    p.add_argument("--every",type=int,default=5)
    args = p.parse_args()
    torch.set_num_threads(3)
    model = Stock("4b")
    for job in args.jobs:
        run(model,*job.split(":"),args.every)
