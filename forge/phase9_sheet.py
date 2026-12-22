"""Full Holo compares the proposed close-ups on one sheet and clicks once. Labels only mark answers."""
import argparse
import json
from pathlib import Path
import statistics
import time

from PIL import Image
import torch

from innerzoom import DETAIL
from phase8_base import BASE, OUT as BASELINE, Stock, hit, subset
from phase9_reader import OUT
from region_data import atomic
from zoom_pointer import around


GAP = 32


def sheet(image,rects,tile=DETAIL):
    """Close-ups stacked with a gap. Returns the sheet and where each one sits."""
    w,h = tile
    page = Image.new("RGB",(w,len(rects)*h+(len(rects)-1)*GAP),(128,128,128))
    for i,r in enumerate(rects):
        page.paste(image.crop(r).resize(tile,Image.Resampling.LANCZOS),(0,i*(h+GAP)))
    return page


def back(xy,rects,size,tile=DETAIL):
    """Sheet point to screen point, and which close-up it was in."""
    w,h = tile
    y = xy[1]*(len(rects)*h+(len(rects)-1)*GAP)
    i = min(len(rects)-1,int(y//(h+GAP)))
    v = min(1.,(y-i*(h+GAP))/h)
    l,t,r,b = rects[i]
    return [(l+xy[0]*(r-l))/size[0],(t+v*(b-t))/size[1]],i


def main(a):
    rows = subset(json.loads((BASE/"manifest.json").read_bytes()),a.every)
    trace = json.loads(Path(a.trace).read_bytes())["trace"]
    if [(r["image"],r["label"]) for r in rows]!=[(r["image"],r["label"]) for r in trace]:
        raise ValueError("Unpaired trace")
    first = ([json.loads(l) for l in (BASELINE/f"4b-16777216-every{a.every}.jsonl").read_text().splitlines()]
             if a.holo else None)
    if first and [r["id"] for r in first]!=[r["id"] for r in rows]:
        raise ValueError("Unpaired baseline")
    pick = range(0,len(rows),a.step)
    model = Stock("4b")
    out,last = [],None
    for n,i in enumerate(pick,1):
        row,t = rows[i],trace[i]
        if row["image"]!=last:
            with Image.open(BASE/"images"/row["image"]) as im:
                image = im.convert("RGB")
            last = row["image"]
        size = image.size
        places = [tuple(p) for p in t["places"]][:a.places]
        if first and first[i]["xy"]:
            own = first[i]["xy"]
            # Holo's own first guess earns a panel unless one already shows that spot well.
            if all(abs(own[0]-p[0])*size[0]>200 or abs(own[1]-p[1])*size[1]>115 for p in places):
                places.append(tuple(own))
        rects = [around(size,p) for p in places]
        start = time.perf_counter()
        xy,_,tokens = model.locate(sheet(image,rects),row["label"],1<<26)
        ms = (time.perf_counter()-start)*1000
        point,panel = back(xy,rects,size) if xy else (None,None)
        out.append(dict(id=row["id"],xy=point,panel=panel,panels=len(rects),ms=ms,tokens=tokens,
                        hit=hit(point,row["box"]),ours=t["hit"]))
        if n%40==0 or n==len(pick):
            print("SHEET",a.name,n,"hits",round(100*sum(r["hit"] for r in out)/n,1),"ours",
                  round(100*sum(r["ours"] for r in out)/n,1),"panels",round(sum(r["panels"] for r in out)/n,2),
                  "ms",round(statistics.median(r["ms"] for r in out)),flush=True)
    atomic(OUT/f"sheet-{a.name}.json",out)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("name")
    p.add_argument("--every",type=int,default=5)
    p.add_argument("--step",type=int,default=1)
    p.add_argument("--places",type=int,default=3)
    p.add_argument("--holo",action="store_true",help="add stock Holo's own first guess as a panel")
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.84)
    main(a)
