"""Does the pointer find the target when handed the right close-up? Same crops stock Holo was given in phase 8.

A ceiling and a diagnosis, never a score: the label box chose each crop. `python phase12_handed.py <checkpoint> [tile]`
"""
import json
import sys

import torch

from innerzoom import GRID
from phase11_train import OUT, ready
from phase8_base import BASE, OUT as OLD, subset
from phase9_train import small
from PIL import Image


@torch.no_grad()
def main(init,tile="closer",every=5):
    rows = subset(json.loads((BASE/"manifest.json").read_bytes()),every)
    holo = [json.loads(l) for l in (OLD/f"diag-oracle-{tile}-every{every}.jsonl").read_text().splitlines()]
    if [r["id"] for r in rows]!=[r["id"] for r in holo]:
        raise ValueError("Unpaired crops")
    p,out,(h,w) = ready(init),[],GRID
    p.new.eval()
    last = None
    for r,was in zip(rows,holo):
        if r["image"]!=last:
            with Image.open(BASE/"images"/r["image"]) as im:
                image = im.convert("RGB")
            p.glance(image)
            last = r["image"]
        views = [0,*p.zoom([tuple(was["rect"])])]
        logits,offset,_ = p.logits(r["label"],views)
        prob = logits[:,1].softmax(-1)
        c = int(prob.mean(0).argmax())
        d = (prob[:,c,None]*offset[:,1,c]).sum(0)/prob[:,c].sum().clamp_min(1e-8)
        x,y = p.to_screen(views[1],((c%w+float(d[0]))/w,(c//w+float(d[1]))/h))
        b = r["box"]
        out.append(dict(id=r["id"],label=r["label"],kind=r["ui_type"],xy=[x,y],
                        hit=bool(b[0]<=x<=b[2] and b[1]<=y<=b[3]),holo=bool(was["hit"])))
        p.forget()
    for kind in ("icon","text"):
        some = [r for r in out if r["kind"]==kind]
        print("HANDED",tile,kind,"of",len(some),"nyx",sum(r["hit"] for r in some),"holo",sum(r["holo"] for r in some),
              "both",sum(r["hit"] and r["holo"] for r in some),"only holo",sum(r["holo"] and not r["hit"] for r in some),
              "only nyx",sum(r["hit"] and not r["holo"] for r in some),flush=True)
    (OUT/f"handed-{tile}.json").write_text(json.dumps(out))


if __name__=="__main__":
    main(*sys.argv[1:])
