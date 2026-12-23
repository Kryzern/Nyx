"""The same practice clicks on small and on 4K screens. ScreenSpot-Pro is mostly large; training and practice were not.

`python phase12_big.py <checkpoint> [every]`: plain, doubled (like a Retina or 200% screen), and pasted as one window
of a 3840x2160 desktop beside two or three other programs. A side window may hold a control with the same name, so
`desk` can only be compared with itself.
"""
import json
import random
import sys

import torch
from PIL import Image

from phase11_data import small_checks as checks
from phase11_train import OUT, ready
from phase9_train import read, score


def doubled(im,k=2):
    return im.resize((round(im.width*k),round(im.height*k)),Image.Resampling.LANCZOS)


def desk(im,others,rng,size=(3840,2160)):
    """Put `im` in one corner region at its own size and other screens in the rest. Returns the canvas and the window."""
    W,H = size
    k = min(1,W*.62/im.width,H*.62/im.height)
    if k<1:
        im = im.resize((round(im.width*k),round(im.height*k)),Image.Resampling.LANCZOS)
    canvas = Image.new("RGB",size,rng.choice(["#1f2a38","#20303a","#5b6f86","#8aa0b5","#30343b"]))
    right,low = rng.random()<.5,rng.random()<.5
    x,y = (W-im.width if right else 0),(H-im.height if low else 0)
    for i,(cx,cy) in enumerate([(not right,low),(right,not low),(not right,not low)]):
        o = others[i%len(others)]
        canvas.paste(o,(W-o.width if cx else 0,H-o.height if cy else 0))
    canvas.paste(im,(x,y))
    return canvas,(x,y,im.width,im.height)


def rows(kind,every=3):
    groups = [g for some in checks().values() for g in some]
    out = []
    for i,g in enumerate(groups[::every]):
        rng = random.Random(i)
        others = [q for q in groups if q["image"]!=g["image"]]
        im = read(g)
        if kind=="doubled":
            im,window = doubled(im),None
        elif kind=="desk":
            im,window = desk(im,[read(q) for q in rng.sample(others,3)],rng)
        else:
            window = None
        for t,b in g["targets"]:
            if window:
                x,y,w,h = window
                b = [(x+b[0]*w)/im.width,(y+b[1]*h)/im.height,(x+b[2]*w)/im.width,(y+b[3]*h)/im.height]
            out.append((kind+g["image"],lambda im=im:im,t,b))
    return out


if __name__=="__main__":
    torch.set_num_threads(3)
    init,every = sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 3
    p,log = ready(init),{}
    for kind in ("plain","doubled","desk"):
        report,trace = score(p,rows(kind,every))
        log[kind] = dict(report=report,trace=trace)
        print("BIG",kind,{k:report[k] for k in ("n","hits","rate","first","covered","picked","icons","look_ms","click_ms")},flush=True)
    (OUT/"big.json").write_text(json.dumps(log))
