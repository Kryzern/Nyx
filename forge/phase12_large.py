"""Large, crowded screens. ScreenSpot-Pro is 60% over 4 megapixels; earlier training was 2% and practice 0%.

`glyphs 700`: icon toolbars from phase12_icons.py drawn on 4K, Retina and ultrawide windows.
`molmo 900`: MolmoPoint pages drawn again from their own HTML at twice the sharpness.
`desks 1100`: real training screens as one window of a 4K desktop among other programs.
`held`: the 447 practice clicks on such desktops, `big` in `checks`. Never trained on.
A desktop only keeps a request if no other window's known labels share an important word with it.
"""
import io
import json
from pathlib import Path
import random
import re
import subprocess
import sys

from PIL import Image

from phase10_data import ROOT, keep
from phase9_train import read

DATA = Path("D:/nyx_data")
BASE = DATA/"icons"
LARGE = DATA/"large"
SHELL = next(Path.home().glob("AppData/Local/ms-playwright/chromium_headless_shell-1255/*/chrome-headless-shell.exe"))
COMMON = set("open click select the button menu icon this that with from into page view show file edit tab new add set use for and".split())
words = lambda t:{w for w in re.findall(r"[a-z]{3,}",t.lower()) if w not in COMMON}


def draw(name):
    (LARGE/name).mkdir(parents=True,exist_ok=True)
    subprocess.run(["node",str(Path(__file__).with_name("phase12_icons.mjs")),str(SHELL),
                    str(LARGE/f"{name}.jsonl"),str(LARGE/name),str(LARGE/f"{name}-boxes.jsonl")],check=True)


def glyphs(count):
    import phase12_icons as icons
    rows,rng = json.loads((BASE/"commands.json").read_text(encoding="utf8")),random.Random(8)
    sizes = [((3840,2160),1),((3840,2160),1.25),((3840,2160),1.5),((2880,1800),2),((5120,1440),1),((3024,1964),2),((3456,2234),2),((3440,1440),1)]
    asks = {}
    with open(LARGE/"glyphs.jsonl","w",encoding="utf8") as f:
        for i in range(count):
            r = dict(key=i,**icons.page(rng,rows,sizes))
            asks[i] = r["ask"],r["size"]
            f.write(json.dumps(r)+"\n")
    draw("glyphs")
    def job(r):
        ask,(w,h) = asks[r["key"]]
        out = [[ask[n].rstrip(". "),[b[0]/w,b[1]/h,b[2]/w,b[3]/h]] for n,b in r["boxes"] if n>=0 and ask[n] and b[3]<h and b[2]<=w]
        return Image.open(LARGE/"glyphs"/f"{r['key']}.png"),out
    keep("glyphs4k",[lambda r=json.loads(l):job(r) for l in open(LARGE/"glyphs-boxes.jsonl",encoding="utf8")])


def molmo(count):
    import itertools
    import pyarrow.parquet as pq
    from phase10_data import LOOK
    base,rng = DATA/"molmogui",random.Random(9)
    whole = {r["key"]:r["boxes"] for r in map(json.loads,(base/"boxes.jsonl").read_text().splitlines())}
    keys = set(rng.sample(sorted(whole),count))
    with open(LARGE/"molmo.jsonl","w",encoding="utf8") as f:
        for line in open(base/"rows.jsonl",encoding="utf8"):
            r = json.loads(line)
            if r["key"] in keys:
                f.write(json.dumps(dict(key=r["key"],size=r["size"],scale=2,html=r["html"]))+"\n")
    draw("molmo")
    jobs = []
    for i in range(3):
        n = itertools.count()
        for batch in pq.ParquetFile(base/f"d{i}.parquet").iter_batches(32,columns=["annotation"]):
            for r in batch.to_pylist():
                key = f"{i}-{next(n)}"
                path = LARGE/"molmo"/f"{key}.png"
                if key in keys and path.exists():
                    jobs.append((path,r["annotation"],whole[key]))
    def job(path,notes,boxes):
        im,out = Image.open(path),[]
        w,h = im.width/2,im.height/2
        for a,box in zip(notes,boxes,strict=True):
            ask = [t for t in a["intent"] or [] if not LOOK.search(t)]
            if ask and box:
                l,t,r,b = (min(max(v,0),n) for v,n in zip(box,(w,h,w,h)))
                out.append([ask[len(a["name"])%len(ask)],[l/w,t/h,r/w,b/h]])
        return im,out
    keep("molmo4k",[lambda j=j:job(*j) for j in jobs])


def desk(g,others,rng):
    """The canvas and the requests that stay clear on it."""
    from phase12_big import desk as paste
    im,window = paste(read(g),[read(q) for q in others],rng,rng.choice([(3840,2160),(3840,2160),(3840,1600),(3456,2234),(5120,2160)]))
    taken = set().union(*(words(t) for q in others for t,_ in q["targets"]))
    x,y,w,h = window
    return im,[[t,[(x+b[0]*w)/im.width,(y+b[1]*h)/im.height,(x+b[2]*w)/im.width,(y+b[3]*h)/im.height]]
               for t,b in g["targets"] if not words(t)&taken]


def sources():
    from phase9_click import split
    out = [g for g in split(23)["train"]]
    for k in ("apps","gta"):
        out += json.loads((ROOT/f"{k}.json").read_bytes())["groups"]
    return [g for g in out if g["size"][0]*g["size"][1]>=900000]


def desks(count):
    rows,rng = sources(),random.Random(10)
    pick = rng.sample(rows,count)
    keep("desks",[lambda g=g,s=i:(lambda r:desk(g,[q for q in r.sample(rows,4) if q["image"]!=g["image"]][:3],r))(random.Random(s)) for i,g in enumerate(pick)])


def held():
    from phase11_data import small_checks
    from region_data import atomic, digest
    rows = [g for some in small_checks().values() for g in some]
    folder,out = ROOT/"big_held",[]
    folder.mkdir(exist_ok=True)
    for i,g in enumerate(rows):
        rng = random.Random(1000+i)
        im,targets = desk(g,rng.sample([q for q in rows if q["image"]!=g["image"]],3),rng)
        if targets:
            key = digest(im.tobytes())
            im.save(folder/f"{key}.png",compress_level=1)
            out.append(dict(image=key,path=str(folder/f"{key}.png"),size=list(im.size),source="big",targets=targets))
    atomic(ROOT/"big_held.json",dict(groups=out))
    print("HELD",len(out),"screens",sum(len(g["targets"]) for g in out),"targets",flush=True)


if __name__=="__main__":
    LARGE.mkdir(exist_ok=True)
    dict(glyphs=glyphs,molmo=molmo,desks=desks,held=held)[sys.argv[1]](*map(int,sys.argv[2:]))
