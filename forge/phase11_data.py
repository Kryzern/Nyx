"""Requests on professional software, from the last five files of Click-100k, and the phase 11 practice mix.

These are tutorial-video frames of 65 programs that its authors filtered. Their source paths name only the program,
so `phase9_click.py` skipped them. No licence is stated. Six whole programs never train and serve as a check.

`python phase11_data.py stage` reads NYX_DATA/click100k/more; `python phase11_data.py check N` prints a mix.
"""
from collections import Counter, defaultdict
import io
import json
import random
import sys

from PIL import Image
import pyarrow.parquet as pq

from phase10_data import DATA, ROOT, held, icon_screens, keep
from phase9_click import RIDDLE, request, split
from phase9_train import small


SHARES = dict(apps=.30,gta=.30,click=.30,molmo=.10)
UNSEEN = ("Altium_Designer","Adobe_Lightroom","Fusion_360","Cubase","IBM_SPSS","GIMP")


def app(path):
    return path.replace("\\","/").split("/")[-2]


def stage():
    screens = defaultdict(dict)
    for shard in sorted((DATA/"click100k"/"more").glob("*.parquet")):
        f = pq.ParquetFile(shard)
        names = f.read(columns=["image_path"]).column(0).to_pylist()
        take = [i for i,n in enumerate(names) if "gta-images" not in n]
        cols = ["images","image_path","easyr1_prompt","bbox","image_width","image_height"]
        for r in f.read(columns=cols).take(take).to_pylist():
            (l,t,x,y),w,h = r["bbox"],r["image_width"],r["image_height"]
            s = screens[r["image_path"]]
            s["raw"] = r["images"][0]["bytes"]
            s.setdefault("targets",[]).append([request(r["easyr1_prompt"]),[l/w,t/h,x/w,y/h]])
    # One file of screens per split, so an unseen program can never slip into training.
    for name,want in (("apps",False),("apps_held",True)):
        keep(name,[lambda s=s:(Image.open(io.BytesIO(s["raw"])),s["targets"])
                   for path,s in screens.items() if (app(path) in UNSEEN)==want])


def unseen(seed=23,count=200,per=4):
    """The check on programs that never train, icon-shaped targets first."""
    rng = random.Random(seed)
    rows = json.loads((ROOT/"apps_held.json").read_bytes())["groups"]
    out,n = [],0
    for g in rng.sample(rows,len(rows)):
        targets = sorted(rng.sample(g["targets"],len(g["targets"])),key=lambda t:not small(g["size"],t[1]))[:per]
        out.append(dict(g,targets=targets))
        n += len(targets)
        if n>=count:
            break
    return out


def small_checks(seed=23):
    return dict(zip(("requests","hand_icons"),held(seed)),unseen_apps=unseen(seed))


def checks(seed=23):
    """The 447 clicks of phase 11, and `big`: the same clicks on crowded large desktops (`phase12_large.py`)."""
    path = ROOT/"big_held.json"
    return dict(small_checks(seed),**(dict(big=json.loads(path.read_bytes())["groups"]) if path.exists() else {}))


def mix(seed,count,labels=3,share=.6,shares=SHARES):
    """Screens with a few targets each, icon-shaped first. No target repeats until its source runs out."""
    rng = random.Random(seed+177)
    clean,out = {g["image"] for g in icon_screens()},[]
    for name,part in shares.items():
        rows = split(23)["train"] if name=="click" else json.loads((ROOT/(name+".json")).read_bytes())["groups"]
        pool = []
        for g in rows:
            if g["image"] in clean or g["size"][0]*g["size"][1]>15e6:     # Nothing past a 5K monitor
                continue
            targets = [t for t in rng.sample(g["targets"],len(g["targets"])) if not RIDDLE.search(t[0])]
            icons = [t for t in targets if small(g["size"],t[1])]
            rest = [t for t in targets if not small(g["size"],t[1])]
            turn = 0
            while icons or rest:
                n = round(labels*share)
                take,icons = icons[:n],icons[n:]
                more,rest = rest[:labels-len(take)],rest[labels-len(take):]
                pool.append((turn+rng.random(),dict(g,targets=take+more)))
                turn += 1
                if name=="molmo" and turn==3:
                    break
        pool.sort(key=lambda p:p[0])
        want = round(count*part)
        if len(pool)<want:
            print("MIX",name,"has only",len(pool),"of",want,"visits",flush=True)
        out += [g for _,g in pool[:want]]
    rng.shuffle(out)
    return out


if __name__=="__main__":
    if sys.argv[1]=="stage":
        stage()
    v = mix(23,int(sys.argv[2]) if len(sys.argv)>2 else 10000)
    t = [(g["source"],small(g["size"],b)) for g in v for _,b in g["targets"]]
    print("MIX",len(v),Counter(g["source"] for g in v),"targets",len(t),"icon-shaped",sum(i for _,i in t),
          "checks",{k:(sum(len(g["targets"]) for g in c),sum(small(g["size"],b) for g in c for _,b in g["targets"])) for k,c in checks().items()})
