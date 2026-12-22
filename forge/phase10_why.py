"""Why did a phase 10 run lose? Swap its trained parts one at a time, and test it on unseen screens of its own sources."""
import json
from pathlib import Path
import random
import sys

import torch

from eye_pointer import EyePointer
from innerzoom import engine
from phase10_data import NAMES, ROOT, held, visits
from phase10_train import OUT, RESULTS, load
from phase8_train import held_rows
from phase9_train import score, small, spoken
from region_data import atomic
from share_pointer import trim


def unseen(seed=23,screens=12,labels=3):
    """Screens of each new source that the run did not train on, icon-shaped targets first."""
    used = {g["image"] for g in visits(seed,500)}
    out = {}
    for name in ("molmo","atlas","desk","mac"):
        rng = random.Random(seed+9)
        rows = [g for g in json.loads((ROOT/(name+".json")).read_bytes())["groups"] if g["image"] not in used]
        some = []
        for g in rng.sample(rows,screens*(3 if name=="desk" else 1)):
            t = sorted(rng.sample(g["targets"],len(g["targets"])),key=lambda t:not small(g["size"],t[1]))[:labels]
            some.append(dict(g,targets=[[spoken(a,b,rng) if name in NAMES else a,b] for a,b in t]))
        out[name] = some
    return out


if __name__=="__main__":
    name = sys.argv[1]
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.88)
    old,new = RESULTS/"nyx_phase9"/"click1"/"best.pt",OUT/name/"last.pt"
    p = EyePointer(trim(engine()))
    blank = {k:v.clone() for k,v in p.eyes.state_dict().items()}
    trained = torch.load(new,map_location="cuda",weights_only=True)["eyes"]
    fresh,(requests,icons),report = unseen(),held(),{}
    def run(tag,heads,eyes,sets):
        load(p,heads)
        p.eyes.load_state_dict(eyes)
        for kind,groups in sets.items():
            r,trace = score(p,held_rows(groups))
            report[f"{tag} {kind}"] = dict(r,trace=[t["hit"] for t in trace])
            print("WHY",tag,"|",kind,f'{r["hits"]}/{r["n"]}',"icons",r["icons"],"covered",r["covered"],"picked",r["picked"],flush=True)
        atomic(OUT/name/"why.json",report)
    both = dict(requests=requests,hand_icons=icons)
    run("new heads, old eyes",new,blank,both)
    run("old heads, new eyes",old,trained,both)
    run("old model",old,blank,fresh)
    run("new model",new,trained,fresh)
