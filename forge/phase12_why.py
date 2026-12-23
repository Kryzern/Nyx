"""Which half of a phase 12 run helped? Swap its first look or its close-ups back, or go halfway, and re-score.

`python phase12_why.py RUN.pt START.pt NAME part [part ...]` with parts first (keep only the new first look),
close (keep only the new close-ups) and half. Answers go to results/nyx_phase12/NAME/<part>.json.
"""
import sys

import torch

from phase11_data import checks
from phase12_train import OUT, ready
from phase8_train import held_rows
from phase9_train import score
from region_data import atomic


def between(old,new,share):
    return {k:old[k]+(v-old[k])*share if v.is_floating_point() else v for k,v in new.items()}


def fade(branches,share):
    """A branch is b @ a, and starts as zero, so scaling b alone scales it exactly."""
    return {k:v*share if k.endswith(".b") else v for k,v in branches.items()}


def blend(old,new,first,close):
    out = dict(new)
    for k in ("new","probes","spatial"):
        out[k] = between(old[k],new[k],first)
    out["wide"] = fade(new["wide"],first)
    out["late"] = {k:between(old["late"][k],v,close) for k,v in new["late"].items()}
    # The old eyes are not zero and share no basis guarantee, but the new ones moved little: a straight mix is close.
    out["eyes"] = between(old["eyes"],new["eyes"],close)
    out["deep"] = fade(new["deep"],close)
    return out


PARTS = dict(first=(1.,0.),close=(0.,1.),half=(.5,.5),half_close=(0.,.5))


if __name__=="__main__":
    run,start,name = sys.argv[1:4]
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.88)
    old,new = (torch.load(f,map_location="cuda",weights_only=True) for f in (start,run))
    p = ready(run)
    (OUT/name).mkdir(parents=True,exist_ok=True)
    for part in sys.argv[4:]:
        ck = blend(old,new,*PARTS[part])
        for k,m in (("new",p.new),("probes",p.net.probes),("spatial",p.net.spatial),("eyes",p.eyes),
                    ("deep",p.deep),("wide",p.wide),*p.late.items()):
            m.load_state_dict(ck["late"][k] if m is p.late.get(k) else ck[k])
        p.state = p.screen = p.saved = None
        out = {}
        for k,g in checks().items():
            report,rows = score(p,held_rows(g))
            out[k] = dict(report=report,trace=rows)
        atomic(OUT/name/(part+".json"),out)
        print("WHY",part,"all",sum(v["report"]["hits"] for v in out.values()),
              {k:(v["report"]["hits"],v["report"]["icons"],"first",v["report"]["first"],"covered",v["report"]["covered"])
               for k,v in out.items()},flush=True)
