"""Mix a trained second look with the one it started from. No training: weights move part of the way back.

`python phase11_blend.py <run> <file.pt> <late share> <eye share>` writes results/nyx_phase11/<run>/blend-<late>-<eye>.pt
"""
import sys

import torch

from phase10_train import RESULTS


def blend(old,new,late,eye):
    """old: the phase 9 checkpoint. new: a phase 11 one. The close-up branches are zero in the old pointer."""
    out = dict(new)
    mix = lambda a,b:{k:a[k]+(b[k]-a[k])*late if b[k].is_floating_point() else b[k] for k in b}
    out["late"] = {k:mix(old["new" if k=="new" else k],new["late"][k]) for k in ("new","probes","spatial")}
    # Each branch is a product b @ a, so shrinking b alone scales it exactly.
    out["eyes"] = {k:v*eye if k.endswith(".b") else v for k,v in new["eyes"].items()}
    return out


if __name__=="__main__":
    run,file,late,eye = sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4])
    folder = RESULTS/"nyx_phase11"/run
    old = torch.load(RESULTS/"nyx_phase9"/"click1"/"best.pt",map_location="cpu",weights_only=True)
    new = torch.load(folder/file,map_location="cpu",weights_only=True)
    path = folder/f"blend-{sys.argv[3]}-{sys.argv[4]}.pt"
    torch.save(blend(old,new,late,eye),path)
    print("BLEND",path)
