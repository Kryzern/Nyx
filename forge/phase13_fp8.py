"""The 784 practice clicks with the language layers in FP8, click by click, to compare with BF16.

  python forge/phase13_fp8.py all|mlp|bf16
"""
import json
from pathlib import Path
import sys

import torch

from fast_fp8 import pick, swap
from phase11_train import checks, held_rows, ready, score

OUT = Path(__file__).resolve().parent.parent/"results"/"nyx_phase13"


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.86)
    which = sys.argv[1]
    p,out = ready("D:/nyx_data/phase12/keep/own3-219.pt"),{}
    p.new.eval()
    if which!="bf16":
        for _,_,m in pick(p.net,which):
            swap(m)
        torch.cuda.empty_cache()
    print("LOADED",which,f"{torch.cuda.memory_allocated()/2**30:.1f} GB",flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    for k,g in checks().items():
        report,rows = score(p,held_rows(g))
        out[k] = dict(report=report,trace=rows)
        print("CHECK",which,k,report,flush=True)
        (OUT/f"clicks-{which}.json").write_text(json.dumps(out,default=str))
