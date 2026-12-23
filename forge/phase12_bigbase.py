"""Score a checkpoint on the big practice check only. `python phase12_bigbase.py <checkpoint> [close-ups ...]`"""
import json
import sys

from phase11_data import checks
from phase11_train import OUT, ready
from phase8_train import held_rows
from phase9_train import score

if __name__=="__main__":
    p,rows = ready(sys.argv[1]),held_rows(checks()["big"])
    for k in map(int,sys.argv[2:] or [3]):
        report,trace = score(p,rows,k=k)
        print("BIGBASE",k,{n:report[n] for n in ("n","hits","rate","first","covered","picked","icons","look_ms","click_ms")},flush=True)
        (OUT/f"bigbase-{k}.json").write_text(json.dumps(trace))
