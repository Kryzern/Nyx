"""Use only the locked Phase 7 policy inside the isolated Windows checks."""
import argparse
from functools import partial

import torch

from phase5_apps import run
from phase7 import Report
from phase7_policy import infer, load
from phase7_recovery import recover


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recheck-blender",action="store_true")
    recheck = parser.parse_args().recheck_blender
    torch.set_num_threads(3)
    report = Report()
    if not report.state.get("matched") or (not recheck and "recovery-policy" in report.state["traces"]):
        raise ValueError("Expected finished evaluation and no prior recovery policy")
    try:
        _,head = load(report)
        tasks = ["blender"] if recheck else ["blender","chrome","recovery"]
        run(report,tasks,locator=partial(infer,head=head),
            phase="Phase 7",recovery=recover)
    except Exception as exc:
        report.update(status="failed",error=str(exc)[:240])
        raise
