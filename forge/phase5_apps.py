"""Isolated Windows outcomes for the merged Phase 4B model with native zoom."""
import argparse
import json
import time

from playwright.sync_api import sync_playwright
import torch

import multizoom
import phase6
from adaptive import measured
from app_checks import youtube
from blender_check import run as blender
from guarded_check import check
from innerzoom import Report, WEIGHTS, engine, inside, locate
from region_data import atomic


class Pointer:
    def __init__(self,net,rule,locator=locate):
        self.net = net
        self.rule = rule
        self.locator = locator
        self.trace = []

    def propose(self,image,label,*,fast=True):
        if not fast or not label.strip() or "<|" in label or len(label)>256:
            raise ValueError("Expected trained pointer and plain target")
        proposal,ms = measured(lambda:self.locator(self.net,image,label,self.rule))
        xy = proposal["xy"]
        pixel = [int(v*n) for v,n in zip(xy,image.size)] if inside(xy,(0,0,1,1)) else None
        result = dict(**proposal,pixel=pixel,label=label,ms=ms,size=list(image.size))
        self.trace.append(result)
        return result


def chrome(pointer,browser,folder):
    page = browser.new_page(viewport=dict(width=1920,height=1080),offline=True)
    cases = {}
    for case in ("static","moved","blocked","removed","missing","ambiguous"):
        results = [check(page,pointer,i,case,True) for i in range(9)]
        atomic(folder/(case+".json"),results)
        cases[case] = dict(n=len(results),passed=sum(r["passed"] for r in results),
                           wrong_clicks=sum(r["wrong_click"] for r in results))
        print(case,cases[case],flush=True)
        if cases[case]["wrong_clicks"]:
            break
    ok = len(cases)==6 and all(r["passed"]==r["n"] for r in cases.values())
    return dict(status="passed" if ok else "failed",cases=cases)


def run(report,tasks,locator=locate,phase="Phase 5",recovery=None):
    report.update(status="running",phase="Loading merged pointer for Windows checks")
    net = engine()
    for task in tasks:
        report.update(phase="Checking "+task)
        folder = report.folder/(task+"-"+str(time.time_ns()))
        folder.mkdir()
        pointer = Pointer(net,report.state["policy"],locator)
        try:
            if task=="blender":
                outcome = blender(folder,pointer=pointer)
                outcome["selected"] = (folder/"selected.json").exists()
            else:
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(channel="chrome",headless=True,args=["--mute-audio"])
                    try:
                        if task=="chrome":
                            outcome = chrome(pointer,browser,folder)
                        elif task=="recovery" and recovery is not None:
                            outcome = recovery(pointer,browser,report)
                        elif task=="youtube":
                            outcome = youtube(None,browser,folder,pointer=pointer)
                        else:
                            raise ValueError("Unknown application check")
                    finally:
                        browser.close()
        except Exception as exc:
            outcome = dict(status="error",error=type(exc).__name__+": "+str(exc)[:300])
        result = dict(**outcome,folder=folder.name,weights=WEIGHTS,policy=pointer.rule,
                      proposals=len(pointer.trace),zooms=sum(p["zoomed"] for p in pointer.trace))
        atomic(folder/"proposals.json",pointer.trace)
        atomic(folder/"result.json",result)
        report.state.setdefault("attempts",[]).append(dict(task=task,**result))
        report.state.setdefault("apps",{})[task] = result
        report.update()
        print(task,json.dumps(result,ensure_ascii=True),flush=True)
    report.update(status="complete",phase=phase+" evaluation finished",end=time.time(),
                  evaluated=None,eval_total=None)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks",nargs="+",choices=("youtube","blender","chrome"))
    parser.add_argument("--phase6",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    report = phase6.Report() if args.phase6 else Report()
    try:
        if args.phase6:
            phase6.locked(report)
            if not set(phase6.COUNTS)<=report.state["results"].keys():
                raise ValueError("Run the held-out comparisons first")
            run(report,args.tasks,locator=multizoom.locate,phase="Phase 6")
        else:
            run(report,args.tasks)
    except Exception as exc:
        report.update(status="failed",error=str(exc)[:240])
        raise
