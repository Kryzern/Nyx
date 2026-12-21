"""Recalculate locked results and time matched policies. No refitting or control actions."""
from collections import Counter
import json
import math
import statistics
import time

from PIL import Image
import torch

from adaptive import measured
from innerzoom import DETAIL, engine, inside, locate as phase5, predict
from multizoom import locate as phase6, proposal, views
from phase4b_eval import targets
from phase6 import COUNTS, PARENT, Report, locked, score


def detail_only(net,image,label):
    view = image.resize(DETAIL,Image.Resampling.LANCZOS)
    peaks = predict(net,[view],[label],32)[0]
    detail = dict(views(image.size,peaks)).get("detail")
    if not detail:
        return dict(xy=peaks[0][:2])
    crop = image.crop(detail).resize(DETAIL,Image.Resampling.LANCZOS)
    out = proposal("detail",detail,image.size,predict(net,[crop],[label],32)[0])
    return out if inside(out["xy"],(0,0,1,1)) else dict(xy=peaks[0][:2])


def verify(report):
    policy = locked(report)
    analysis = {}
    for key in report.state["traces"]:
        report.read(key)
    for split,n in COUNTS.items():
        rows = report.read(split)
        result,choices = score(rows,policy,split)
        if n!=len(rows) or json.loads(json.dumps(result))!=report.state["results"][split]:
            raise ValueError("Score mismatch: "+split)
        if split!="dev" and report.read("choices-"+split)!=choices:
            raise ValueError("Trace mismatch: "+split)
        counts = Counter()
        for r,c in zip(rows,choices,strict=True):
            base = r["points"][0]
            detail = next((p for p in r["points"] if p["kind"]=="detail"),base)
            hit = inside(detail["xy"],r["box"])
            counts["detail_hits"] += hit
            counts["global_hits"] += inside(base["xy"],r["box"])
            counts["wins_over_detail"] += c["hit"] and not hit
            counts["losses_to_detail"] += hit and not c["hit"]
        analysis[split] = dict(counts)
    report.update(ablations=analysis,verified_ts=time.time())
    print("Verified",analysis,flush=True)


def profile(report):
    net = engine()
    policy = locked(report)
    old = json.loads((PARENT/"status.json").read_bytes())["policy"]
    variants = dict(phase5=lambda im,q:phase5(net,im,q,old),
                    detail=lambda im,q:detail_only(net,im,q),
                    phase6=lambda im,q:phase6(net,im,q,policy))
    samples = {name:[] for name in variants}
    for i,(im,r) in enumerate(targets("test")):
        if i==35:
            break
        order = list(variants)
        order = order[i%3:]+order[:i%3]
        for name in order:
            output,ms = measured(lambda:variants[name](im,r["label"]))
            if i>=3:
                samples[name].append(dict(ms=ms,xy=output["xy"],hit=inside(output["xy"],r["box"])))
        report.update(evaluated=i+1,eval_total=35)
    summary = {}
    for name,records in samples.items():
        times = sorted(t["ms"] for t in records)
        summary[name] = dict(n=len(times),median_ms=statistics.median(times),
                             p95_ms=times[math.ceil(.95*len(times))-1],mean_ms=statistics.mean(times))
    report.save("matched-latency",samples)
    report.update(matched=summary)
    print("Matched timing",summary,flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    report = Report()
    try:
        report.update(status="running",phase="Verifying and timing matched policies")
        verify(report)
        profile(report)
        report.update(status="ready",phase="Matched timing complete")
    except Exception as exc:
        report.update(status="failed",error=str(exc)[:240])
        raise
