"""Matched, single-screenshot speed experiments; never quantize saved weights."""
import argparse
import json
import math
import statistics
import time

from PIL import Image
import torch

from adaptive import measured
from innerzoom import DETAIL, Report, engine, inside, locate, predict
from phase4b_eval import targets
from region_data import ROOT, digest
from region_train import read_group
from zoom_prefix import PrefixPointer
from zoom_runtime import FixedPointer, configure


def summary(times):
    return dict(n=len(times),median_ms=statistics.median(times),
                p95_ms=sorted(times)[math.ceil(.95*len(times))-1])


def bench(call,rows,reference):
    times,points = [],[]
    for i,(im,r) in enumerate(rows):
        def run():
            return call(im.resize(DETAIL,Image.Resampling.LANCZOS),r["label"])
        p,ms = measured(run)
        if i>=3:
            times.append(ms)
            points.append(p)
    stats = summary(times)
    if reference:
        stats["same_cell"] = sum(all(int(a*d)==int(b*d) for a,b,d in zip(p,q,(42,24)))
                                 for p,q in zip(points,reference,strict=True))
        stats["max_xy_error"] = max(abs(a-b) for p,q in zip(points,reference,strict=True)
                                    for a,b in zip(p[:2],q[:2]))
    stats.update(hits=sum(inside(p,r["box"]) for p,(_,r) in zip(points,rows[3:],strict=True)))
    return stats,points


def publish(report,name,stats):
    report.state.setdefault("speed",{})[name] = stats
    report.update(phase="Profiling: "+name)
    print(name,stats,flush=True)


def prefix_profile(report,net,rows,view,ref):
    runtime = PrefixPointer(net,view,rows[0][1]["label"])
    cold,_ = bench(runtime.propose,rows,ref)
    publish(report,"prefix_cold",cold)
    # Mismatched labels stress stale state; measure parity, not task accuracy here.
    tests = []
    for i in range(8):
        im,r = rows[i+3]
        image = im.resize(DETAIL,Image.Resampling.LANCZOS)
        labels = [rows[j][1]["label"] for j in (i+3,i+4,i+5,i+6,i+3)]
        first = runtime.propose(image,labels[0])
        for label in labels[1:]:
            point,ms = measured(lambda:runtime.propose(image,label))
            reference = predict(net,[image],[label])[0][0]
            tests.append(dict(ms=ms,xy=point,ref=reference))
        if first!=point:
            raise ValueError("Query state leaked across suffixes")
    if runtime.hits<32:
        raise ValueError("Cache miss on static view")
    stats = summary([t["ms"] for t in tests])
    stats.update(same_cell=sum(all(int(a*d)==int(b*d) for a,b,d in zip(t["xy"],t["ref"],(42,24)))
                               for t in tests),
                 max_xy_error=max(abs(a-b) for t in tests for a,b in zip(t["xy"][:2],t["ref"][:2])),
                 sha256=report.save("prefix",tests))
    publish(report,"prefix_warm",stats)
    # A separate timing-only sample with real, distinct targets from each shared screen.
    # These are training examples, never an accuracy benchmark.
    groups = json.loads((ROOT/"train.json").read_bytes())["groups"][:11]
    tests = []
    for group in groups:
        image,labels,_ = read_group(group)
        runtime.propose(image,labels[0])
        for label in labels[1:]:
            point,ms = measured(lambda:runtime.propose(image,label))
            ref_point = predict(net,[image],[label])[0][0]
            tests.append(dict(ms=ms,xy=point,ref=ref_point))
    stats = summary([t["ms"] for t in tests])
    stats.update(same_cell=sum(all(int(a*d)==int(b*d) for a,b,d in zip(t["xy"],t["ref"],(42,24)))
                               for t in tests),
                 max_xy_error=max(abs(a-b) for t in tests for a,b in zip(t["xy"][:2],t["ref"][:2])),
                 sha256=report.save("prefix-labelled",tests))
    publish(report,"prefix_labelled_train",stats)


@torch.no_grad()
def run(report,mode):
    report.update(status="running",phase="Loading speed test: "+mode)
    net = engine()
    rows = []
    for pair in targets("test"):
        rows.append(pair)
        if len(rows)==35:
            break
    view = rows[0][0].resize(DETAIL,Image.Resampling.LANCZOS)
    if mode=="bf16":
        stats,ref = bench(lambda v,q:predict(net,[v],[q])[0][0],rows,None)
        stats["sha256"] = report.save("speed-reference",ref)
        publish(report,"eager",stats)
    else:
        raw = (report.folder/"speed-reference.json").read_bytes()
        if digest(raw)!=report.state["speed"]["eager"]["sha256"]:
            raise ValueError("Mismatched reference")
        ref = json.loads(raw)
    if mode=="prefix":
        return prefix_profile(report,net,rows,view,ref)
    configure(net,mode)
    runtime = FixedPointer(net,view,rows[0][1]["label"])
    start = time.monotonic()
    stats,points = bench(runtime.one,rows,ref)
    stats["peak_gib"] = torch.cuda.max_memory_allocated()/2**30
    stats["wall_seconds"] = time.monotonic()-start
    report.save("speed-"+mode,points)
    publish(report,mode,stats)
    if mode!="bf16":
        return
    runtime.capture()
    stats,graph = bench(runtime.one,rows,ref)
    stats["graph_same_cell"] = sum(all(int(a*d)==int(b*d) for a,b,d in zip(p,q,(42,24)))
                                   for p,q in zip(graph,points,strict=True))
    publish(report,"cuda_graph",stats)
    # Hold pixels constant but change the query on every pass. Never cache the answer.
    queries = [r["label"] for _,r in rows]
    warm,dirty = [],[]
    runtime.one(view,queries[0],True)
    for i,label in enumerate(queries[3:]):
        p,ms = measured(lambda:runtime.one(view,label,True))
        warm.append(ms)
        if i<4 and p!=runtime.one(view,label,False):
            raise ValueError("Stale exact-hit vision output")
    publish(report,"cached_view",dict(**summary(warm),hits=runtime.vision.hits))
    diff = []
    for i,label in enumerate(queries[3:]):
        changed = view.copy()
        x = 16*i
        changed.paste((255,64,96),(x,0,x+16,16))
        p,ms = measured(lambda:runtime.one(changed,label,True))
        dirty.append(ms)
        uncached = runtime.one(changed,label,False)
        diff.append(max(abs(a-b) for a,b in zip(p,uncached)))
    publish(report,"changed_patch",dict(**summary(dirty),max_error=max(diff),
            reused_patches=runtime.vision.reused_patches,total_patches=len(dirty)*4032))
    for cache in (False,True):
        times = []
        zooms = 0
        for i,(im,r) in enumerate(rows):
            calls = []
            def forward(net,vs,qs):
                slot = "crop" if calls else "global"
                calls.append(slot)
                return [[runtime.one(vs[0],qs[0],cache,slot)]]
            def probe():
                calls.clear()
                return locate(net,im,r["label"],report.state["policy"],forward)
            if cache:
                probe()
            response,ms = measured(probe)
            if i>=3:
                times.append(ms)
                zooms += response["zoomed"]
        publish(report,"graph_zoom_repeat" if cache else "graph_zoom",dict(**summary(times),zooms=zooms))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("bf16","fp8","int8","compile","prefix"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    report = Report()
    try:
        run(report,args.mode)
        report.state.get("speed_errors",{}).pop(args.mode,None)
        report.update(status="ready",phase="Profiled "+args.mode)
    except Exception as exc:
        report.state.setdefault("speed_errors",{})[args.mode] = type(exc).__name__+": "+str(exc)[:300]
        report.update(status="failed",phase="Profile failed: "+args.mode)
        raise
