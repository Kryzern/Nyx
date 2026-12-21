"""Lock the zoom policy on OS-Atlas dev before scoring held-out crops."""
import json
import statistics

import torch

from adaptive import measured
from innerzoom import Report, choose, crop_point, engine, gate, inside, locate, predict, window
from phase4b_eval import targets
from phase5_recall import coarse
from region_data import digest


def scores(records,policy):
    wins = losses = zooms = accepted = base = hits = 0
    for r in records:
        point,used = choose(r["coarse"],r["fine"],r["size"],policy)
        hit = inside(point,r["box"])
        base += r["hit"]
        hits += hit
        wins += hit and not r["hit"]
        losses += r["hit"] and not hit
        accepted += used
        zooms += gate(r["size"],r["coarse"][2],policy)
    return dict(n=len(records),hits=hits,baseline=base,wins=wins,losses=losses,
                zooms=zooms,accepted=accepted)


def calibrate(records):
    choices = []
    for threshold in (.05,.10,.15,.25,.40,.60):
        for ratio in (0.,.5,.75,1.,1.25,1.5,2.,3.):
            rule = dict(threshold=threshold,ratio=ratio)
            stats = scores(records,rule)
            choices.append((stats["hits"],-stats["losses"],-stats["zooms"],-threshold,ratio))
    _,_,_,negative,ratio = max(choices)
    return dict(threshold=-negative,ratio=ratio)


def zoom(net,report,part,rows,policy):
    report.update(phase="Native crops: "+part,evaluated=0,eval_total=len(rows))
    chunk = []
    for i,(im,item) in enumerate(targets(part)):
        r = rows[i]
        if (r["image"],r["label"],list(r["box"]),tuple(r["size"]))!=(
                item["image"],item["label"],list(item["box"]),im.size):
            raise ValueError("Mismatched crop source")
        r["fine"] = None
        if policy is None or gate(im.size,r["coarse"][2],policy):
            rect = window(im.size,r["coarse"])
            chunk.append((im.crop(rect),rect,r))
        if chunk and (len(chunk)==4 or i+1==len(rows)):
            proposals = predict(net,[x for x,_,_ in chunk],[a["label"] for _,_,a in chunk])
            for (_,rect,a),batch in zip(chunk,proposals,strict=True):
                x,y,c = batch[0]
                a["fine"] = crop_point((x,y),rect,a["size"])+[c]
            chunk.clear()
        if i%32==0:
            report.update(evaluated=i+1)
    if policy is None:
        if part!="dev":
            raise ValueError("Dev only")
        policy = calibrate(rows)
        report.state["policy"] = policy
    summary = scores(rows,policy)
    summary["always_accept_hits"] = scores(rows,dict(policy,ratio=0.))["hits"]
    for r in rows:
        p,used = choose(r["coarse"],r["fine"],r["size"],policy)
        r.update(xy=p[:2],accepted=used,zoom_hit=inside(p,r["box"]))
    summary["sha256"] = report.save("zoom-"+part,rows)
    report.state["results"][part] = summary
    report.update(evaluated=len(rows))
    print(part,policy,summary,flush=True)
    return policy


def latency(net,policy):
    samples = []
    for i,(im,row) in enumerate(targets("test")):
        if i>=35:
            break
        output,ms = measured(lambda:locate(net,im,row["label"],policy))
        if i>=3:
            samples.append((ms,output["zoomed"]))
    times = [ms for ms,_ in samples]
    return dict(n=len(times),median_ms=statistics.median(times),p95_ms=sorted(times)[30],
                zooms=sum(z for _,z in samples),samples=samples)


def run(report):
    report.update(status="running",phase="Loading zoom model")
    net = engine()
    policy = report.state.get("policy")
    for part in ("dev","test","screenspot","pro"):
        if part in report.state["results"]:
            continue
        if part in report.state["coarse"]:
            raw = (report.folder/f"coarse-{part}.json").read_bytes()
            if digest(raw)!=report.state["coarse"][part]["sha256"]:
                raise ValueError("Coarse cache mismatch")
            rows = json.loads(raw)
        else:
            rows = coarse(net,report,part)
        policy = zoom(net,report,part,rows,policy)
    report.update(phase="Profiling zoom",evaluated=None,eval_total=None)
    timing = latency(net,policy)
    report.update(phase="Native zoom measured",status="ready",zoom_latency=timing)
    print("zoom median, p95",timing["median_ms"],timing["p95_ms"])


if __name__=="__main__":
    torch.set_num_threads(3)
    report = Report()
    if "pro" not in report.state.get("coarse",{}):
        raise ValueError("Run coarse recall first")
    try:
        run(report)
    except Exception as exc:
        report.update(status="failed",error=str(exc)[:240])
        raise
