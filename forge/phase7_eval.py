"""Locked Phase 7 benchmark: live inference, historical paired controls and matched timings."""
from collections import Counter
import json
import math
import statistics
import time

import torch

from adaptive import measured
from innerzoom import engine, inside, ranked_cells
from multizoom import locate as multizoom
from phase4b_eval import targets
from phase6 import COUNTS, paired
from phase7 import ROOT, Report, features
from phase7_policy import infer, load


def score(records,prior):
    comparisons = []
    student = []
    global_only = []
    for r,old in zip(records,prior,strict=True):
        if (r["image"],r["label"],list(r["box"]))!=(old["image"],old["label"],old["box"]):
            raise ValueError("Different held-out examples")
        for key in ("xy","student_xy","global_xy"):
            if not inside(r[key],(0,0,1,1)):
                raise ValueError("Invalid coordinate")
        hit = inside(r["xy"],r["box"])
        old_hit = inside(old["xy"],r["box"])
        if old_hit!=old["hit"]:
            raise ValueError("Inconsistent reference")
        comparisons.append((hit,old_hit))
        global_only.append(inside(r["global_xy"],r["box"]))
        student.append((inside(r["student_xy"],r["box"]),global_only[-1]))
    return dict(n=len(records),hits=sum(a for a,_ in comparisons),**paired(comparisons),
                student=dict(hits=sum(a for a,_ in student),**paired(student)),
                actions=dict(Counter(r["action"] for r in records)),
                views=dict(Counter(r["view"] for r in records)),crops=sum(r["crops"] for r in records))


def evaluate(report,net,policy,head,part):
    prior = report.teacher.read("choices-"+part)
    total = COUNTS[part]
    key = "choices-"+part
    if key not in report.state["traces"]:
        report.update(phase="Locked inference: "+part,evaluated=0,eval_total=total,eta_s=None)
        start = time.monotonic()
        records = []
        for i,(image,row) in enumerate(targets(part),1):
            pred = infer(net,image,row["label"],policy,head,diagnostic=True)
            records.append(dict(**row,**pred))
            if i%32==0 or i==total:
                rate = i/(time.monotonic()-start)
                report.update(evaluated=i,examples_s=rate,eta_s=(total-i)/rate,
                              peak_gib=torch.cuda.max_memory_allocated()/2**30)
            if i%320==0:
                print(part,i,flush=True)
        if len(records)!=total:
            raise ValueError("Incomplete benchmark")
        report.save(key,records)
    result = score(report.read(key),prior)
    result["baseline_crops"] = sum(r["crops"] for r in report.teacher.read(part))
    if part!="pro":
        holo = [json.loads(r) for r in (ROOT.parent/"nyx_attention"/(part+"_detail.jsonl")).read_text().splitlines()]
        result["holo"] = paired([(inside(r["xy"],r["box"]),h["hit"])
                                 for r,h in zip(report.read(key),holo,strict=True)])
    report.state["results"][part] = result
    report.update(phase="Verified "+part)
    print(part,result,flush=True)


@torch.no_grad()
def timing(report,net,policy,head):
    def student(image,label):
        logits,offset = head(*features(net,image,label))
        return dict(xy=ranked_cells(logits.softmax(-1),offset)[0,0,:2].tolist())
    methods = dict(phase6=lambda im,q:multizoom(net,im,q,report.rule),student=student,
                   phase7=lambda im,q:infer(net,im,q,policy,head))
    samples = {name:[] for name in methods}
    report.update(phase="Matched latency",eta_s=None,evaluated=0,eval_total=35)
    prior = report.read("choices-test")
    for i,(im,r) in enumerate(targets("test")):
        if i>=35:
            break
        names = list(methods)
        for name in names[i%3:]+names[:i%3]:
            result,ms = measured(lambda:methods[name](im,r["label"]))
            if name!="phase6":
                expected = prior[i]["xy" if name=="phase7" else "student_xy"]
                if max(abs(a-b) for a,b in zip(result["xy"],expected))>1e-4:
                    raise ValueError("Timing path disagrees with evaluation")
            if i>=3:
                samples[name].append(dict(ms=ms,xy=result["xy"],crops=result.get("crops",0)))
        report.update(evaluated=i+1)
    report.save("timings",samples)
    stats = {}
    for key,rows in samples.items():
        times = sorted(r["ms"] for r in rows)
        stats[key] = dict(n=len(times),median_ms=statistics.median(times),mean_ms=statistics.mean(times),
                          p95_ms=times[math.ceil(.95*len(times))-1])
    report.update(matched=stats,status="ready",phase="Held-out results verified")
    print(stats,flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    report = Report()
    try:
        policy,head = load(report)
        report.update(status="running",phase="Loading locked model")
        net = engine()
        for part in ("test","screenspot","pro"):
            evaluate(report,net,policy,head,part)
        timing(report,net,policy,head)
    except Exception as exc:
        report.update(status="failed",error=str(exc)[:240])
        raise
