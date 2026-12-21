"""Measure coarse crop coverage before evaluating any crop prediction."""
import json
import math

from PIL import Image
import torch

from innerzoom import DETAIL, PARENT, Report, engine, inside, predict, regions, window
from phase4b_eval import targets
from region_data import digest


def coverage(size,box,windows):
    l,t,r,b = [v*d for v,d in zip(box,size*2)]
    return dict(center=any(inside(((l+r)/2,(t+b)/2),crop) for crop in windows),
                full=any(x<=l and y<=t and r<=u and b<=v for x,y,u,v in windows))


def coarse(net,report,part):
    total = {"dev":384,"test":384,"screenspot":159,"pro":1581}[part]
    report.update(phase="Coarse recall: "+part,evaluated=0,eval_total=total)
    rows,views,chunk = [],[],[]
    prior = None
    if part!="dev":
        raw = (PARENT/f"merged-{part}.json").read_bytes()
        if digest(raw)!=json.loads((PARENT/"merged.json").read_bytes())["results"][part]["sha256"]:
            raise ValueError("Unverified reference predictions")
        prior = json.loads(raw)
    for im,row in targets(part):
        chunk.append((im.size,row))
        views.append(im.resize(DETAIL,Image.Resampling.LANCZOS))
        if len(chunk)<4 and len(rows)+len(chunk)<total:
            continue
        batches = predict(net,views,[r["label"] for _,r in chunk],1008 if part=="pro" else 1)
        for (size,item),ranked in zip(chunk,batches,strict=True):
            point = ranked[0]
            result = dict(**item,size=size,coarse=point,hit=inside(point,item["box"]))
            if prior is not None:
                old = prior[len(rows)]
                if (item["image"],item["label"],list(item["box"]))!=(old["image"],old["label"],old["box"]):
                    raise ValueError("Unpaired evaluation")
                result["matches_prior"] = result["hit"]==old["hit"]
            if part=="pro":
                rects = regions(size,ranked)
                result.update(windows=rects,top1=coverage(size,item["box"],rects[:1]),
                              top3=coverage(size,item["box"],rects),
                              raw3=coverage(size,item["box"],[window(size,p) for p in ranked[:3]]))
            rows.append(result)
        views.clear()
        chunk.clear()
        if len(rows)%32==0:
            report.update(evaluated=len(rows))
        if len(rows)%320==0:
            print(part,len(rows),flush=True)
    if len(rows)!=total:
        raise ValueError("Incomplete split")
    summary = dict(n=total,hits=sum(r["hit"] for r in rows),
                   sha256=report.save("coarse-"+part,rows))
    if prior is not None:
        summary["changed_outcomes"] = sum(not r["matches_prior"] for r in rows)
    if part=="pro":
        for k in ("top1","top3","raw3"):
            summary[k] = {m:sum(r[k][m] for r in rows) for m in ("center","full")}
        summary["mean_area_fraction"] = sum(math.prod(min(x,d) for x,d in zip(r["size"],DETAIL))
                                            /math.prod(r["size"]) for r in rows)/total
    report.state.setdefault("coarse",{})[part] = summary
    report.update(evaluated=total)
    print(part,summary,flush=True)
    return rows


if __name__=="__main__":
    torch.set_num_threads(3)
    report = Report(start=True)
    try:
        net = engine()
        coarse(net,report,"pro")
        report.update(status="ready",phase="Coarse recall measured")
    except Exception as exc:
        report.update(status="failed",error=str(exc)[:240])
        raise
