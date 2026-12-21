"""Local one-pass grounding with an optional higher-resolution Holo fallback."""
import argparse
import json
import math
from pathlib import Path
import statistics
import time

from PIL import Image
import torch

from attention import SIZE, WORK, SpatialReadout, examples, images
from holo import Holo
from pointer import inside
from replay import RESULTS
from spatial_head import decode, load_head


DETAIL = (1344,768)


class Adaptive:
    """Return proposals only. No authorization to send input follows from confidence."""
    def __init__(self, model, path=WORK/"attention.pt"):
        self.model = model
        self.readout = SpatialReadout(model)
        self.depth, self.head = load_head(path)

    @torch.no_grad()
    def direct(self, views, labels):
        batch = self.readout.inputs(views, labels)
        features, _ = self.readout.extract(batch,depth=self.depth)
        xy, confidence = decode(self.head(features), features.shape[-2:])
        return list(zip(xy.tolist(),confidence.tolist()))

    def locate(self, image, label, threshold):
        view = image.resize(DETAIL,Image.Resampling.LANCZOS)
        (xy, confidence), = self.direct([view],[label])
        if confidence >= threshold:
            return xy, "direct"
        batch = self.model.inputs([view],[label],pixels=math.prod(DETAIL))
        points,_ = self.model.generate(batch)
        return points[0], "generation" if points[0] else "abstain"


def measured(call):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = call()
    torch.cuda.synchronize()
    return out, (time.perf_counter()-start)*1000


def evaluate(engine, part, mode, batch_size, limit):
    # Keep predictions and normalized reference boxes for independent re-scoring.
    path = WORK / f"{part}_{mode}.jsonl"
    rows = examples(part)[:limit]
    records = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    if any(r["image"] != rows[i][0] or r["label"] != rows[i][1] or r["depth"] != engine.depth
           for i,r in enumerate(records)):
        raise ValueError("Incompatible partial results")
    size = SIZE if mode=="base" else DETAIL
    with path.open("a",encoding="utf8") as f:
        for i in range(len(records),len(rows),batch_size):
            group = rows[i:i+batch_size]
            ims,labels,boxes = zip(*images(part,group))
            views = [im.resize(size,Image.Resampling.BILINEAR if mode=="base"
                               else Image.Resampling.LANCZOS) for im in ims]
            if mode=="direct":
                results, ms = measured(lambda: engine.direct(views,labels))
            else:
                xy,ms = measured(lambda: engine.model.generate(
                    engine.model.inputs(views,labels,pixels=math.prod(size)))[0])
                results = [(p,None) for p in xy]
            for (name, label,_),box,(point,confidence) in zip(group, boxes, results,strict=True):
                correct = point is not None and inside(torch.tensor(point),torch.tensor(box)).item()
                record = dict(image=name,label=label,box=box,xy=point,confidence=confidence,
                              hit=correct,depth=engine.depth,batch=len(group),batch_ms=ms)
                f.write(json.dumps(record)+"\n")
                records.append(record)
            f.flush()
            if i%(batch_size*10)==0 or len(records)==len(rows):
                print(part,mode,len(records),"/",len(rows),sum(x["hit"] for x in records),
                      "hits",round(ms),"ms/batch",flush=True)


def combine(fast, deep, threshold):
    if any((a["image"],a["label"],a["box"])!=(b["image"],b["label"],b["box"])
           for a,b in zip(fast,deep,strict=True)):
        raise ValueError("Unpaired runs")
    return [a if a["confidence"]>=threshold else b for a,b in zip(fast,deep)]


def select(fast, deep):
    # Maximize fast-path usage on development while matching full-detail generation.
    # Require the routed subset to match it as well; never optimize on test labels.
    target = sum(x["hit"] for x in deep)
    for threshold in (.50,.60,.70,.80,.90,.95,.98,1.01):
        if sum(x["hit"] for x in combine(fast,deep,threshold)) >= target:
            return threshold


def read(part,mode):
    rows = [json.loads(l) for l in (WORK/f"{part}_{mode}.jsonl").read_text().splitlines()]
    if len(rows) != len(examples(part)):
        raise ValueError("Full split required")
    return rows


def summary():
    threshold = select(read("dev","direct"),read("dev","detail"))
    report = dict(threshold=threshold,device=torch.cuda.get_device_name(),results={})
    for part in ("dev","test","screenspot"):
        fast, deep = read(part,"direct"), read(part,"detail")
        chosen = combine(fast,deep,threshold)
        if part=="screenspot":
            base = read(part,"base")
        else:
            base = json.loads((RESULTS/"nyx_ground"/(part+"_base.json")).read_bytes())
        if any(max(abs(x-y) for x,y in zip(a["box"],b["box"]))>1e-6
               for a,b in zip(fast,base,strict=True)):
            raise ValueError("Baseline labels differ")
        report["results"][part] = dict(
            n=len(fast), **{k:sum(x["hit"] for x in v) for k,v in
                           (("base",base),("detail",deep),("direct",fast),("adaptive",chosen))},
            exits=sum(x["confidence"]>=threshold for x in fast),
            wins=sum(x["hit"] and not b["hit"] for x,b in zip(chosen,base)),
            losses=sum(b["hit"] and not x["hit"] for x,b in zip(chosen,base)))
    return report


def timing(engine, threshold):
    # Separate batch-one measurements; include preprocessing, exclude disk and capture.
    rows = examples("dev")[:35]
    series = {"direct":[], "generation":[], "adaptive":[]}
    exits = 0
    for i,(im,label,_) in enumerate(images("dev",rows)):
        def view():
            return im.resize(DETAIL, Image.Resampling.LANCZOS)
        direct, a = measured(lambda: engine.direct([view()],[label]))
        _, b = measured(lambda: engine.model.generate(engine.model.inputs(
            [view()],[label],pixels=math.prod(DETAIL))))
        (_,route), c = measured(lambda: engine.locate(im,label,threshold))
        if (route=="direct") != (direct[0][1]>=threshold):
            raise ValueError("Inconsistent router")
        if i >= 3:
            exits += route=="direct"
            for values,elapsed in zip(series.values(),(a,b,c)):
                values.append(elapsed)
    return dict(n=32, exits=exits, peak_gib=torch.cuda.max_memory_allocated()/2**30,
                **{k:dict(p50_ms=statistics.median(v),p95_ms=sorted(v)[30],
                           mean_ms=statistics.mean(v)) for k,v in series.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--limit",type=int)
    p.add_argument("--parts",nargs="+",default=["dev","test","screenspot"])
    args = p.parse_args()
    torch.set_num_threads(3)
    model = Adaptive(Holo(RESULTS/"holo_processor"))
    for part in args.parts:
        for mode in (["direct","detail","base"] if part=="screenspot" else ["direct","detail"]):
            evaluate(model,part,mode,args.batch,args.limit)
    if args.limit is None and set(args.parts)=={"dev","test","screenspot"}:
        result = summary()
        result["timings"] = timing(model,result["threshold"])
        (WORK/"adaptive.json").write_text(json.dumps(result,indent=2))
        print(result)
