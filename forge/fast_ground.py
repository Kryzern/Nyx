"""One high-resolution pass, with a second opinion from the original trained Nyx probes."""
import argparse
import json
import math
import statistics
import time

from PIL import Image
import torch

from adaptive import DETAIL, combine, evaluate, measured, read
from attention import SpatialReadout, WORK, examples, images
from holo import DEPTHS, Holo
from pointer import Pointers, inside
from replay import RESULTS, load_verified
from spatial_head import decode, load_head


class Grounder:
    """One worker per model. Return normalized coordinates, never issue a click."""
    def __init__(self):
        self.model = Holo(RESULTS/"holo_processor")
        self.readout = SpatialReadout(self.model)
        self.depth, self.spatial = load_head(WORK/"attention.pt")
        # Keep the development-selected L20 and its adjacent deeper probe.
        self.layers = [DEPTHS.index(d) for d in (20,24) if d <= self.depth]
        if not self.layers:
            raise ValueError("A spatial model at depth >= 20 is required")
        self.probes = Pointers(len(self.layers))
        ck = load_verified()
        self.probes.load_state_dict({k:v[self.layers] for k,v in ck["weights"].items()})
        self.probes.cuda().eval()

    @torch.no_grad()
    def candidates(self, views, labels):
        batch = self.readout.inputs(views,labels)
        maps, states = self.readout.extract(batch,depth=self.depth,include_old=True)
        grid = maps.shape[-2:]
        direct, shift = self.probes(states[self.layers])
        spatial, fine = self.spatial(maps)
        all_logits = torch.cat((direct,spatial[None]))
        all_shift = torch.cat((shift,fine[None]))
        distributions = all_logits.softmax(-1)
        # Mix probabilities rather than logits: either detector may miss a small icon.
        avg = distributions.mean(0)
        offsets = ((distributions[...,None]*all_shift).sum(0) /
                   distributions.sum(0)[...,None].clamp_min(1e-8))
        xy, score = decode((avg.clamp_min(1e-12).log(),offsets), grid)
        original, original_score = decode((direct[0],shift[0]),grid)
        return torch.cat((xy,score[:,None],original,original_score[:,None]),1).tolist()

    def locate(self, image, query, policy):
        if not query.strip() or "<|" in query or len(query)>256:
            raise ValueError("Expected a short plain-text GUI target")
        view = image.convert("RGB").resize(DETAIL,Image.Resampling.LANCZOS)
        threshold = policy["threshold"]
        if threshold <= 1:
            proposal, = self.candidates([view],[query])
            start = 3 if policy["head"]=="original" else 0
            x,y,c = proposal[start:start+3]
            if c>=threshold:
                return [x,y],"direct"
        points,_ = self.model.generate(self.model.inputs([view],[query],pixels=math.prod(DETAIL)))
        return points[0],"generation" if points[0] else "abstain"

    def propose(self, image, query, *, fast=False):
        """Map the proposal to image-local pixels. No mouse input or desktop capture."""
        policy = ({"head":"fusion","threshold":0.} if fast else
                  json.loads((WORK/"policy.json").read_bytes()))
        xy, mode = self.locate(image,query,policy)
        if xy is None or not all(0 <= v <= 1 for v in xy):
            return dict(mode="abstain", pixel=None)
        return dict(mode=mode, pixel=[min(int(v*n), n-1) for v,n in zip(xy,image.size)])


def proposals(engine, part):
    rows = examples(part)
    path = WORK / f"{part}_fusion.jsonl"
    result = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    with path.open("a",encoding="utf8") as f:
        for i in range(len(result),len(rows),4):
            chunk = rows[i:i+4]
            ims,labels,boxes = zip(*images(part,chunk))
            views = [im.resize(DETAIL,Image.Resampling.LANCZOS) for im in ims]
            batch = engine.candidates(views, labels)
            for (name,query,_),p,box in zip(chunk,batch,boxes,strict=True):
                row = dict(image=name,label=query,box=list(box),candidates=p)
                result.append(row)
                f.write(json.dumps(row)+"\n")
            f.flush()
            if i%80 == 0:
                print(part, len(result),flush=True)
    return result


def select_head(rows, name):
    start = {"original":3,"fusion":0}[name]
    out = []
    for r in rows:
        x,y,score = r["candidates"][start:start+3]
        hit = inside(torch.tensor([x,y]),torch.tensor(r["box"])).item()
        out.append(dict(image=r["image"],label=r["label"],box=r["box"],xy=[x,y],
                        confidence=score,hit=hit))
    return out


def hits(rows):
    return sum(r["hit"] for r in rows)


def calibrate(dev, detail):
    """Use only development rows. Never accept a slower route to match generation."""
    candidates = []
    for head in ("original","fusion"):
        direct = select_head(dev,head)
        for cutoff in (.15,.20,.25,.30,.35,.40,.45,.50,.55,.60,.65,.70,.75,.80,.85,.90,.95):
            routed = combine(direct, detail, cutoff)
            exits = sum(r["confidence"]>=cutoff for r in direct)
            if exits >= len(dev)*.25 and hits(routed) >= hits(detail):
                candidates.append((exits,hits(routed),head,cutoff))
    _,_,head,cutoff = max(candidates,default=(0,0,"generation",1.01))
    return dict(head=head,threshold=cutoff)


def compare(engine):
    result = {"device":torch.cuda.get_device_name(),"depth":engine.depth,"results":{}}
    for part in ("dev","test","screenspot"):
        rows = proposals(engine,part)
        detail = read(part,"detail")
        if part=="dev":
            policy = calibrate(rows,detail)
            result["policy"] = policy
            (WORK/"policy.json").write_text(json.dumps(policy))
        heads = {key:select_head(rows,key) for key in ("original","fusion")}
        route = heads.get(policy["head"],heads["fusion"])
        chosen = combine(route,detail,policy["threshold"])
        result["results"][part] = dict(total=len(rows),detail=hits(detail),routed=hits(chosen),
            exits=sum(x["confidence"]>=policy["threshold"] for x in route),
            **{k:hits(v) for k,v in heads.items()})
        print(part,result["results"][part],policy,flush=True)
    return result


def profile(engine, policy):
    times = {"direct":[], "generation":[], "routed":[]}
    count = 0
    # Use a different set from the calibration split, no image or feature reuse.
    for i,(im,label,_) in enumerate(images("test",examples("test")[:35])):
        view = lambda: im.resize(DETAIL, Image.Resampling.LANCZOS)
        _,a = measured(lambda:engine.candidates([view()],[label]))
        _,b = measured(lambda:engine.model.generate(engine.model.inputs([view()],[label],pixels=math.prod(DETAIL))))
        (_,mode),c = measured(lambda:engine.locate(im,label,policy))
        if i>=3:
            count += mode=="direct"
            for key,t in zip(times,(a,b,c)):
                times[key].append(t)
    return dict(measured=32,exits=count,**{k:dict(median_ms=statistics.median(v),
                  p95_ms=sorted(v)[30],mean_ms=statistics.mean(v)) for k,v in times.items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",type=Path)
    parser.add_argument("--target")
    parser.add_argument("--fast",action="store_true",help="Opt into the lower-accuracy fused head")
    parser.add_argument("--benchmark",action="store_true")
    args = parser.parse_args()
    if args.benchmark and (args.image or args.target or args.fast):
        parser.error("Choose either the benchmark or a single image")
    if not args.benchmark and not (args.image and args.target):
        parser.error("Pass --image and --target or --benchmark")
    torch.set_num_threads(3)
    worker = Grounder()
    if not args.benchmark:
        with Image.open(args.image) as image:
            print(json.dumps(worker.propose(image,args.target,fast=args.fast)))
        raise SystemExit()
    result = compare(worker)
    result["timings"] = profile(worker,result["policy"])
    evaluate(worker,"test","base",4,None)
    result["results"]["test"]["local_base"] = hits(read("test","base"))
    result["results"]["screenspot"]["local_base"] = hits(read("screenspot","base"))
    (WORK/"fusion.json").write_text(json.dumps(result,indent=2))
    print(result["timings"])
