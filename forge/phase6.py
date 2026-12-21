"""Local multi-view ranking experiment. Separate data collection, policy lock and evaluation."""
import argparse
from collections import Counter
import json
import math
import statistics
import time
import uuid

import torch

from adaptive import measured
from innerzoom import ROOT as PREVIOUS, WEIGHTS, engine, inside
from multizoom import candidates, features, locate, select
from phase4b_eval import targets
from phase6_data import DATA, ROOT, training
from region_data import atomic, digest


PARENT = PREVIOUS/"bacd27d0f4804e469ed1b57eb7e9cb67"
COUNTS = {"dev":384,"test":384,"screenspot":159,"pro":1581}


class Report:
    def __init__(self,start=False):
        if start:
            self.folder = ROOT/uuid.uuid4().hex
            self.folder.mkdir(parents=True)
            self.state = dict(run_id=self.folder.name,parent=PARENT.name,weights=WEIGHTS,
                              device=torch.cuda.get_device_name(),start=time.time(),results={},
                              training_data=digest((DATA/"train.json").read_bytes()),traces={})
            self.update(status="running",phase="Loading merged BF16")
            atomic(ROOT/"current.json",dict(run_id=self.folder.name))
        else:
            self.folder = ROOT/json.loads((ROOT/"current.json").read_bytes())["run_id"]
            self.state = json.loads((self.folder/"status.json").read_bytes())
            if (self.state["weights"]!=WEIGHTS or self.state["parent"]!=PARENT.name or
                    self.state["training_data"]!=digest((DATA/"train.json").read_bytes())):
                raise ValueError("Changed experiment inputs")

    def update(self,**fields):
        self.state.update(fields)
        self.state["ts"] = time.time()
        atomic(self.folder/"status.json",self.state)

    def save(self,key,obj):
        path = self.folder/(key+".json")
        atomic(path,obj)
        self.state["traces"][key] = digest(path.read_bytes())
        self.update()

    def read(self,key):
        raw = (self.folder/(key+".json")).read_bytes()
        if digest(raw)!=self.state["traces"][key]:
            raise ValueError("Trace mismatch: "+key)
        return json.loads(raw)


def collect(report,net,part):
    if part in report.state["traces"]:
        return report.read(part)
    if part=="train":
        groups = json.loads((DATA/"train.json").read_bytes())["groups"]
        total = sum(len(g["targets"]) for g in groups)
        source = training()
    else:
        total = COUNTS[part]
        source = targets(part)
    report.update(phase="Scoring candidate views: "+part,evaluated=0,eval_total=total)
    begin = time.monotonic()
    partial = report.folder/(part+"-partial.json")
    rows = json.loads(partial.read_bytes()) if partial.exists() else []
    start = len(rows)
    for i,(im,r) in enumerate(source):
        if i<start:
            if (rows[i]["image"],rows[i]["label"],rows[i]["box"])!=(r["image"],r["label"],list(r["box"])):
                raise ValueError("Changed data order")
            continue
        item = candidates(net,im,r["label"])
        rows.append(dict(**r,**item))
        if len(rows)%16==0 or len(rows)==total:
            seconds = time.monotonic()-begin
            rate = (len(rows)-start)/seconds
            if len(rows)%64==0:
                atomic(partial,rows)
            report.update(evaluated=len(rows),examples_s=rate,eta_s=(total-len(rows))/rate,
                          peak_gib=torch.cuda.max_memory_allocated()/2**30)
        if len(rows)%256==0:
            print(part,len(rows),flush=True)
    if len(rows)!=total:
        raise ValueError("Incomplete data")
    report.save(part,rows)
    return rows


def pairs(rows):
    # A screenshot with many alternatives must not outweigh an equally useful
    # two-view decision. Ignore ties: neither success nor failure breaks them.
    differences,importance = [],[]
    for r in rows:
        f = features(r)
        good,bad = [],[]
        for p,x in zip(r["points"],f,strict=True):
            (good if inside(p["xy"],r["box"]) else bad).append(x)
        for a in good:
            for b in bad:
                differences.append([x-y for x,y in zip(a,b,strict=True)])
                importance.append(1/(len(good)*len(bad)))
    if not differences:
        raise ValueError("No discriminating examples")
    return torch.tensor(differences,dtype=torch.float64),torch.tensor(importance,dtype=torch.float64)


def fit(x,mass,penalty):
    weights = torch.zeros(x.shape[1],dtype=x.dtype,requires_grad=True)
    opt = torch.optim.LBFGS([weights],max_iter=120,line_search_fn="strong_wolfe")
    def objective():
        opt.zero_grad()
        loss = (torch.nn.functional.softplus(-(x@weights))*mass).sum()/mass.sum()
        value = loss+penalty*weights.square().sum()
        value.backward()
        return value
    opt.step(objective)
    if not torch.isfinite(weights).all():
        raise ValueError("Non-finite fit")
    return dict(weights=weights.detach().tolist(),penalty=penalty)


def paired(outcomes):
    wins = sum(a and not b for a,b in outcomes)
    losses = sum(b and not a for a,b in outcomes)
    n = wins+losses
    prob = 2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n
    return dict(wins=wins,losses=losses,baseline=sum(b for _,b in outcomes),p=min(prob,1.))


def score(rows,rule,part):
    status = json.loads((PARENT/"status.json").read_bytes())
    raw = (PARENT/f"zoom-{part}.json").read_bytes()
    if digest(raw)!=status["results"][part]["sha256"] or status["weights"]!=WEIGHTS:
        raise ValueError("Incorrect Phase 5 comparator")
    prior = json.loads(raw)
    holo = None
    if part!="pro":
        path = ROOT.parent/"nyx_attention"/(part+"_detail.jsonl")
        holo = [json.loads(line) for line in path.read_text().splitlines()]
        if len(holo)!=len(rows):
            raise ValueError("Different Holo split")
    decisions = []
    for i,(row,old) in enumerate(zip(rows,prior,strict=True)):
        for prev in ([old,holo[i]] if holo else [old]):
            if (prev["image"],prev["label"],prev["box"])!=(row["image"],row["label"],list(row["box"])):
                raise ValueError("Unpaired comparison")
        point = select(row,rule)
        decisions.append(dict(image=row["image"],label=row["label"],box=row["box"],
                              xy=point["xy"],view=point["kind"],hit=inside(point["xy"],row["box"]),
                              phase5=inside(old["xy"],row["box"])))
    result = dict(n=len(rows),hits=sum(d["hit"] for d in decisions),
                  views=dict(Counter(d["view"] for d in decisions)),
                  crops=dict(Counter(r["crops"] for r in rows)),
                  any_hit=sum(any(inside(p["xy"],r["box"]) for p in r["points"]) for r in rows),
                  **paired([(d["hit"],d["phase5"]) for d in decisions]))
    if holo:
        result["holo"] = paired([(d["hit"],h["hit"]) for d,h in zip(decisions,holo)])
    return result,decisions


def train(report):
    if "selector" in report.state["traces"] or set(COUNTS).intersection(report.state["traces"])-{"dev"}:
        raise ValueError("Policy already locked or held-out evaluation started")
    report.update(phase="Training pairwise selector",status="running",eta_s=None)
    rows,dev = report.read("train"),report.read("dev")
    x,mass = pairs(rows)
    grid = []
    for penalty in (.0001,.001,.01,.1):
        rule = fit(x,mass,penalty)
        result,_ = score(dev,rule,"dev")
        grid.append((rule,result))
    rule,result = max(grid,key=lambda v:(v[1]["hits"],-v[1]["losses"],v[0]["penalty"]))
    report.save("selector",rule)
    report.state["results"]["dev"] = result
    report.update(policy=rule,phase="Policy locked",status="ready",
                  training=dict(examples=len(rows),pairs=len(x),informative=round(mass.sum().item()),
                                sources=dict(Counter(r["source"] for r in rows)),
                                dev_sweep=[dict(penalty=r["penalty"],hits=s["hits"]) for r,s in grid]))
    print("locked",rule["penalty"],result,flush=True)


def locked(report):
    rule = report.read("selector")
    if rule!=report.state["policy"]:
        raise ValueError("Policy not locked")
    return rule


def evaluate(report):
    rule = locked(report)
    report.update(status="running",phase="Loading held-out benchmark")
    net = engine()
    for part in ("test","screenspot","pro"):
        rows = collect(report,net,part)
        result,trace = score(rows,rule,part)
        report.save("choices-"+part,trace)
        report.state["results"][part] = result
        report.update(phase="Scored "+part)
        print(part,result,flush=True)
    report.update(phase="Matched latency",evaluated=None,eval_total=None)
    timings = []
    for i,(image,r) in enumerate(targets("test")):
        if i>=35:
            break
        proposal,ms = measured(lambda:locate(net,image,r["label"],rule))
        if i>=3:
            timings.append(dict(ms=ms,crops=proposal["crops"],view=proposal["view"]))
    report.save("timings",timings)
    times = sorted(t["ms"] for t in timings)
    report.update(phase="Scored all benchmarks",status="ready",
                  timing=dict(n=len(times),median_ms=statistics.median(times),p95_ms=times[30],
                              mean_ms=statistics.mean(times),crops=dict(Counter(t["crops"] for t in timings))))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--new",action="store_true")
    parser.add_argument("--stage",choices=("collect","fit","evaluate"),default="collect")
    args = parser.parse_args()
    if args.new and args.stage!="collect":
        parser.error("--new starts proposal collection")
    torch.set_num_threads(3)
    report = Report(args.new)
    try:
        if args.stage=="fit":
            train(report)
        elif args.stage=="evaluate":
            evaluate(report)
        else:
            report.update(status="running",phase="Preparing selector supervision")
            net = engine()
            for split in ("train","dev"):
                collect(report,net,split)
            report.update(status="ready",phase="Training and validation proposals verified")
    except Exception as exc:
        report.update(status="failed",error=str(exc)[:240])
        raise
