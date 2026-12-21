"""Learn the value of more views and verify candidate clicks against local visual evidence."""
import math

import numpy as np
from PIL import Image
import torch

from innerzoom import DETAIL, inside, predict, ranked_cells
from multizoom import features as view_features, proposal, select, views
from phase4b_eval import targets
from phase6 import fit
from phase6_data import training
from phase7 import Report, features
from phase7_student import restore


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def context(p,size):
    # Available before any crop is computed. No boxes, IDs or benchmark names.
    z = min(1.25,max(0.,math.log2(max(size[0]/1344,size[1]/768))))
    c,m,n = p["confidence"],p["margin"],p["nearby"]
    return [1.,z,c,m,n,c*z,n*z,m*z,c*c,m*m,float(p["edge"]<.025),float(z>0)]


def evidence(image,point):
    """Check whether this coordinate sits on a detailed control or a flat patch."""
    x,y = (int(v*d) for v,d in zip(point["xy"],image.size))
    patch = np.asarray(image.crop((x-24,y-24,x+24,y+24)).convert("L"),dtype=np.float32)/255.
    gradient = np.abs(np.diff(patch,axis=0))[:,:-1]+np.abs(np.diff(patch,axis=1))[:-1,:]
    return [float(patch.std()),float(gradient.mean()),float(gradient[16:32,16:32].mean()),
            float(gradient[20:28,20:28].max()),float((gradient>.2).mean())]


def checks(row):
    base = view_features(row)
    return [x+p["visual"]+[p["confidence"]*x[8],p["margin"]*x[8],p["nearby"]*x[8]]
            for x,p in zip(base,row["points"],strict=True)]


def verify(row,policy):
    points = row["points"]
    scores = [dot(x,policy["verifier"]) for x in checks(row)]
    old = select(row,policy["teacher"])
    idx = max(range(len(scores)),key=scores.__getitem__)
    return points[idx] if scores[idx]-scores[points.index(old)]>policy["override"] else old


def annotations(report,part):
    if part not in ("train","dev"):
        raise ValueError("Not a policy fitting split")
    rows = report.teacher.read(part)
    source = training() if part=="train" else targets(part)
    for i,(row,(image,r)) in enumerate(zip(rows,source,strict=True)):
        if (row["image"],row["label"],row["box"])!=(r["image"],r["label"],list(r["box"])):
            raise ValueError("Different supervision source")
        for p in row["points"]:
            p["visual"] = evidence(image,p)
        if i%128==0:
            report.update(phase="Local visual evidence: "+part,evaluated=i,eval_total=len(rows))
    return rows


def train_verifier(rows):
    differences,mass = [],[]
    for row in rows:
        good,bad = [],[]
        for p,x in zip(row["points"],checks(row),strict=True):
            (good if inside(p["xy"],row["box"]) else bad).append(x)
        for a in good:
            for b in bad:
                differences.append([x-y for x,y in zip(a,b,strict=True)])
                mass.append(1/(len(good)*len(bad)))
    return fit(torch.tensor(differences,dtype=torch.double),torch.tensor(mass,dtype=torch.double),.001)["weights"]


def route_fit(rows,rule):
    # Full-feedback one-step value estimates. The global action is the reference.
    contexts,gains = [],[]
    for r in rows:
        if not r["crops"]:
            continue
        base = r["points"][0]
        detail = next((p for p in r["points"] if p["kind"]=="detail"),base)
        full = select(r,rule)
        contexts.append(context(base,r["size"]))
        hit = int(inside(base["xy"],r["box"]))
        gains.append([int(inside(p["xy"],r["box"]))-hit for p in (detail,full)])
    x,y = torch.tensor(contexts,dtype=torch.double),torch.tensor(gains,dtype=torch.double)
    return torch.linalg.solve(x.T@x+2*torch.eye(x.size(1),dtype=x.dtype),x.T@y).T.tolist()


def route(base,size,n,policy):
    if not n:
        return "direct"
    x = context(base,size)
    detail,full = (dot(weights,x) for weights in policy["values"])
    cost = policy["cost"]
    # One unit = cost of one extra view. The two/three crop cases are batched.
    scores = dict(direct=0.,detail=detail-cost,full=full-cost*(1.8 if n==2 else 2.6))
    return max(scores,key=scores.get)


def choose(row,student,action,policy):
    if action=="direct":
        return student if policy["student"] else row["points"][0]
    if action=="detail":
        return next((p for p in row["points"] if p["kind"]=="detail"),row["points"][0])
    if action!="full":
        raise ValueError("Unrecognized view action")
    return verify(row,policy)


def trial(rows,students,policy):
    hits = crops = directs = full = 0
    for r,s in zip(rows,students,strict=True):
        action = route(r["points"][0],r["size"],r["crops"],policy)
        p = choose(r,dict(xy=s[0][:2]),action,policy)
        hits += inside(p["xy"],r["box"])
        directs += action=="direct"
        full += action=="full"
        crops += r["crops"] if action=="full" else int(action=="detail")
    return dict(hits=hits,n=len(rows),direct=directs,full=full,crops=crops)


def lock(report):
    if "locked" in report.state["traces"] or report.state["results"]:
        raise ValueError("Cannot retune this run")
    report.update(status="running",phase="Training verifier and compute router")
    rows = annotations(report,"train")
    dev = annotations(report,"dev")
    students = report.read("student-dev")
    epoch = report.state["student"]["best_epoch"]
    base = dict(values=route_fit(rows,report.rule),teacher=report.rule,
                verifier=train_verifier(rows),epoch=epoch,
                student_sha256=report.state["shards"][f"student-{epoch}"])
    sweep = []
    for cost in (0.,.01,.02,.04,.06,.08,.12):
        for override in (0.,.5,1.5,1000.):
            for student in (False,True):
                settings = dict(cost=cost,override=override,student=student)
                sweep.append(dict(**settings,**trial(dev,students,dict(base,**settings))))
    # Tolerate at most two fewer dev hits than MultiZoom or the best sweep entry.
    teacher_hits = report.teacher.state["results"]["dev"]["hits"]
    floor = max(teacher_hits,max(r["hits"] for r in sweep))-2
    eligible = [r for r in sweep if r["hits"]>=floor]
    best = min(eligible or sweep,key=lambda r:((0 if eligible else -r["hits"]),r["crops"],-r["hits"],-r["override"]))
    policy = dict(base,**{k:best[k] for k in ("cost","override","student")})
    report.save("dev-sweep",sweep)
    report.save("locked",policy)
    report.update(status="ready",phase="Policy locked",policy=policy,dev=best,dev_floor=floor,
                  evaluated=len(dev),eval_total=len(dev))
    print("Locked",best,"floor",floor,"best",max(r["hits"] for r in sweep),flush=True)


def load(report):
    policy = report.read("locked")
    epoch = policy["epoch"]
    if (policy!=report.state["policy"] or policy["teacher"]!=report.rule or
            policy["student_sha256"]!=report.state["shards"][f"student-{epoch}"]):
        raise ValueError("Inconsistent policy lock")
    return policy,restore(report,epoch)


@torch.no_grad()
def infer(net,image,label,policy,head,diagnostic=False):
    screen = image if image.mode=="RGB" else image.convert("RGB")
    maps,prob,shift = features(net,screen,label)
    peaks = ranked_cells(prob,shift,32)[0].tolist()
    base = proposal("global",(0,0,*screen.size),screen.size,peaks)
    crops = views(screen.size,peaks)
    action = route(base,screen.size,len(crops),policy)
    student = None
    if diagnostic or (action=="direct" and policy["student"]):
        logits,offset = head(maps,prob,shift)
        x,y,c = ranked_cells(logits.softmax(-1),offset)[0,0].tolist()
        student = dict(xy=[x,y],confidence=c,kind="student")
    if action=="direct":
        crops = []
    elif action=="detail":
        crops = [v for v in crops if v[0]=="detail"]
    points = [base]
    if crops:
        frames = [screen.crop(rect).resize(DETAIL,Image.Resampling.LANCZOS) for _,rect in crops]
        predictions = predict(net,frames,[label]*len(frames),32)
        for (kind,rect),ranks in zip(crops,predictions,strict=True):
            point = proposal(kind,rect,screen.size,ranks)
            if inside(point["xy"],(0,0,1,1)):
                points.append(point)
    if action=="full":
        for p in points:
            p["visual"] = evidence(screen,p)
    chosen = choose(dict(points=points,size=screen.size),student,action,policy)
    if not inside(chosen["xy"],(0,0,1,1)) or not 0<=chosen["confidence"]<=1:
        raise ValueError("Invalid prediction")
    result = dict(xy=chosen["xy"],view=chosen["kind"],confidence=chosen["confidence"],
                  action=action,crops=len(crops),zoomed=bool(crops),accepted=chosen["kind"] not in ("global","student"))
    if diagnostic:
        result.update(global_xy=base["xy"],student_xy=student["xy"])
    return result


if __name__=="__main__":
    torch.set_num_threads(3)
    report = Report()
    try:
        lock(report)
    except Exception as exc:
        report.update(status="failed",error=str(exc)[:240])
        raise
