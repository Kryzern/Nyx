"""Phase 5: one global 4B pointer pass, then an optional 1:1 pixel crop."""
import json
import math
import time
import uuid

from PIL import Image
import torch

from adaptive import DETAIL
from phase4 import OUT
from phase4_eval import selected
from phase4b_eval import merge
from region_data import atomic, digest
from replay import RESULTS


ROOT = RESULTS/"nyx_phase5"
PARENT = OUT/"d85f9f9139d24e85a67508df6fa2a0c8"
WEIGHTS = "6de62476892b6c46c026fd02711d912300b49c35ec7fe4bec60528236d624a33"
GRID = (24,42)


class Report:
    def __init__(self, start=False):
        if start:
            self.folder = ROOT/uuid.uuid4().hex
            self.folder.mkdir(parents=True)
            self.state = dict(run_id=self.folder.name,parent=PARENT.name,weights=WEIGHTS,
                              size=list(DETAIL),device=torch.cuda.get_device_name(),
                              start=time.time(),results={},status="running",phase="Loading merged pointer")
            self.update()
            atomic(ROOT/"current.json",dict(run_id=self.folder.name))
        else:
            self.folder = ROOT/json.loads((ROOT/"current.json").read_bytes())["run_id"]
            self.state = json.loads((self.folder/"status.json").read_bytes())
            if self.state["weights"]!=WEIGHTS:
                raise ValueError("Changed Phase 4B source")

    def update(self,**fields):
        self.state.update(fields)
        self.state["ts"] = time.time()
        atomic(self.folder/"status.json",self.state)

    def save(self,name,rows):
        path = self.folder/(name+".json")
        atomic(path,rows)
        return digest(path.read_bytes())


def engine():
    net,_,_,best = selected(PARENT)
    if best["sha256"]!=WEIGHTS:
        raise ValueError("Unexpected Phase 4B adapter")
    merge(net)
    return net


def window(size,xy):
    """Clamp, rather than shrink, crops near the edge. Pad only genuinely smaller axes."""
    left,top = (min(max(round(x*n)-d//2,0),max(0,n-d)) for n,x,d in zip(size,xy,DETAIL))
    return (left,top,left+DETAIL[0],top+DETAIL[1])


def inside(point,box):
    return box[0]<=point[0]<box[2] and box[1]<=point[1]<box[3]


def crop_point(xy,crop,size):
    return [(crop[i]+xy[i]*DETAIL[i])/size[i] for i in (0,1)]


def regions(size,ranked):
    """Keep high-scoring spatially distinct crops; never consult the label box."""
    chosen = []
    for x,y,_ in ranked:
        rect = window(size,(x,y))
        if all(max(0,DETAIL[0]-abs(rect[0]-r[0]))*max(0,DETAIL[1]-abs(rect[1]-r[1]))
               <=math.prod(DETAIL)*.5 for r in chosen):
            chosen.append(rect)
        if len(chosen)==3:
            break
    return chosen


def distributions(net,maps,states):
    logits,offset = net.probes(torch.stack([states[i] for i in net.layers]))
    fine,shift = net.spatial(maps)
    prob = torch.cat((logits,fine[None])).softmax(-1)
    shifts = torch.cat((offset,shift[None]))
    delta = (prob[...,None]*shifts).sum(0)/prob.sum(0)[...,None].clamp_min(1e-8)
    return prob.mean(0),delta


def ranked_cells(prob,delta,k=1):
    h,w = GRID
    if prob.shape[-1]!=h*w:
        raise ValueError("Missing 24x42 visual grid")
    index = torch.argsort(prob,dim=-1,descending=True,stable=True)[:,:k] if k>1 else prob.argmax(-1,keepdim=True)
    cell = torch.stack((index%w,index//w),-1)
    shifted = cell+delta.gather(1,index[...,None].expand(-1,-1,2))
    xy = torch.stack((shifted[...,0]/w,shifted[...,1]/h),-1)
    return torch.cat((xy,prob.gather(1,index)[...,None]),-1)


@torch.no_grad()
def predict(net,views,labels,k=1):
    if any(v.size!=DETAIL for v in views):
        raise ValueError("Expected full 1344x768 views")
    inputs = net.readout.inputs(views,labels)
    maps,states = net.readout.extract(inputs,net.depth,True)
    points = ranked_cells(*distributions(net,maps,states),k)
    if not torch.isfinite(points).all():
        raise FloatingPointError("Invalid pointer prediction")
    return points.tolist()


def gate(size,confidence,policy):
    return any(n>d for n,d in zip(size,DETAIL)) or confidence<policy["threshold"]


def choose(coarse,fine,size,policy):
    if fine is not None and gate(size,coarse[2],policy):
        if inside(fine,(0,0,1,1)) and fine[2]>=coarse[2]*policy["ratio"]:
            return fine,True
    return coarse,False


def locate(net,image,label,policy,forward=predict):
    image = image.convert("RGB")
    view = image.resize(DETAIL,Image.Resampling.LANCZOS)
    coarse = forward(net,[view],[label])[0][0]
    fine = None
    if gate(image.size,coarse[2],policy):
        crop = window(image.size,coarse)
        candidate = forward(net,[image.crop(crop)],[label])[0][0]
        fine = crop_point(candidate,crop,image.size)+[candidate[2]]
    point,accepted = choose(coarse,fine,image.size,policy)
    return dict(xy=point[:2],confidence=point[2],zoomed=fine is not None,accepted=accepted)
