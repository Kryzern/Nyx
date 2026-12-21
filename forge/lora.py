"""Trainable residual projections for a frozen Holo backbone and the Phase 3 heads."""
from contextlib import contextmanager
import io
import json
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from adaptive import DETAIL
from attention import SpatialReadout
from holo import Holo, REVISION
from pointer import Pointers
from region_data import ROOT, digest
from region_train import outputs, region_loss, shared_vision
from replay import RESULTS
from spatial_head import SpatialHead, decode
from windows_data import ATLAS


DEPTH = 24
RANK = 32


class Adapter(nn.Module):
    """FP32 master weights, BF16 low-rank products. Zero B starts at the original function."""
    def __init__(self, base, rank=RANK):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device))
        nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        return y + F.linear(F.linear(x,self.a.to(x.dtype)),self.b.to(x.dtype))*2


class Recompute(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        if not torch.is_grad_enabled():
            return self.module(*args,**kwargs)
        return checkpoint(self.module,*args,use_reentrant=False,**kwargs)


def attach(layers):
    adapters = {}
    for i,block in enumerate(layers[:DEPTH],1):
        names = (["self_attn."+k+"_proj" for k in ("q","k","v","o")]
                 if i%4==0 else ["linear_attn.in_proj_qkv","linear_attn.out_proj"])
        for path in names+["mlp.down_proj"]:
            parent, key = path.split(".")
            module = getattr(block,parent)
            adapter = Adapter(getattr(module,key))
            setattr(module,key,adapter)
            adapters[f"{i}.{path}"] = adapter
        # Attention hooks collect Q/K on the original forward only. Do not replay them.
        if i%4:
            block.linear_attn = Recompute(block.linear_attn)
        block.mlp = Recompute(block.mlp)
    return adapters


@contextmanager
def disable(adapters):
    active = [a for a in adapters.values() if a.enabled]
    try:
        for a in active:
            a.enabled = False
        yield
    finally:
        for a in active:
            a.enabled = True


def phase3_inputs():
    manifest = (ROOT/"train.json").read_bytes()
    data = json.loads(manifest)
    folder = ROOT/json.loads((ROOT/"current.json").read_bytes())["run_id"]
    meta = json.loads((folder/"checkpoints.json").read_bytes())["best"]
    raw = (folder/meta["file"]).read_bytes()
    if digest(raw)!=meta["sha256"]:
        raise ValueError("Phase 3 checkpoint integrity failure")
    ck = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
    state = ck["state"]
    if (data["atlas"]!=ATLAS or state["manifest"]!=digest(manifest) or state["model"]!=REVISION
            or state["run_id"]!=folder.name or state["step"]!=meta["step"] or
            tuple(state["size"])!=DETAIL or not state["shared_vision_verified"]):
        raise ValueError("Unmatched Phase 3 model, manifest or resolution")
    return data["groups"],ck,meta["sha256"]


def fused(logits, shifts):
    prob = logits.softmax(-1)
    offset = (prob[...,None]*shifts).sum(0)/prob.sum(0)[...,None].clamp_min(1e-8)
    return decode((prob.mean(0).clamp_min(1e-12).log(),offset),(24,42))[0]


class Student:
    depth = DEPTH
    layers = [4,5]  # L20 and L24 in the sequence of eight full-attention taps

    def __init__(self, ck):
        self.model = Holo(RESULTS/"holo_processor")
        self.readout = SpatialReadout(self.model)
        self.probes = Pointers(2).cuda()
        self.spatial = SpatialHead(DEPTH).cuda()
        self.probes.load_state_dict(ck["probes"])
        self.spatial.load_state_dict(ck["spatial"])
        self.adapters = attach(self.model.layers)
        self.params = {f"{name}.{factor}":getattr(adapter,factor)
                       for name,adapter in self.adapters.items() for factor in ("a","b")}
        self.heads = {f"{part}.{key}":v for part in ("probes","spatial")
                      for key,v in getattr(self,part).named_parameters()}
        if {id(p) for p in self.model.net.parameters() if p.requires_grad} != {id(p) for p in self.params.values()}:
            raise ValueError("Unexpected trainable backbone parameter")
        self.opt = torch.optim.AdamW([dict(params=list(self.params.values()),lr=2e-5),
                                      dict(params=list(self.heads.values()),lr=3e-5)],weight_decay=.01)

    @torch.no_grad()
    def predict(self, views, labels):
        batch = self.readout.inputs(views,labels)
        maps,states = self.readout.extract(batch,DEPTH,True)
        logits,offset = self.probes(states[self.layers])
        fine,shift = self.spatial(maps)
        return fused(torch.cat((logits,fine[None])),torch.cat((offset,shift[None])))

    @torch.no_grad()
    def teacher(self, image, labels):
        # The teacher is always the untouched 32-layer generative model, not the student.
        with disable(self.adapters):
            batch = self.model.inputs([image]*len(labels),labels,pixels=math.prod(DETAIL))
            return self.model.generate(batch)[0]

    def backward(self,image,labels,boxes,scale,teacher=None):
        with shared_vision(self.model.core):
            logits,offset = outputs(self,image,labels,train_backbone=True)
        loss = region_loss(logits,offset,boxes,(24,42))
        taught = 0
        if teacher is not None:
            extra,taught = correction(logits,offset,boxes,teacher)
            loss = loss + .2*extra
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        (scale*loss).backward()
        return loss.item(),taught

    def step(self):
        norm = nn.utils.clip_grad_norm_([*self.params.values(),*self.heads.values()],1.,
                                        error_if_nonfinite=True)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return norm.item()

    def snapshot(self):
        return dict(weights={k:v.detach() for k,v in {**self.params,**self.heads}.items()},
                    optimizer=self.opt.state_dict())

    @torch.no_grad()
    def restore(self,snapshot):
        expected = {**self.params,**self.heads}
        if expected.keys()!=snapshot["weights"].keys():
            raise ValueError("Incompatible adapter targets")
        for key,param in expected.items():
            param.copy_(snapshot["weights"][key])
        self.opt.load_state_dict(snapshot["optimizer"])


def correction(logits,offset,boxes,teacher):
    """Point supervision only on student misses where generation is inside the training box."""
    truth = boxes.new_tensor([p if p is not None else [-1,-1] for p in teacher])
    def hit(xy):
        return ((xy>=boxes[:,:2]) & (xy<boxes[:,2:])).all(-1)
    mask = hit(truth) & ~hit(fused(logits.detach(),offset.detach()))
    count = int(mask.sum())
    if not count:
        return logits.new_zeros(()),0
    target = truth[mask]*truth.new_tensor([42,24])
    cell = target.floor().long()
    index = (cell[:,1]*42+cell[:,0]).expand(len(logits),-1)
    predicted = offset[:,mask].gather(2,index[...,None,None].expand(-1,-1,1,2)).squeeze(2)
    nll = F.cross_entropy(logits[:,mask].transpose(1,2),index)
    return nll+(predicted-(target-cell)).square().sum(-1).mean(),count
