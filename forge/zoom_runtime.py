"""Single-worker, fixed-grid Phase 5 inference. No input events, model writes or disk cache."""
from collections import OrderedDict
from contextlib import ExitStack
import math

import torch
from torch import nn
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from innerzoom import DETAIL, GRID, distributions, predict, ranked_cells
from region_data import digest


class PackedLinear(nn.Module):
    """Benchmark actual scaled FP8 or INT8 GEMMs with runtime activation scaling."""
    def __init__(self,projection,kind):
        super().__init__()
        if projection.bias is not None or kind not in ("fp8","int8"):
            raise ValueError("Expected bias-free decoder MLP projection")
        self.fp8 = kind=="fp8"
        self.limit = 448 if self.fp8 else 127
        w = projection.weight.detach()
        self.register_buffer("scale",self.factor(w))
        self.register_buffer("packed",self.pack(w,self.scale))

    def factor(self,x):
        peak = x.abs().amax() if self.fp8 else x.abs().amax(-1,keepdim=True)
        return peak.float().clamp_min(1e-8)/self.limit

    def pack(self,x,scale):
        y = (x.float()/scale).clamp(-self.limit,self.limit)
        return y.to(torch.float8_e4m3fn) if self.fp8 else y.round().to(torch.int8)

    def forward(self,x):
        mat = x.flatten(0,-2)
        scale = self.factor(mat)
        q = self.pack(mat,scale)
        if self.fp8:
            y = torch._scaled_mm(q,self.packed.T,scale_a=scale,scale_b=self.scale,out_dtype=x.dtype)
        else:
            y = (torch._int_mm(q,self.packed.T)*scale*self.scale.T).to(x.dtype)
        return y.view(*x.shape[:-1],-1)


def configure(net,mode):
    for block in net.model.layers[:net.depth]:
        if mode in ("fp8","int8"):
            for attr in ("gate_proj","up_proj","down_proj"):
                setattr(block.mlp,attr,PackedLinear(getattr(block.mlp,attr),mode))
        elif mode=="compile":
            block.mlp = torch.compile(block.mlp,backend="inductor",fullgraph=True,dynamic=False)


class VisionCache:
    """Two view slots (global/crop). Reuse all features on exact hits, only patches otherwise."""
    def __init__(self,visual,grid):
        self.visual = visual
        self.pos = visual.fast_pos_embed_interpolate(grid)
        rot = visual.rot_pos_emb(grid)
        angles = torch.cat((rot,rot),dim=-1)
        self.rotary = (angles.cos(),angles.sin())
        # SDPA vision splits are static Python lengths, not data-dependent on the GPU.
        self.ends = torch.tensor([0,len(self.pos)],dtype=torch.int32)
        self.cache = OrderedDict()
        self.hits = self.misses = self.reused_patches = 0

    def encode(self,patches):
        x = patches+self.pos
        for block in self.visual.blocks:
            x = block(x,cu_seqlens=self.ends,position_embeddings=self.rotary)
        return self.visual.merger(x)

    def features(self,view,pixels,slot,cache):
        if not cache:
            return self.encode(self.visual.patch_embed(pixels))
        key = digest(view.tobytes())
        prev = self.cache.get(slot)
        if prev and prev[0]==key:
            self.hits += 1
            return prev[3]
        self.misses += 1
        if prev:
            idx = (pixels!=prev[1]).any(-1).nonzero().flatten()
            self.reused_patches += len(pixels)-len(idx)
            patches = prev[2].clone()
            if len(idx):
                patches.index_copy_(0,idx,self.visual.patch_embed(pixels.index_select(0,idx)))
        else:
            patches = self.visual.patch_embed(pixels)
        # A single changed patch can affect every ViT token via global attention.
        encoded = self.encode(patches)
        self.cache[slot] = (key,pixels,patches,encoded)
        if len(self.cache)>2:
            self.cache.popitem(last=False)
        return encoded


class FixedPointer:
    """One image, no left padding. Right padding is causally invisible to real prompt tokens."""
    capacity = 1152

    def __init__(self,net,view,label):
        self.net = net
        core = net.model.core
        data = net.readout.inputs([view],[label])
        self.vision = VisionCache(core.visual,data["image_grid_thw"])
        ids = data["input_ids"]
        idx = (ids[0]==net.model.net.config.image_token_id).nonzero().flatten()
        self.first = int(idx[0])
        self.last = self.first+math.prod(GRID)
        if idx.tolist()!=list(range(self.first,self.last)) or ids.size(1)>self.capacity:
            raise ValueError("Unsupported image layout or prompt")
        self.prefix = ids[0,:self.last].clone()
        pos = core.compute_3d_position_ids(ids,None,image_grid_thw=data["image_grid_thw"],
                                           attention_mask=data["attention_mask"],
                                           mm_token_type_ids=data["mm_token_type_ids"])
        tail = torch.arange(1,self.capacity-ids.size(1)+1,device=ids.device)
        self.position = torch.cat((pos,pos[...,-1:]+tail),-1)
        self.ids = torch.zeros((1,self.capacity),device=ids.device,dtype=ids.dtype)
        self.offsets = ids.new_tensor([-len(net.readout.suffix)-1,-len(net.readout.suffix),-11,-2,-1])
        self.index = self.offsets+ids.size(1)
        self.ids[:,:ids.size(1)].copy_(ids)
        self.embeds = self.vision.features(view,data["pixel_values"],"global",False)
        self.graph = None

    def decode(self):
        lm = self.net.model.core.language_model
        x = lm.embed_tokens(self.ids)
        x[:,self.first:self.last].copy_(self.embeds)
        rotation = lm.rotary_emb(x,self.position)
        states,maps = [],[]
        for depth,block in enumerate(self.net.model.layers[:self.net.depth],1):
            if depth%4:
                x = block(x,position_embeddings=rotation,attention_mask=None,use_cache=False)
                continue
            qk = []
            def save(module,args,out):
                qk.append(out.transpose(1,2))
            with ExitStack() as hooks:
                attn = block.self_attn
                for norm in (attn.q_norm,attn.k_norm):
                    hooks.enter_context(norm.register_forward_hook(save))
                x = block(x,position_embeddings=rotation,attention_mask=None,use_cache=False)
            q,k = apply_rotary_pos_emb(*qk,*rotation)
            q = q.index_select(2,self.index).reshape(1,k.size(1),-1,k.size(-1))
            dot = (q@k[:,:,self.first:self.last].transpose(-2,-1))*attn.scaling
            maps.append(dot.reshape(1,-1,*GRID))
            states.append(torch.cat((x[:,self.first:self.last],x.index_select(1,self.index[3:4])),1))
        dist = distributions(self.net,torch.cat(maps,1).half(),torch.stack(states))
        return ranked_cells(*dist)

    def capture(self):
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.decode()
        stream.synchronize()
        with torch.cuda.graph(self.graph,stream=stream):
            self.result = self.decode()

    @torch.no_grad()
    def one(self,view,label,cache=False,slot="global"):
        if view.size!=DETAIL or not label.strip() or "<|" in label or len(label)>256:
            raise ValueError("Expected fixed RGB view and short plain-text label")
        data = self.net.readout.inputs([view],[label])
        ids = data["input_ids"]
        n = ids.size(1)
        if n>self.capacity or not torch.equal(ids[0,:self.last],self.prefix):
            if self.graph is not None:
                raise ValueError("Incompatible input for captured shape")
            return predict(self.net,[view],[label])[0][0]
        self.ids[:,:n].copy_(ids)
        self.ids[:,n:].zero_()
        self.index.copy_(self.offsets+n)
        encoded = self.vision.features(view,data["pixel_values"],slot,cache)
        self.embeds.copy_(encoded)
        if self.graph is None:
            pred = self.decode()
        else:
            self.graph.replay()
            pred = self.result
        result = pred[0,0].tolist()
        if not all(0<=v<=1 for v in result):
            raise ValueError("Bad coordinates or confidence")
        return result
