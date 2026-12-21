"""Tiles that share information: trainable question-side modules over a frozen screen memory.

The cached image prefix never changes, so training only backpropagates through the short question
suffix. At every full-attention layer the question words of each view may exchange a small residual
with the same question in all other views. All new outputs start at zero: step 0 is the old pointer.
"""
from contextlib import ExitStack, contextmanager

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from innerzoom import GRID, ranked_cells
from region_train import region_loss
from tile_pointer import TilePointer
from zoom_prefix import PrefixKV


WIDTH = 256
RANK = 16


class Exchange(nn.Module):
    """Question tokens attend to the question tokens of every view of the same screen."""
    def __init__(self,hidden=2560,width=WIDTH,heads=8):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(hidden)
        self.down = nn.Linear(hidden,width)
        self.place = nn.Sequential(nn.Linear(6,width),nn.GELU(),nn.Linear(width,width))
        self.qkv = nn.Linear(width,3*width,bias=False)
        self.mix = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),
                                 nn.Linear(2*width,width))
        self.up = nn.Linear(width,hidden)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self,x,geometry,alone=False):
        views,words,_ = x.shape
        h = self.down(self.norm(x.float()))+self.place(geometry)[:,None]
        q,k,v = (t.reshape(views,words,self.heads,-1) for t in self.qkv(h).chunk(3,-1))
        if alone:      # The matched control: same parameters, but each view sees only itself.
            q,k,v = (t.transpose(1,2) for t in (q,k,v))
        else:
            q,k,v = (t.flatten(0,1).transpose(0,1)[None] for t in (q,k,v))
        out = F.scaled_dot_product_attention(q,k,v)
        out = (out.transpose(1,2) if alone else out[0].transpose(0,1)).reshape(views,words,-1)
        h = h+out
        return self.up(h+self.mix(h)).to(x.dtype)


class Low(nn.Module):
    """Question-only low-rank branch. The image prefix is computed without it."""
    def __init__(self,base,rank=RANK):
        super().__init__()
        self.a = nn.Parameter(torch.randn(rank,base.in_features)/rank**.5/base.in_features**.5)
        self.b = nn.Parameter(torch.zeros(base.out_features,rank))

    def forward(self,x):
        return F.linear(F.linear(x,self.a.to(x.dtype)),self.b.to(x.dtype))*2


class Shared(nn.Module):
    """Everything trainable, separate from the frozen backbone."""
    def __init__(self,net):
        super().__init__()
        self.exchange = nn.ModuleList(Exchange() for _ in range(net.depth//4))
        self.low = nn.ModuleDict()
        for i,block in enumerate(net.model.layers[:net.depth]):
            names = (["self_attn.q_proj","self_attn.o_proj"] if (i+1)%4==0
                     else ["linear_attn.out_proj"])+["mlp.down_proj"]
            for name in names:
                self.low[f"{i}-{name.replace('.','-')}"] = Low(block.get_submodule(name))
        # One score per view: is the target visible here? Read from the last question word.
        self.where = nn.Sequential(nn.LayerNorm(2560),nn.Linear(2560,128),nn.GELU(),nn.Linear(128,1))
        nn.init.zeros_(self.where[-1].weight)
        nn.init.zeros_(self.where[-1].bias)
        self.peak = nn.Parameter(torch.tensor(1.))


def geometry(rects,device="cuda"):
    r = torch.tensor(rects,dtype=torch.float32,device=device)
    w,h = r[0,2],r[0,3]
    size = torch.stack(((r[:,2]-r[:,0])/w,(r[:,3]-r[:,1])/h),1)
    first = torch.zeros(len(r),1,device=device)
    first[0] = 1
    middle = torch.stack(((r[:,0]+r[:,2])/2/w,(r[:,1]+r[:,3])/2/h),1)
    return torch.cat((middle,size,first,torch.full_like(first,len(r)/16)),1)


def trim(net):
    """Drop what a pointer never runs: decoder layers past the exit and the text output matrix."""
    model = net.model
    model.core.language_model.layers = model.core.language_model.layers[:net.depth]
    model.layers = model.core.language_model.layers
    model.net.lm_head = nn.Identity()
    torch.cuda.empty_cache()
    return net


class SharePointer(TilePointer):
    def __init__(self,net,alone=False,**kwargs):
        super().__init__(net,**kwargs)
        self.alone = alone
        self.new = Shared(net).cuda().float()

    @contextmanager
    def _branches(self):
        """Attach the low-rank branches for the question pass only."""
        with ExitStack() as hooks:
            for key,low in self.new.low.items():
                i,name = key.split("-",1)
                part,proj = name.split("-")
                module = getattr(getattr(self.net.model.layers[int(i)],part),proj)
                hooks.enter_context(module.register_forward_hook(
                    lambda mod,args,out,low=low:out+low(args[0])))
            yield

    def logits(self,label,views=None):
        """Per-head cell logits and offsets for each view, plus one visibility score per view."""
        if not label.strip() or "<|" in label or len(label)>256:
            raise ValueError("Expected a short plain-text label")
        ids = self.prompt.ids(self.question(label))
        total = len(ids)
        words = torch.tensor([ids[self.cut:]],device="cuda")
        if views is None:
            pick,rects = (lambda t:t),self.rects
        else:
            idx = torch.tensor(views,device="cuda")
            pick,rects = (lambda t:t.index_select(0,idx)),[self.rects[v] for v in views]
            if views[0]!=0:
                raise ValueError("Keep the whole-screen view first")
        count = len(rects)
        place = geometry(rects)
        rotation = tuple(t[:,self.cut:total] for t in self.rotation)
        order = torch.arange(total,device="cuda")
        mask = (order[None,:]<=order[self.cut:,None])[None,None]
        at = torch.tensor([total-self.cut+o for o in self.offsets],device="cuda")
        cells = self.last-self.cut
        with torch.no_grad():
            x = self.net.model.core.language_model.embed_tokens(words).expand(count,-1,-1).clone()
            x[:,:cells] = pick(self.state["rest"])
        maps,states = [],[]
        with self._branches():
            for layer,block in enumerate(self.net.model.layers[:self.net.depth]):
                if (layer+1)%4:
                    x = self._linear(block,x,layer,rotation,pick)
                    continue
                past = PrefixKV()
                old = past.kv[layer] = tuple(pick(t) for t in self.state["kv"][layer])
                qk = []
                attn = block.self_attn
                with ExitStack() as hooks:
                    for norm in (attn.q_norm,attn.k_norm):
                        hooks.enter_context(norm.register_forward_hook(
                            lambda mod,args,out:qk.append(out.transpose(1,2))))
                    x = block(x,position_embeddings=rotation,attention_mask=mask,past_key_values=past)
                q,key = apply_rotary_pos_emb(*qk,*rotation)
                key = torch.cat((old[0][:,:,self.first:],key[:,:,:cells]),2)
                q = q.index_select(2,at).reshape(count,key.size(1),-1,key.size(-1))
                maps.append(((q@key.transpose(-2,-1))*attn.scaling).reshape(count,-1,*GRID))
                states.append(torch.cat((pick(self.state["taps"][len(states)]),x[:,:cells],
                                         x.index_select(1,at[3:4])),1))
                # Words only: the trailing image cells are part of the fixed screen memory.
                asked = x[:,cells:]
                asked = asked+self.new.exchange[layer//4](asked,place,self.alone)
                x = torch.cat((x[:,:cells],asked),1)
        logits,offset = self.net.probes(torch.stack([states[i] for i in self.net.layers]))
        fine,shift = self.net.spatial(torch.cat(maps,1).float())
        logits = torch.cat((logits,fine[None]))
        offset = torch.cat((offset,shift[None]))
        peak = logits.softmax(-1).mean(0).amax(-1).clamp_min(1e-6).log()
        seen = self.new.where(x[:,-1].float())[:,0]+self.new.peak*peak
        return logits,offset,seen

    def loss(self,label,box,views=None):
        """Which views show the target, and where inside each of those."""
        logits,offset,seen = self.logits(label,views)
        rects = self.rects if views is None else [self.rects[v] for v in views]
        w,h = self.rects[0][2:]
        good,local = [],[]
        for i,(l,t,r,b) in enumerate(rects):
            a = (box[0]*w-l)/(r-l),(box[1]*h-t)/(b-t),(box[2]*w-l)/(r-l),(box[3]*h-t)/(b-t)
            clip = tuple(min(1.,max(0.,v)) for v in a)
            area = (a[2]-a[0])*(a[3]-a[1])
            # Count a view only if it shows most of the target.
            if (clip[2]-clip[0])*(clip[3]-clip[1])>=.6*area:
                good.append(i)
                local.append(clip)
        idx = torch.tensor(good,device="cuda")
        place = region_loss(logits[:,idx],offset[:,idx],torch.tensor(local,device="cuda"),GRID)
        # Prefer close-ups that show the target. The overview answers small screens and huge targets.
        close = [i for i in good if i] or [0]
        truth = torch.zeros(len(rects),device="cuda")
        truth[close] = 1/len(close)
        view = -(truth*seen.log_softmax(-1)).sum()
        return place+view,place.detach(),view.detach()

    @torch.no_grad()
    def locate(self,label,views=None,k=4):
        logits,offset,seen = self.logits(label,views)
        prob = logits.softmax(-1)
        delta = (prob[...,None]*offset).sum(0)/prob.sum(0)[...,None].clamp_min(1e-8)
        points = ranked_cells(prob.mean(0),delta,k).tolist()
        order = list(range(len(points))) if views is None else views
        best = int(seen.argmax())
        return dict(xy=self.to_screen(order[best],points[best][0]),view=order[best],
                    seen=seen.tolist(),points=points)
