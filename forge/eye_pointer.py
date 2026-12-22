"""Train how close-ups are read, not only how the question is asked of them.

Low-rank branches run while a close-up's image tokens pass through the backbone. The first look keeps the
original weights, so cached tiles, their speed and stage one are untouched. Branches start at zero: step 0
is exactly the phase 9 pointer. Proposals only: nothing here sends input.
"""
from contextlib import ExitStack, contextmanager

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from fast_view import patches, resize, upload
from innerzoom import DETAIL, GRID
from share_pointer import Low, geometry
from zoom_pointer import ZoomPointer
from zoom_prefix import PrefixKV


def places(net):
    """Every layer's mixer output and both ends of its MLP; queries too where attention is full."""
    for i,block in enumerate(net.model.layers[:net.depth]):
        names = (["self_attn.q_proj","self_attn.o_proj"] if (i+1)%4==0 else ["linear_attn.out_proj"])
        for name in names+["mlp.up_proj","mlp.down_proj"]:
            yield f"{i}-{name.replace('.','-')}",block.get_submodule(name)


def flat(state):
    """The parts of a stored view that the branches can change, in a fixed order."""
    return [t for n in sorted(state["kv"]) for t in state["kv"][n]]+[t for n in ("conv","state","taps")
                                                                      for t in state[n] if t is not None]


class EyePointer(ZoomPointer):
    def __init__(self,net,rank=16,**kwargs):
        super().__init__(net,**kwargs)
        self.eyes = nn.ModuleDict({k:Low(m,rank) for k,m in places(net)}).cuda().float()
        self.spots = dict(places(net))
        self.again = []
        self.hold = 0                           # Layers whose activations are kept instead of recomputed

    @contextmanager
    def _seeing(self):
        with ExitStack() as hooks:
            for key,low in self.eyes.items():
                hooks.enter_context(self.spots[key].register_forward_hook(
                    lambda mod,args,out,low=low:out+low(args[0])))
            yield

    def _read(self,embeds):
        """`_prefix` with the branches on. Recomputes each layer on the way back, to save memory."""
        core = self.net.model.core.language_model
        x = core.embed_tokens(self.head.expand(len(embeds),-1)).clone()
        x[:,self.first:] = embeds[:,:self.cut-self.first]
        rotation = tuple(t[:,:self.cut] for t in self.rotation)
        kernel = self.net.model.layers[0].linear_attn.conv_kernel_size-1
        depth = self.net.depth
        def layer(i,x):
            cache = PrefixKV()
            cache.conv_states,cache.recurrent_states = [None]*depth,[None]*depth
            cache.has_previous_state = False
            with self._seeing():
                x = self.net.model.layers[i](x,position_embeddings=rotation,attention_mask=None,past_key_values=cache)
            if (i+1)%4==0:
                return (x,*cache.kv[i])
            return x,cache.conv_states[i][:,:,-kernel:].clone(),cache.recurrent_states[i]
        kv,conv,state,taps = {},[None]*depth,[None]*depth,[]
        for i in range(depth):
            if torch.is_grad_enabled() and i>=self.hold:
                x,a,b = checkpoint(layer,i,x,use_reentrant=False)
            else:
                x,a,b = layer(i,x)
            if (i+1)%4==0:
                kv[i] = a,b
                taps.append(x[:,self.first:].clone())
            else:
                conv[i],state[i] = a,b
        return dict(kv=kv,conv=conv,state=state,taps=taps,rest=embeds[:,self.cut-self.first:])

    @torch.no_grad()
    def glance(self,image):
        """Read only the whole-screen view: all that close-up questions need from the first look."""
        self.forget()
        self.screen = upload(image)
        rect = (0,0,self.screen.size(2),self.screen.size(1))
        pixels = patches(resize(self.screen,DETAIL,rect)[None])
        self.state = self._merge([self._prefix(self.vision.encode(self.vision.visual.patch_embed(pixels))[None])])
        self.rects = [rect]

    def many(self,labels,views):
        """`logits` for several questions at once. Every question needs the same number of views."""
        if any(not s.strip() or "<|" in s or len(s)>256 for s in labels):
            raise ValueError("Expected short plain-text labels")
        n,v = len(labels),len(views[0])
        if any(len(some)!=v or some[0]!=0 for some in views):
            raise ValueError("Expected equal view counts, whole screen first")
        ids = [self.prompt.ids(self.question(s))[self.cut:] for s in labels]
        w,cells = max(map(len,ids)),self.last-self.cut
        # Padding goes after the words, where nothing causal can see it.
        send = lambda t:t.pin_memory().to("cuda",non_blocking=True)
        words = send(torch.tensor([i+[i[-1]]*(w-len(i)) for i in ids]))
        ends = torch.tensor([len(i) for i in ids]).repeat_interleave(v)
        at = send(ends[:,None]+torch.tensor(self.offsets))
        real = send(torch.tensor([[j<len(i) for j in range(cells,w)] for i in ids]))
        flat_views = send(torch.tensor([x for some in views for x in some]))
        place = send(torch.stack([geometry([self.rects[x] for x in some],"cpu") for some in views]))
        pick,row = (lambda t:t.index_select(0,flat_views)),torch.arange(n*v,device="cuda")
        rotation = tuple(t[:,self.cut:self.cut+w] for t in self.rotation)
        order = torch.arange(self.cut+w,device="cuda")
        mask = (order[None,:]<=order[self.cut:,None])[None,None]
        seen_words = real[:,None].expand(n,v,-1).reshape(n,1,1,-1)
        with torch.no_grad():
            x = self.net.model.core.language_model.embed_tokens(words)[:,None].expand(-1,v,-1,-1).flatten(0,1).clone()
            x[:,:cells] = pick(self.state["rest"])
        maps,states = [],[]
        with self._branches():
            for layer,block in enumerate(self.net.model.layers[:self.net.depth]):
                if (layer+1)%4:
                    x = self._linear(block,x,layer,rotation,pick)
                    continue
                past,qk,attn = PrefixKV(),[],block.self_attn
                old = past.kv[layer] = tuple(pick(t) for t in self.state["kv"][layer])
                with ExitStack() as hooks:
                    for norm in (attn.q_norm,attn.k_norm):
                        hooks.enter_context(norm.register_forward_hook(
                            lambda mod,args,out:qk.append(out.transpose(1,2))))
                    x = block(x,position_embeddings=rotation,attention_mask=mask,past_key_values=past)
                q,key = apply_rotary_pos_emb(*qk,*rotation)
                key = torch.cat((old[0][:,:,self.first:],key[:,:,:cells]),2)
                q = q[row[:,None],:,at].transpose(1,2).reshape(n*v,key.size(1),-1,key.size(-1))
                maps.append(((q@key.transpose(-2,-1))*attn.scaling).reshape(n*v,-1,*GRID))
                states.append(torch.cat((pick(self.state["taps"][len(states)]),x[:,:cells],x[row,at[:,3]][:,None]),1))
                part = self.new.exchange[layer//4]
                asked = x[:,cells:]
                h = part.down(part.norm(asked.float())).unflatten(0,(n,v))+part.place(place)[:,:,None]
                qkv = (t.reshape(n,v*h.size(2),part.heads,-1).transpose(1,2) for t in part.qkv(h).chunk(3,-1))
                h = h+F.scaled_dot_product_attention(*qkv,attn_mask=seen_words).transpose(1,2).reshape(h.shape)
                x = torch.cat((x[:,:cells],asked+part.up(h+part.mix(h)).to(x.dtype).flatten(0,1)),1)
        logits,offset = self.net.probes(torch.stack([states[i] for i in self.net.layers]))
        fine,shift = self.net.spatial(torch.cat(maps,1).float())
        logits,offset = torch.cat((logits,fine[None])),torch.cat((offset,shift[None]))
        peak = logits.softmax(-1).mean(0).amax(-1).clamp_min(1e-6).log()
        seen = self.new.where(x[row,at[:,4]].float())[:,0]+self.new.peak*peak
        return [(logits[:,i:i+v],offset[:,i:i+v],seen[i:i+v]) for i in range(0,n*v,v)]

    def zoom(self,rects,batch=4,keep=True,learn=False,again=1):
        """As in phase 9. With learn=True, call `backward_eyes` after the question losses: it re-reads `again` at once."""
        self.forget()
        tiles,where = self.state,self.rects
        with torch.no_grad():
            pick = lambda t:None if t is None else t[:1].clone()
            overview = dict(kv={n:tuple(pick(t) for t in v) for n,v in tiles["kv"].items()},rest=pick(tiles["rest"]),
                            **{n:[pick(t) for t in tiles[n]] for n in ("conv","state","taps")})
            if keep:
                self.saved = tiles,where
            else:
                self.state = None
            del tiles
            parts,self.again = [overview],[]
            for i in range(0,len(rects),batch):
                some = rects[i:i+batch]
                views = torch.stack([resize(self.screen,DETAIL,r) for r in some])
                embeds = torch.stack([self.vision.encode(self.vision.visual.patch_embed(p))
                                      for p in patches(views).chunk(len(some))])
                parts.append(self._read(embeds))
                if learn:
                    self.again += embeds.split(again)
            self.state = self._merge(parts)
        if learn:
            # The questions leave their gradients on the stored close-ups.
            for t in flat(self.state):
                t.requires_grad_(True)
        self.rects = [where[0],*rects]
        if not keep:
            self.screen = None
        return list(range(1,len(self.rects)))

    def backward_eyes(self):
        """Read each close-up again with gradients on and pass back what the questions left there.

        Reading twice costs one extra pass, and never holds the questions and the close-ups at once.
        """
        grads,at = [t.grad for t in flat(self.state)],1
        self.state = None
        for embeds in self.again:
            out = flat(self._read(embeds))
            use = [(t,g[at:at+len(embeds)]) for t,g in zip(out,grads,strict=True)
                   if g is not None and t.requires_grad]  # Layer 0 sees the image before any branch.
            torch.autograd.backward([t for t,_ in use],[g for _,g in use])
            at += len(embeds)
            del out,use
        self.again = []
