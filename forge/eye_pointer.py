"""Train how close-ups are read, not only how the question is asked of them.

Low-rank branches run while a close-up's image tokens pass through the backbone. The first look keeps the
original weights, so cached tiles, their speed and stage one are untouched. Branches start at zero: step 0
is exactly the phase 9 pointer. Proposals only: nothing here sends input.
"""
from contextlib import ExitStack, contextmanager

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from fast_view import patches, resize
from innerzoom import DETAIL
from share_pointer import Low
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
            if torch.is_grad_enabled():
                x,a,b = checkpoint(layer,i,x,use_reentrant=False)
            else:
                x,a,b = layer(i,x)
            if (i+1)%4==0:
                kv[i] = a,b
                taps.append(x[:,self.first:].clone())
            else:
                conv[i],state[i] = a,b
        return dict(kv=kv,conv=conv,state=state,taps=taps,rest=embeds[:,self.cut-self.first:])

    def zoom(self,rects,batch=4,keep=True,learn=False):
        """As in phase 9. With learn=True, call `backward_eyes` after the question losses."""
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
                    self.again.append(embeds)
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
