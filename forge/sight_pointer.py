"""Train how close-ups are seen: low-rank branches inside the image encoder, which every earlier phase left frozen.

Only close-ups use them, so the first look and its saved proposals cannot change. Branches start at zero.
"""
from contextlib import ExitStack, contextmanager

import torch
from torch import nn

from eye_pointer import flat
from deep_pointer import DeepPointer
from share_pointer import Low


def layers(visual):
    for i,block in enumerate(visual.blocks):
        for name in ("attn.qkv","attn.proj","mlp.linear_fc1","mlp.linear_fc2"):
            yield f"{i}-{name.replace('.','-')}",block.get_submodule(name)
    for name in ("linear_fc1","linear_fc2"):
        yield f"merger-{name}",visual.merger.get_submodule(name)


class SightPointer(DeepPointer):
    def open(self,rank=32):
        self.glass = dict(layers(self.vision.visual))
        self.sight = nn.ModuleDict({k:Low(m,rank) for k,m in self.glass.items()}).cuda().float()
        return self

    @contextmanager
    def _looking(self):
        with ExitStack() as hooks:
            for key,low in self.sight.items():
                hooks.enter_context(self.glass[key].register_forward_hook(
                    lambda mod,args,out,low=low:out+low(args[0])))
            yield

    def zoom(self,*args,**kwargs):
        """As before, but seen through the new branches; keeps each close-up's patches to see it again."""
        self.patches,encode = [],self.vision.encode
        def keep(x):
            if kwargs.get("learn"):
                self.patches.append(x)
            return encode(x)
        self.vision.encode = keep
        try:
            with self._looking():
                return super().zoom(*args,**kwargs)
        finally:
            del self.vision.encode

    def backward_eyes(self):
        """Questions left gradients on the stored close-ups: pass them through the reader, then the encoder."""
        grads,at = [t.grad for t in flat(self.state)],1
        self.state = None
        for embeds,x in zip(self.again,self.patches,strict=True):
            embeds = embeds.detach().requires_grad_(True)
            out = flat(self._read(embeds))
            use = [(t,g[at:at+1]) for t,g in zip(out,grads,strict=True) if g is not None and t.requires_grad]
            torch.autograd.backward([t for t,_ in use],[g for _,g in use])
            del out,use
            if any(q.requires_grad for q in self.sight.parameters()):
                with self._looking():
                    self.vision.encode(x)[None].backward(embeds.grad)
            at += 1
        self.again,self.patches = [],[]
