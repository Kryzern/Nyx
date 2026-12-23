"""Train far more of the 4B: larger low-rank branches on every main projection, for both looks.

Phase 10 and 11 changed how close-ups are read with rank-16 branches on part of each layer. Here close-ups get
rank-64 branches on all of them, and the first look (overview and tiles) gets its own set. Every new branch starts
at zero, so step 0 is the pointer it was built from. Proposals only: nothing here sends input.
"""
from contextlib import ExitStack, contextmanager

import torch
from torch import nn

from eye_pointer import flat
from fast_view import patches, resize, upload
from innerzoom import DETAIL
from late_pointer import LatePointer
from share_pointer import Low
from tile_pointer import layout


def projections(net):
    for i,block in enumerate(net.model.layers[:net.depth]):
        names = ([f"self_attn.{n}_proj" for n in "qkvo"] if (i+1)%4==0
                 else ["linear_attn.in_proj_qkv","linear_attn.in_proj_z","linear_attn.out_proj"])
        for name in names+["mlp.gate_proj","mlp.up_proj","mlp.down_proj"]:
            yield f"{i}-{name.replace('.','-')}",block.get_submodule(name)


class DeepPointer(LatePointer):
    first_look = False                          # Which set of branches `_read` uses

    def deepen(self,close=64,first=32):
        where = dict(projections(self.net))
        self.where_all = where
        self.deep = nn.ModuleDict({k:Low(m,close) for k,m in where.items()}).cuda().float()
        # first=0 leaves the first look exactly as it was, so its saved proposals stay valid
        self.wide = nn.ModuleDict({k:Low(m,first) for k,m in where.items()} if first else {}).cuda().float()
        return self

    @contextmanager
    def _seeing(self):
        sets = [(self.wide,self.where_all)] if self.first_look else [(self.eyes,self.spots),(self.deep,self.where_all)]
        with ExitStack() as hooks:
            for branches,where in sets:
                for key,low in branches.items():
                    hooks.enter_context(where[key].register_forward_hook(
                        lambda mod,args,out,low=low:out+low(args[0])))
            yield

    @contextmanager
    def _first(self):
        self.first_look = True
        try:
            yield
        finally:
            self.first_look = False

    @torch.no_grad()
    def _prefix(self,embeds):
        """Everything the first look reads: the overview and the tiles."""
        with self._first():
            return self._read(embeds)

    @torch.no_grad()
    def study(self,image):
        """`look` for training: one tile at a time, keeping what each needs to be read again with gradients."""
        self.forget()
        self.state,self.screen = None,upload(image)
        self.rects = layout((self.screen.size(2),self.screen.size(1)),self.tile,self.overlap)
        self.tiles,parts = [],[]
        for r in self.rects:
            pixels = patches(resize(self.screen,DETAIL,r)[None])
            self.tiles.append(self.vision.encode(self.vision.visual.patch_embed(pixels))[None])
            parts.append(self._prefix(self.tiles[-1]))
        self.state = self._merge(parts)

    def listen(self,on=True):
        """Let first-look questions leave their gradients on the stored tiles."""
        for t in flat(self.state):
            t.requires_grad_(on)

    def backward_tiles(self,used):
        """Read the tiles that were asked about again, with gradients. The overview stays for the close-ups."""
        stored = flat(self.state)
        grads = [t.grad for t in stored]
        for t in stored:
            t.grad = None
            t.requires_grad_(False)
        with self._first():
            for i in sorted(used):
                out = flat(self._read(self.tiles[i]))
                use = [(t,g[i:i+1]) for t,g in zip(out,grads,strict=True) if g is not None and t.requires_grad]
                torch.autograd.backward([t for t,_ in use],[g for _,g in use])
                del out,use
        self.tiles = []
