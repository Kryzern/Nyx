"""Read a screen ahead of time as cached tiles, then answer each click with only the words.

Every view (the whole screen, plus overlapping close-up tiles) keeps its own causal prefix state.
A new instruction runs one short batched suffix over all views. A changed screen re-reads only the
tiles whose pixels changed. Proposals only: nothing here sends input.
"""
from contextlib import ExitStack
import math

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from fast_view import Prompt, patches, resize, upload
from innerzoom import DETAIL, GRID, distributions, ranked_cells
from zoom_prefix import PrefixKV
from zoom_runtime import VisionCache


def spans(length,tile,overlap):
    """Evenly spread tile starts that cover an axis with at least the requested overlap."""
    if length<=tile:
        return [0]
    n = math.ceil((length-tile)/(tile-overlap))+1
    return [round(i*(length-tile)/(n-1)) for i in range(n)]


def layout(size,tile,overlap=64):
    """Whole-screen view first, then tiles in source pixels."""
    w,h = size
    rects = [(0,0,w,h)]
    if w>tile[0] or h>tile[1]:
        rects += [(x,y,x+tile[0],y+tile[1]) for y in spans(h,tile[1],overlap)
                  for x in spans(w,tile[0],overlap)]
    return rects


class TilePointer:
    def __init__(self,net,tile=DETAIL,overlap=64):
        self.net = net
        self.tile,self.overlap = tile,overlap
        core = net.model.core
        from PIL import Image
        data = net.readout.inputs([Image.new("RGB",DETAIL)],["x"])
        self.vision = VisionCache(core.visual,data["image_grid_thw"])
        self.prompt = Prompt(net.readout,data)
        ids = data["input_ids"]
        if self.prompt.ids(self.question("x"))!=ids[0].tolist():
            raise ValueError("Fast tokenization does not match the training prompt")
        image = (ids[0]==net.model.net.config.image_token_id).nonzero().flatten()
        self.first,self.last = int(image[0]),int(image[-1])+1
        self.cut = self.last//64*64
        self.head = ids[:,:self.cut]
        self.tail = ids[0,self.cut:self.last].tolist()
        pos = core.compute_3d_position_ids(ids,None,image_grid_thw=data["image_grid_thw"],
                                           attention_mask=data["attention_mask"],
                                           mm_token_type_ids=data["mm_token_type_ids"])
        more = torch.arange(1,257,device=ids.device)
        pos = torch.cat((pos,pos[...,-1:]+more),-1)
        self.rotation = core.language_model.rotary_emb(torch.zeros(1,1,1,device="cuda",dtype=torch.bfloat16),pos)
        self.offsets = [-len(net.readout.suffix)-1,-len(net.readout.suffix),-11,-2,-1]
        self.screen = None
        self.rects = []

    @staticmethod
    def question(label):
        import json
        return ("Locate this GUI element: "+json.dumps(label)+
                ". Output only its center as [x, y], integers normalized to 0-1000.")

    def _prefix(self,embeds):
        cache = PrefixKV()
        cache.conv_states = [None]*self.net.depth
        cache.recurrent_states = [None]*self.net.depth
        cache.has_previous_state = False
        x = self.net.model.core.language_model.embed_tokens(self.head.expand(len(embeds),-1)).clone()
        x[:,self.first:] = embeds[:,:self.cut-self.first]
        rotation = tuple(t[:,:self.cut] for t in self.rotation)
        taps = []
        for depth,block in enumerate(self.net.model.layers[:self.net.depth],1):
            x = block(x,position_embeddings=rotation,attention_mask=None,past_key_values=cache)
            if depth%4==0:
                taps.append(x[:,self.first:].clone())
        kernel = self.net.model.layers[0].linear_attn.conv_kernel_size-1
        conv = [c if c is None else c[:,:,-kernel:].clone() for c in cache.conv_states]
        return dict(kv=cache.kv,conv=conv,state=cache.recurrent_states,taps=taps,
                    rest=embeds[:,self.cut-self.first:])

    def _store(self,slots,new):
        if self.state is None:
            self.state = new
            return
        idx = torch.tensor(slots,device="cuda")
        def put(old,value):
            if old is not None:
                old.index_copy_(0,idx,value.to(old.dtype))
        for layer,(k,v) in new["kv"].items():
            put(self.state["kv"][layer][0],k)
            put(self.state["kv"][layer][1],v)
        for name in ("conv","state","taps"):
            for old,value in zip(self.state[name],new[name],strict=True):
                put(old,value)
        put(self.state["rest"],new["rest"])

    @torch.no_grad()
    def look(self,image,batch=4):
        """Read a screen. Returns how many views had to be computed."""
        screen = image if torch.is_tensor(image) else upload(image)
        size = (screen.size(2),screen.size(1))
        rects = layout(size,self.tile,self.overlap)
        if self.screen is None or rects!=self.rects or self.screen.shape!=screen.shape:
            stale = list(range(len(rects)))
            self.state = None
        else:
            changed = (self.screen!=screen).any(0)
            stale = [i for i,(l,t,r,b) in enumerate(rects) if changed[t:b,l:r].any()]
        self.screen = None
        full = self.state is None
        parts = []
        for i in range(0,len(stale),batch):
            slots = stale[i:i+batch]
            views = torch.stack([resize(screen,DETAIL,rects[s]) for s in slots])
            pixels = patches(views).chunk(len(slots))
            embeds = torch.stack([self.vision.encode(self.vision.visual.patch_embed(p)) for p in pixels])
            new = self._prefix(embeds)
            if full:
                parts.append(new)
            else:
                self._store(slots,new)
        if full:
            self.state = self._merge(parts)
        self.rects,self.screen = rects,screen
        return len(stale)

    @staticmethod
    def _merge(parts):
        """Join the views. Takes `parts` apart as it goes, so a large screen is never held twice."""
        cat = lambda items:None if items[0] is None else torch.cat(items)
        out = dict(kv={},rest=torch.cat([p.pop("rest") for p in parts]))
        for k in list(parts[0]["kv"]):
            some = [p["kv"].pop(k) for p in parts]
            out["kv"][k] = tuple(torch.cat([v[j] for v in some]) for j in (0,1))
            del some
        for n in ("conv","state","taps"):
            some,out[n] = [list(p.pop(n)) for p in parts],[]
            for _ in range(len(some[0])):
                out[n].append(cat([v.pop(0) for v in some]))
        return out

    def _linear(self,block,x,layer,rotation,pick):
        """Resume the convolution history and the DeltaNet state for a multi-token suffix."""
        module = block.linear_attn
        if module.causal_conv1d_fn is not None:
            raise RuntimeError("Requires the PyTorch causal convolution")
        past = pick(self.state["conv"][layer])
        chunk = module.chunk_gated_delta_rule
        def resume(*args,**kwargs):
            kwargs["initial_state"] = pick(self.state["state"][layer])
            return chunk(*args,**kwargs)
        with ExitStack() as hooks:
            hooks.enter_context(module.conv1d.register_forward_pre_hook(
                lambda mod,args:(torch.cat((past,args[0]),-1),)))
            hooks.enter_context(module.conv1d.register_forward_hook(
                lambda mod,args,out:out[:,:,past.size(2):]))
            hooks.callback(setattr,module,"chunk_gated_delta_rule",chunk)
            module.chunk_gated_delta_rule = resume
            return block(x,position_embeddings=rotation,attention_mask=None)

    @torch.no_grad()
    def ask(self,label,views=None,k=8):
        """Ranked [x, y, confidence] cells per requested view, in view-local 0..1 coordinates."""
        if not label.strip() or "<|" in label or len(label)>256:
            raise ValueError("Expected a short plain-text label")
        ids = self.prompt.ids(self.question(label))
        if ids[self.first:self.last]!=self.prompt.head[self.first:self.last]:
            raise ValueError("Unexpected image span")
        total = len(ids)
        words = torch.tensor([ids[self.cut:]],device="cuda")
        if views is None:
            pick,count = (lambda t:t),len(self.rects)
        else:
            idx = torch.tensor(views,device="cuda")
            pick,count = (lambda t:t.index_select(0,idx)),len(views)
        rotation = tuple(t[:,self.cut:total] for t in self.rotation)
        order = torch.arange(total,device="cuda")
        mask = (order[None,:]<=order[self.cut:,None])[None,None]
        at = torch.tensor([total-self.cut+o for o in self.offsets],device="cuda")
        cells = self.last-self.cut
        x = self.net.model.core.language_model.embed_tokens(words).expand(count,-1,-1).clone()
        x[:,:cells] = pick(self.state["rest"])
        maps,states = [],[]
        for layer,block in enumerate(self.net.model.layers[:self.net.depth]):
            if (layer+1)%4:
                x = self._linear(block,x,layer,rotation,pick)
                continue
            old = tuple(pick(t) for t in self.state["kv"][layer])
            past = PrefixKV()
            past.kv[layer] = old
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
        prob,delta = distributions(self.net,torch.cat(maps,1).half(),torch.stack(states))
        out = ranked_cells(prob,delta,k)
        if not torch.isfinite(out).all():
            raise FloatingPointError("Invalid pointer prediction")
        return out.tolist()

    def to_screen(self,view,point):
        l,t,r,b = self.rects[view]
        w,h = self.rects[0][2:]
        return [(l+point[0]*(r-l))/w,(t+point[1]*(b-t))/h]
