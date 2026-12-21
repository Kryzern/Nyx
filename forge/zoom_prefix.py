"""Single-image causal prefix cache for new instructions on a pixel-identical view."""
from contextlib import ExitStack

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from innerzoom import DETAIL, distributions, ranked_cells
from region_data import digest
from zoom_runtime import FixedPointer


class PrefixKV:
    """Read-only attention history during suffix evaluation; never append a previous query."""
    def __init__(self):
        self.kv = {}

    def update(self,k,v,layer,*args,**kwargs):
        if layer not in self.kv:
            self.kv[layer] = k,v
            return k,v
        old_k,old_v = self.kv[layer]
        return torch.cat((old_k,k),2),torch.cat((old_v,v),2)


class PrefixPointer(FixedPointer):
    """Cache only complete 64-token chunks. Retain the trailing image cells in the suffix."""
    def __init__(self,net,view,label):
        super().__init__(net,view,label)
        self.cut = self.last//64*64
        self.key = None
        self.hits = 0
        self.rotation = net.model.core.language_model.rotary_emb(self.embeds,self.position)
        self.tail_rot = tuple(t[:,self.cut:] for t in self.rotation)
        index = torch.arange(self.capacity,device=self.ids.device)
        self.mask = (index[None,:]<=index[self.cut:,None])[None,None]

    def build(self):
        self.cache = PrefixKV()
        self.cache.conv_states = [None]*self.net.depth
        self.cache.recurrent_states = [None]*self.net.depth
        self.cache.has_previous_state = False
        self.taps = []
        x = self.net.model.core.language_model.embed_tokens(self.ids[:,:self.cut])
        x[:,self.first:].copy_(self.embeds[:self.cut-self.first])
        rotation = tuple(t[:,:self.cut] for t in self.rotation)
        for depth,block in enumerate(self.net.model.layers[:self.net.depth],1):
            x = block(x,position_embeddings=rotation,attention_mask=None,past_key_values=self.cache)
            if depth%4==0:
                self.taps.append(x[:,self.first:].clone())

    def linear(self,block,x,layer):
        """Resume both the convolution history and the DeltaNet state for a multi-token tail."""
        module = block.linear_attn
        if module.causal_conv1d_fn is not None:
            raise RuntimeError("This prefix implementation requires the PyTorch causal convolution")
        past = self.cache.conv_states[layer][:,:,-(module.conv_kernel_size-1):]
        def prepend(mod,args):
            return (torch.cat((past,args[0]),-1),)
        def trim(mod,args,out):
            return out[:,:,past.size(2):]
        chunk = module.chunk_gated_delta_rule
        def resume(*args,**kwargs):
            kwargs["initial_state"] = self.cache.recurrent_states[layer]
            return chunk(*args,**kwargs)
        with ExitStack() as hooks:
            hooks.enter_context(module.conv1d.register_forward_pre_hook(prepend))
            hooks.enter_context(module.conv1d.register_forward_hook(trim))
            hooks.callback(setattr,module,"chunk_gated_delta_rule",chunk)
            module.chunk_gated_delta_rule = resume
            return block(x,position_embeddings=self.tail_rot,attention_mask=None)

    def suffix(self):
        x = self.net.model.core.language_model.embed_tokens(self.ids[:,self.cut:])
        x[:,:self.last-self.cut].copy_(self.embeds[self.cut-self.first:])
        maps,states = [],[]
        idx = self.index-self.cut
        for layer,block in enumerate(self.net.model.layers[:self.net.depth]):
            if (layer+1)%4:
                x = self.linear(block,x,layer)
                continue
            qk = []
            def record(mod,args,out):
                qk.append(out.transpose(1,2))
            attn = block.self_attn
            with ExitStack() as hooks:
                for norm in (attn.q_norm,attn.k_norm):
                    hooks.enter_context(norm.register_forward_hook(record))
                x = block(x,position_embeddings=self.tail_rot,attention_mask=self.mask,
                          past_key_values=self.cache)
            q,k = apply_rotary_pos_emb(*qk,*self.tail_rot)
            k = torch.cat((self.cache.kv[layer][0][:,:,self.first:],k[:,:,:self.last-self.cut]),2)
            q = q.index_select(2,idx).reshape(1,k.size(1),-1,k.size(-1))
            dot = (q@k.transpose(-2,-1))*attn.scaling
            maps.append(dot.reshape(1,-1,24,42))
            states.append(torch.cat((self.taps[len(states)],x[:,:self.last-self.cut],
                                     x.index_select(1,idx[3:4])),1))
        return ranked_cells(*distributions(self.net,torch.cat(maps,1).half(),torch.stack(states)))

    @torch.no_grad()
    def propose(self,view,label):
        if view.mode!="RGB" or view.size!=DETAIL or "<|" in label or not 0<len(label)<=256:
            raise ValueError("Invalid visual prefix input")
        data = self.net.readout.inputs([view],[label])
        ids = data["input_ids"]
        n = ids.size(1)
        if n>self.capacity or not torch.equal(ids[0,:self.last],self.prefix):
            return self.one(view,label)
        self.ids[:,:n].copy_(ids)
        self.ids[:,n:].zero_()
        self.index.copy_(self.offsets+n)
        key = digest(view.tobytes())
        if key!=self.key:
            self.key = None
            self.embeds.copy_(self.vision.features(view,data["pixel_values"],"global",True))
            self.build()
            self.key = key
        else:
            self.hits+=1
        point = self.suffix()[0,0].tolist()
        if not all(0<=v<=1 for v in point):
            raise ValueError("Invalid cached prediction")
        return point
