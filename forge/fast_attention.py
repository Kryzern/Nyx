"""Shared key/value heads without the slow path.

With `enable_gqa=True`, PyTorch 2.10 on Windows has no kernel for this model's 256-wide heads and falls back to
full-precision math attention. Repeating the key/value heads first lets the memory-efficient kernel run.
"""
import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import repeat_kv


def paired(module,query,key,value,attention_mask,dropout=0.,scaling=None,is_causal=None,**kwargs):
    n = module.num_key_value_groups
    causal = module.is_causal if is_causal is None else is_causal
    out = torch.nn.functional.scaled_dot_product_attention(
        query,repeat_kv(key,n),repeat_kv(value,n),attn_mask=attention_mask,dropout_p=dropout,scale=scaling,
        is_causal=bool(causal and attention_mask is None and query.size(2)>1))
    return out.transpose(1,2).contiguous(),None


AttentionInterface.register("nyx_paired",paired)


class Words(torch.nn.Module):
    """The 1.2 GiB word table on the CPU. Each question only looks up a few dozen rows."""
    def __init__(self,table):
        super().__init__()
        self.rows = table.weight.detach().cpu()      # Not a buffer, so moving the model leaves it here

    def forward(self,ids):
        return torch.nn.functional.embedding(ids.cpu(),self.rows).to("cuda",non_blocking=True)


def quick(net,on=True):
    """Switch a loaded engine's language layers to the fast path, or back.

    The linear-attention kernel shares key heads itself, so the library need not copy them first.
    """
    net.model.core.language_model.config._attn_implementation = "nyx_paired" if on else "sdpa"
    core = net.model.core.language_model
    if on and not isinstance(core.embed_tokens,Words):
        core.embed_tokens = Words(core.embed_tokens)
        torch.cuda.empty_cache()
    for block in net.model.layers:
        mixer = getattr(block,"linear_attn",None)
        if mixer is not None:
            if not hasattr(mixer,"own_k_heads"):
                mixer.own_k_heads = mixer.num_k_heads
            mixer.num_k_heads = mixer.num_v_heads if on else mixer.own_k_heads   # Only gates the copy
    return net
