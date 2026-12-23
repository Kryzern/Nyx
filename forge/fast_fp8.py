"""Block-scaled FP8 (MXFP8) multiplies for frozen layers on Blackwell GPUs.

One Triton kernel scales, converts and packs the inputs: a shared power-of-two scale per 32 values, written in
the 128x4 tile order cuBLAS expects. Frozen weights are packed once. Not used by default: see PHASE10.md.
"""
import torch
from torch.nn import functional as F
import triton
import triton.language as tl


BLOCK = F.ScalingType.BlockWise1x32
TILES = torch._C._SwizzleType.SWIZZLE_32_4_4


@triton.jit
def _pack(x,q,s,rows,cols,stride,BR:tl.constexpr,BC:tl.constexpr):
    row = tl.program_id(0)*BR+tl.arange(0,BR)
    block = tl.program_id(1)*BC+tl.arange(0,BC)              # Groups of 32 columns
    col = block[:,None]*32+tl.arange(0,32)[None,:]
    keep = (row[:,None,None]<rows)&(col[None,:,:]<cols)
    v = tl.load(x+row[:,None,None]*stride+col[None,:,:],mask=keep,other=0.).to(tl.float32)
    peak = tl.max(tl.abs(v),axis=2)*(1./448.)
    # Round the scale up to a power of two by its bits: next exponent unless the mantissa is empty.
    bits = peak.to(tl.int32,bitcast=True)
    e = (bits>>23)+((bits&0x7fffff)!=0).to(tl.int32)
    e = tl.where(peak>0,tl.minimum(tl.maximum(e,1),253),0)
    up = tl.where(e==0,127,254-e)
    y = v*(up<<23).to(tl.float32,bitcast=True)[:,:,None]
    y = tl.minimum(tl.maximum(y,-448.),448.)
    tl.store(q+row[:,None,None]*cols+col[None,:,:],y.to(tl.float8e4nv),mask=keep)
    wide = (cols//32+3)//4
    r,c = row[:,None],block[None,:]
    at = ((r//128)*wide+c//4)*512+(r%32)*16+((r%128)//32)*4+c%4
    tl.store(s+at,e.to(tl.uint8),mask=c<wide*4)


def pack(x):
    """(rows, cols) floats to FP8 values and their packed scales."""
    rows,cols = x.shape
    if cols%32:
        raise ValueError("Columns must be a multiple of 32")
    high,wide = -(-rows//128)*128,-(-(cols//32)//4)*4
    q = torch.empty((rows,cols),dtype=torch.float8_e4m3fn,device=x.device)
    s = torch.empty(high*wide,dtype=torch.uint8,device=x.device)
    _pack[(high//32,-(-wide//8))](x,q,s,rows,cols,x.stride(0),BR=32,BC=8)
    return q,s.view(torch.float8_e8m0fnu)


def multiply(a,b):
    """a @ b.T for two packed matrices."""
    return F.scaled_mm(a[0],b[0].t(),a[1],BLOCK,b[1],BLOCK,swizzle_a=TILES,swizzle_b=TILES,output_dtype=torch.bfloat16)


class Frozen(torch.autograd.Function):
    """x @ W.T with the weights fixed. The way back is another FP8 multiply, by the other packing."""
    @staticmethod
    def forward(ctx,x,ahead,back):
        ctx.back = back
        return multiply(pack(x),ahead)

    @staticmethod
    def backward(ctx,g):
        return multiply(pack(g),ctx.back),None,None


def swap(module,learn=False):
    """Run a frozen, bias-free linear layer in FP8. Its forward hooks still run. `learn` keeps a way back."""
    w = module.weight.detach()
    back = pack(w.T.contiguous()) if learn else None
    module.packed = [pack(w)]                               # The only reference, so the weights can be moved after loading
    module.weight.data = w.new_empty(0)
    def forward(x):
        flat = x.reshape(-1,x.size(-1))
        y = Frozen.apply(flat,module.packed[0],back) if learn and torch.is_grad_enabled() else multiply(pack(flat),module.packed[0])
        return y.view(*x.shape[:-1],-1)
    module.forward = forward


def pick(net,which="all"):
    """The layers to swap: big, bias-free and a multiple of 32 wide. `mlp` keeps attention in BF16."""
    return [(i,name,m) for i,layer in enumerate(net.model.layers[:net.depth]) for name,m in layer.named_modules()
            if isinstance(m,torch.nn.Linear) and m.bias is None and m.in_features%32==0 and m.out_features>=1024
            and (which=="all" or name.startswith("mlp"))]
