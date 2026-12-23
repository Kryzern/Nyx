"""Small steps of nyx-1's talking rounds as single GPU programs (Triton), and weight tables that share one multiply.

A round is eight words, so a multiply is short and the dozens of tiny steps around it cost as much as the maths.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _norm(x,w,o,cols,eps,BN:tl.constexpr):
    row,at = tl.program_id(0),tl.arange(0,BN)
    keep = at<cols
    v = tl.load(x+row*cols+at,mask=keep,other=0.).to(tl.float32)
    v = v*tl.rsqrt(tl.sum(v*v,axis=0)/cols+eps)*tl.load(w+at,mask=keep,other=0.).to(tl.float32)
    tl.store(o+row*cols+at,v.to(o.dtype.element_ty),mask=keep)


def norm(x,w,eps=1e-6):
    o = torch.empty_like(x)
    _norm[(x.numel()//x.size(-1),)](x.contiguous(),w,o,x.size(-1),eps,BN=triton.next_power_of_2(x.size(-1)))
    return o


@triton.jit
def _turned(x,w,cos,sin,o,words,heads,cols,part,eps,NORM:tl.constexpr,BN:tl.constexpr):
    """Norm, then rotary positions on the first `part` values; (words, heads, cols) to (heads, words, cols)."""
    word,head,at = tl.program_id(0),tl.program_id(1),tl.arange(0,BN)
    start = x+(word*heads+head)*cols
    v = tl.load(start+at).to(tl.float32)
    size = tl.rsqrt(tl.sum(v*v,axis=0)/cols+eps) if NORM else 1.
    v = v*size*tl.load(w+at).to(tl.float32)
    half = part//2
    other = tl.where(at<half,at+half,tl.where(at<part,at-half,at))
    u = tl.load(start+other).to(tl.float32)*size*tl.load(w+other).to(tl.float32)
    inside = at<part
    c = tl.load(cos+word*part+at,mask=inside,other=1.).to(tl.float32)
    s = tl.load(sin+word*part+at,mask=inside,other=0.).to(tl.float32)
    v = v*c+tl.where(at<half,-u,u)*s
    tl.store(o+(head*words+word)*cols+at,v.to(o.dtype.element_ty))


def turned(x,w,cos,sin,eps=1e-6):
    n,h,d = x.shape
    o = x.new_empty(h,n,d)
    _turned[(n,h)](x.contiguous(),w,cos.contiguous(),sin.contiguous(),o,n,h,d,cos.size(-1),eps,NORM=True,BN=d)
    return o


@triton.jit
def _taps(raw,w,q,k,v,wide,part,BN:tl.constexpr):
    """Four-word causal filter and SiLU over (words+3, wide), split into queries, keys and values."""
    word,at = tl.program_id(0),tl.program_id(1)*BN+tl.arange(0,BN)
    y = tl.zeros([BN],dtype=tl.float32)
    for j in range(4):
        y += tl.load(raw+(word+j)*wide+at).to(tl.float32)*tl.load(w+at*4+j).to(tl.float32)
    y = (y*tl.sigmoid(y)).to(q.dtype.element_ty)
    tl.store(q+word*part+at,y,mask=at<part)
    tl.store(k+word*part+at-part,y,mask=(at>=part)&(at<2*part))
    tl.store(v+word*2*part+at-2*part,y,mask=at>=2*part)


def taps(raw,w,q,k,v):
    """raw (n+3, 8192), w (8192, 4); fills q, k (n, 2048) and v (n, 4096)."""
    _taps[(raw.size(0)-3,raw.size(1)//512)](raw,w,q,k,v,raw.size(1),raw.size(1)//4,BN=512)


@triton.jit
def _gates(ab,decay,bias,g,b,BN:tl.constexpr):
    word,at = tl.program_id(0),tl.arange(0,BN)
    a = tl.load(ab+word*2*BN+at).to(tl.float32)+tl.load(bias+at).to(tl.float32)
    soft = tl.maximum(a,0.)+tl.log(1.+tl.exp(-tl.abs(a)))
    tl.store(g+word*BN+at,-tl.exp(tl.load(decay+at).to(tl.float32))*soft)
    tl.store(b+word*BN+at,tl.sigmoid(tl.load(ab+word*2*BN+BN+at).to(tl.float32)))


def gates(ab,decay,bias,g,b):
    """ab (n, 64): the decay and write projections side by side."""
    _gates[(ab.size(0),)](ab,decay,bias,g,b,BN=ab.size(1)//2)


@triton.jit
def _swiglu(x,q,s,rows,cols,BR:tl.constexpr,BC:tl.constexpr):
    """silu(left half)*right half, straight to block-scaled FP8 (same packing as fast_fp8._pack)."""
    row = tl.program_id(0)*BR+tl.arange(0,BR)
    block = tl.program_id(1)*BC+tl.arange(0,BC)
    col = block[:,None]*32+tl.arange(0,32)[None,:]
    keep = (row[:,None,None]<rows)&(col[None,:,:]<cols)
    at = x+row[:,None,None]*2*cols+col[None,:,:]
    a = tl.load(at,mask=keep,other=0.).to(tl.float32)
    v = a*tl.sigmoid(a)*tl.load(at+cols,mask=keep,other=0.).to(tl.float32)
    peak = tl.max(tl.abs(v),axis=2)*(1./448.)
    bits = peak.to(tl.int32,bitcast=True)
    e = (bits>>23)+((bits&0x7fffff)!=0).to(tl.int32)
    e = tl.where(peak>0,tl.minimum(tl.maximum(e,1),253),0)
    up = tl.where(e==0,127,254-e)
    y = v*(up<<23).to(tl.float32,bitcast=True)[:,:,None]
    y = tl.minimum(tl.maximum(y,-448.),448.)
    tl.store(q+row[:,None,None]*cols+col[None,:,:],y.to(tl.float8e4nv),mask=keep)
    wide = (cols//32+3)//4
    r,c = row[:,None],block[None,:]
    to = ((r//128)*wide+c//4)*512+(r%32)*16+((r%128)//32)*4+c%4
    tl.store(s+to,e.to(tl.uint8),mask=c<wide*4)


def swiglu(x):
    rows,cols = x.size(0),x.size(1)//2
    high,wide = -(-rows//128)*128,-(-(cols//32)//4)*4
    q = torch.empty((rows,cols),dtype=torch.float8_e4m3fn,device=x.device)
    s = torch.empty(high*wide,dtype=torch.uint8,device=x.device)
    _swiglu[(-(-rows//32),-(-wide//8))](x,q,s,rows,cols,BR=32,BC=8)
    return q,s.view(torch.float8_e8m0fnu)


def side_by_side(*parts):
    """Packed tables with the same input, joined so one multiply serves them all. Returns the joined table and views of
    each part in it: rows come in whole groups of 128, so the scales join end to end as well."""
    if any(q.size(0)%128 for q,_ in parts):
        raise ValueError("Rows must be a multiple of 128")
    q = torch.cat([q.view(torch.uint8) for q,_ in parts]).view(torch.float8_e4m3fn)
    s = torch.cat([s.view(torch.uint8) for _,s in parts]).view(torch.float8_e8m0fnu)
    views,row,at = [],0,0
    for a,b in parts:
        views.append((q[row:row+a.size(0)],s[at:at+b.numel()]))
        row,at = row+a.size(0),at+b.numel()
    return (q,s),views
