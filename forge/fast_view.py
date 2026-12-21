"""GPU screenshot preparation that reproduces Pillow's Lanczos and the Holo patch layout."""
from functools import lru_cache
import math

import numpy as np
import torch


PATCH,MERGE = 16,2


@lru_cache(maxsize=32)
def weights(source,start,length,target):
    """Pillow's Lanczos-3 coefficients as a dense [target, source] matrix. Cached per geometry."""
    scale = length/target
    stretch = max(scale,1.)
    support = 3*stretch
    out = np.zeros((target,source),dtype=np.float64)
    for i in range(target):
        center = start+(i+.5)*scale
        lo = max(0,int(center-support+.5))
        hi = min(source,int(center+support+.5))
        x = (np.arange(lo,hi)+.5-center)/stretch
        w = np.where(np.abs(x)<3,np.sinc(x)*np.sinc(x/3),0.)
        out[i,lo:hi] = w/w.sum()
    return torch.from_numpy(out).float().cuda()


def upload(image):
    """PIL RGB image to a [3, H, W] uint8 tensor on the GPU."""
    raw = torch.from_numpy(np.asarray(image if image.mode=="RGB" else image.convert("RGB")).copy())
    return raw.cuda(non_blocking=True).permute(2,0,1)


def resize(screen,size,rect=None):
    """Resample a crop of an uploaded screen. Rounds between passes, as Pillow does."""
    if rect is not None:
        l,t,r,b = rect
        pad = (max(0,-l),max(0,r-screen.size(2)),max(0,-t),max(0,b-screen.size(1)))
        screen = screen[:,max(0,t):b,max(0,l):r]
        if any(pad):
            screen = torch.nn.functional.pad(screen,pad)
    w,h = size
    _,rows,cols = screen.shape
    if (w,h)==(cols,rows):
        return screen
    x = screen.float()
    if w!=cols:
        x = (x@weights(cols,0,cols,w).T+.5).floor_().clamp_(0,255)
    if h!=rows:
        x = (weights(rows,0,rows,h)@x+.5).floor_().clamp_(0,255)
    return x.to(torch.uint8)


def patches(views):
    """[N, 3, H, W] uint8 to the processor's flattened, merge-ordered patch rows."""
    n,c,h,w = views.shape
    p,m = PATCH,MERGE
    if h%(p*m) or w%(p*m):
        raise ValueError("View must be a multiple of 32 pixels")
    x = (views.float()-127.5)/127.5
    x = x.view(n,c,h//(p*m),m,p,w//(p*m),m,p).permute(0,2,5,3,6,1,4,7)
    x = x.reshape(-1,c,1,p*p).expand(-1,-1,2,-1)
    return x.reshape(-1,c*2*p*p)


class Prompt:
    """Tokenize only the words after the image. The image span is constant for a grid."""
    def __init__(self,readout,reference):
        self.tok = readout.model.proc.tokenizer
        ids = reference["input_ids"][0]
        image = (ids==readout.model.net.config.image_token_id).nonzero().flatten()
        self.head = ids[:int(image[-1])+1].tolist()
        self.bracket = readout.bracket
        text = readout.model.proc.apply_chat_template(
            [{"role":"user","content":[{"type":"image"},{"type":"text","text":"@@"}]}],
            tokenize=False,add_generation_prompt=True,enable_thinking=False)
        tail = text.split("<|image_pad|>")[1]
        self.before,self.after = tail.split("@@")

    def ids(self,question):
        return self.head+self.tok.encode(self.before+question+self.after,add_special_tokens=False)+self.bracket


def grid(size):
    return tuple(math.ceil(v/(PATCH*MERGE)) for v in reversed(size))
