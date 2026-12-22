"""Look, propose, zoom, decide: close-ups join the shared tiles as extra views of one screen.

Stage one asks every cached tile and keeps a few distinct places. Stage two reads a magnified
close-up of each, and the same shared modules compare them. The objective is the exact probability
that the final click lands inside the target, summed over every view and cell, so no sampling and
no second model's answers are involved. Proposals only: nothing here sends input.
"""
import torch

from fast_view import patches, resize
from innerzoom import DETAIL, GRID
from region_train import region_loss
from share_pointer import SharePointer


CLOSE = (672,384)


def around(size,xy,tile=CLOSE):
    """A tile-shaped window centred on a normalized point, pushed back inside the screen."""
    tile = tuple(min(n,t) for n,t in zip(size,tile))
    l,t = (min(max(round(n*v)-d//2,0),n-d) for n,v,d in zip(size,xy,tile))
    return (l,t,l+tile[0],t+tile[1])


def jittered(size,box,rng):
    """A random magnification whose window shows the target somewhere other than dead centre."""
    w,h = size
    bw,bh = (box[2]-box[0])*w,(box[3]-box[1])*h
    width = rng.uniform(448,1000)
    width = max(width,1.4*bw,1.4*bh*DETAIL[0]/DETAIL[1])
    tile = (min(w,round(width)),min(h,round(width*DETAIL[1]/DETAIL[0])))
    out = []
    for n,d,a,b in zip(size,tile,box[:2],box[2:]):
        lo,hi = max(0,b*n-d),min(n-d,a*n)      # window starts that keep the whole target visible
        middle = (a+b)/2*n-d/2
        out.append(round(min(max(rng.uniform(lo,hi) if hi>lo else middle,0),n-d)))
    return (*out,out[0]+tile[0],out[1]+tile[1])


def shown(rect,box,size):
    """Target box in view coordinates, and the fraction of it that is visible."""
    l,t,r,b = rect
    w,h = size
    a = (box[0]*w-l)/(r-l),(box[1]*h-t)/(b-t),(box[2]*w-l)/(r-l),(box[3]*h-t)/(b-t)
    clip = tuple(min(1.,max(0.,v)) for v in a)
    area = max((a[2]-a[0])*(a[3]-a[1]),1e-12)
    return clip,max(0,clip[2]-clip[0])*max(0,clip[3]-clip[1])/area


class ZoomPointer(SharePointer):
    def look(self,image,batch=4):
        self.forget()
        return super().look(image,batch)

    def forget(self):
        """Drop close-ups and go back to the cached tiles, which stay valid for the next question."""
        saved,self.saved = getattr(self,"saved",None),None
        if saved is not None:
            self.state,self.rects = saved

    @torch.no_grad()
    def zoom(self,rects,batch=4,keep=True):
        """Read close-ups of the current screen. Views become the overview, then these.

        keep=False frees the tiles, for training, where the next screen replaces them anyway.
        """
        self.forget()
        tiles,where = self.state,self.rects
        pick = lambda t:None if t is None else t[:1].clone()
        overview = dict(kv={n:tuple(pick(t) for t in v) for n,v in tiles["kv"].items()},rest=pick(tiles["rest"]),
                        **{n:[pick(t) for t in tiles[n]] for n in ("conv","state","taps")})
        if keep:
            self.saved = tiles,where
        else:
            self.state = None
        del tiles
        parts = [overview]
        for i in range(0,len(rects),batch):
            some = rects[i:i+batch]
            views = torch.stack([resize(self.screen,DETAIL,r) for r in some])
            embeds = torch.stack([self.vision.encode(self.vision.visual.patch_embed(p))
                                  for p in patches(views).chunk(len(some))])
            parts.append(self._prefix(embeds))
        self.state = self._merge(parts)
        self.rects = [where[0],*rects]
        if not keep:
            self.screen = None                  # Forces a full read next time: the tiles are gone.
        return list(range(1,len(self.rects)))

    def reward_loss(self,out,label_box,views):
        """-log P(click lands in the box), plus light shaping toward its centre and a good view."""
        logits,offset,seen = out
        size = self.rects[0][2:]
        rects = [self.rects[v] for v in views]
        h,w = GRID
        cell = torch.arange(h*w,device="cuda")
        cell = torch.stack((cell%w,cell//w),-1).float()
        clips,parts = zip(*(shown(r,label_box,size) for r in rects))
        clip = torch.tensor(clips,device="cuda")
        scale = clip.new_tensor([w,h])
        lo,hi = clip[:,None,:2]*scale,clip[:,None,2:]*scale
        with torch.no_grad():
            # A cell pays if its own predicted point is inside the target; overlap keeps it learnable.
            overlap = (torch.minimum(cell+1,hi)-torch.maximum(cell,lo)).clamp_min(0).prod(-1)
            point = cell+offset
            lands = ((point>=lo)&(point<=hi)).all(-1).float()
            pays = torch.where(overlap>0,torch.maximum(lands,.5*overlap[None].expand_as(lands)),0.)
        inside = (logits.softmax(-1)*pays).sum(-1)                         # heads x views
        choose = seen.softmax(-1)
        reward = -((choose*inside).sum(-1).clamp_min(1e-6).log()).mean()
        good = [i for i,p in enumerate(parts) if p>=.6]
        if not good:
            return reward,inside.detach(),choose.detach()
        idx = torch.tensor(good,device="cuda")
        place = region_loss(logits[:,idx],offset[:,idx],clip[idx],GRID)
        close = [i for i in good if i] or [0]
        view = -seen.log_softmax(-1)[close].mean()
        return reward+.3*place+.3*view,inside.detach(),choose.detach()

    @torch.no_grad()
    def points(self,out,views,k=6):
        """Best cells over all views on one scale: P(view) times P(cell)."""
        logits,offset,seen = out
        prob = logits.softmax(-1)
        delta = (prob[...,None]*offset).sum(0)/prob.sum(0)[...,None].clamp_min(1e-8)
        joint = prob.mean(0)*seen.softmax(-1)[:,None]
        h,w = GRID
        top = joint.flatten().topk(k*8)
        found = []
        for score,i in zip(top.values.tolist(),top.indices.tolist()):
            v,c = divmod(i,h*w)
            x,y = delta[v,c].tolist()
            found.append((self.to_screen(views[v],((c%w+x)/w,(c//w+y)/h)),score,views[v]))
        return found

    @staticmethod
    def distinct(points,size,k=3,tile=CLOSE):
        """Places far enough apart to need their own close-up."""
        kept = []
        for xy,score,view in points:
            if all(abs(xy[0]-p[0][0])*size[0]>tile[0]*.3 or abs(xy[1]-p[0][1])*size[1]>tile[1]*.3 for p in kept):
                kept.append((xy,score,view))
            if len(kept)==k:
                break
        return kept

    @torch.no_grad()
    def click(self,label,k=3,sure=None):
        """Answer from the tiles; zoom unless the first look is at least `sure`."""
        self.forget()
        size = self.rects[0][2:]
        views = list(range(len(self.rects)))
        out = self.logits(label)
        ranked = self.points(out,views)
        best = int(out[2].argmax())
        local = [p for p in ranked if p[2]==best]
        first = local[0] if local else ranked[0]
        if sure is not None and first[1]>=sure:
            return dict(xy=first[0],first=first[0],score=first[1],zoomed=False,places=[])
        places = self.distinct([first,*ranked],size,k)
        new = self.zoom([around(size,p[0]) for p in places])
        views = [0,*new]
        out = self.logits(label,views)
        seen = out[2].clone()
        seen[0] = -torch.inf                    # The overview gives context; a close-up answers.
        prob = out[0].softmax(-1)
        v = int(seen.argmax())
        c = int(prob[:,v].mean(0).argmax())
        delta = (prob[:,v,c,None]*out[1][:,v,c]).sum(0)/prob[:,v,c].sum().clamp_min(1e-8)
        h,w = GRID
        xy = self.to_screen(views[v],((c%w+float(delta[0]))/w,(c//w+float(delta[1]))/h))
        return dict(xy=xy,first=first[0],score=first[1],zoomed=True,places=[p[0] for p in places],
                    pick=v-1,trust=float(seen.softmax(-1)[v]*prob[:,v,c].mean()))
