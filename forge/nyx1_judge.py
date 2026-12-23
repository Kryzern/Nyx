"""nyx-1 checks its own clicks: one 4B model points, then says whether the click did what was asked.

The pointer stops at layer 24. The checker borrows the same layers, runs on through the last eight and compares the
words Yes and No. Three questions are added up on the scale they had on the first 53 real-app clicks. Proposals only.
"""
import json
from pathlib import Path
import re
from types import SimpleNamespace

import torch
from PIL import Image, ImageDraw

from fast_fp8 import pack, pick, swap
import phase11_train
from zoom_pointer import GRID, around

SPOT = ('The first picture is a screen. The second is a close-up of it with one spot circled in red. The user wants to: '
        '"%s". Is the circled control the right one to click?')
EFFECT = ('The user asked to: "%s". The first picture is the screen before one click, the second is the screen after it. '
          'Did the click do what was asked?')
BOTH = ('The user asked to: "%s". The first picture is a close-up of where the click will land, circled in red. The second '
        'is the same place after the click, and the third is the whole screen after the click. Was it the right control?')
SCALE = Path(__file__).with_name("nyx1_judge.json")         # mean and spread of each question, and the line for doubt


def cut(im,at,w=480,mark=True):
    h = round(w*.6)
    x,y = min(max(at[0]-w/2,0),im.width-w),min(max(at[1]-h/2,0),im.height-h)
    c = im.crop((round(x),round(y),round(x)+w,round(y)+h)).resize((960,576),3)
    if mark:
        a,b = (at[0]-x)*960/w,(at[1]-y)*960/w
        ImageDraw.Draw(c).ellipse((a-34,b-34,a+34,b+34),outline=(255,0,0),width=4)
    return c


def repack(*modules):
    """Loading trims the model and leaves about 2 GB of gaps between what is kept. Lift the weights out and back once."""
    held = {id(t):t for m in modules for t in (*m.parameters(),*m.buffers()) if t.is_cuda}
    for t in held.values():
        t.data = t.data.cpu()
    fp8 = {id(m):m for some in modules for m in some.modules() if hasattr(m,"packed")}
    for m in fp8.values():
        m.packed = [tuple(t.cpu() for t in m.packed[0])]
    torch.cuda.empty_cache()
    for t in held.values():
        t.data = t.data.cuda()
    for m in fp8.values():
        m.packed = [tuple(t.cuda() for t in m.packed[0])]


class Checked:
    def __init__(self,init,fp8=False,head=False):
        """fp8: run every language layer in block-scaled FP8. head: keep the word table, to talk."""
        kept,make = {},phase11_train.engine
        def whole():
            net = make()
            m = net.model
            words = [[m.proc.tokenizer.encode(w,add_special_tokens=False)[0] for w in some]
                     for some in (("Yes","yes"," Yes"),("No","no"," No"))]
            token = {str(i):m.proc.tokenizer.encode(str(i),add_special_tokens=False)[0] for i in range(10)}
            token["end"] = m.proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
            kept.update(token=token,digits={k:m.net.lm_head.weight[i].detach().float().clone() for k,i in token.items()},holo=m,head=m.net.lm_head.weight.detach() if head else None,layers=list(m.core.language_model.layers),
                        rows=[m.net.lm_head.weight[w].detach().float().clone() for w in words])
            return net
        phase11_train.engine = whole
        try:
            self.p = phase11_train.ready(init)
        finally:
            phase11_train.engine = make
        self.p.new.eval()
        self.holo,self.layers,self.rows = kept["holo"],torch.nn.ModuleList(kept["layers"]),kept["rows"]
        self.token,self.digits = kept["token"],kept["digits"]
        p,self.head = self.p,kept["head"]
        if fp8:
            for _,_,m in pick(SimpleNamespace(model=SimpleNamespace(layers=self.layers),depth=len(self.layers))):
                swap(m)
            self.head = pack(self.head) if head else None
            kept.clear()
            torch.cuda.empty_cache()
        repack(*(m for m in (self.holo.net,self.layers,p.new,p.eyes,p.net.probes,p.net.spatial,*p.late.values())
                 if isinstance(m,torch.nn.Module)))
        self.scale = json.loads(SCALE.read_text()) if SCALE.exists() else None

    @torch.no_grad()
    def spots(self,image,label,tried=(),apart=18,n=6):
        """Where it would click, best first, none within `apart` pixels of a better one or of a spot already tried."""
        p,(h,wide) = self.p,GRID
        p.look(image)
        size,tiles = p.rects[0][2:],list(range(len(p.rects)))
        o = p.logits(label)
        ranked,best = p.points(o,tiles),int(o[2].argmax())
        first = next((q for q in ranked if q[2]==best),ranked[0])
        views = [0,*p.zoom([around(size,q[0]) for q in p.distinct([first,*ranked],size)])]
        logits,offset,seen = p.logits(label,views)
        seen = seen.clone()
        seen[0] = -torch.inf
        q,v = logits.softmax(-1),seen.softmax(0)
        cell = q.mean(0)
        shift = (q[...,None]*offset).sum(0)/q.sum(0)[...,None].clamp_min(1e-8)
        found,lead = [],int(v.argmax())
        for i in range(1,len(views)):
            for s,j in zip(*[t.tolist() for t in (cell[i]*v[i]).topk(60)]):
                x,y = p.to_screen(views[i],((j%wide+float(shift[i,j,0]))/wide,(j//wide+float(shift[i,j,1]))/h))
                found.append((s+(i==lead and j==int(cell[i].argmax())),x*size[0],y*size[1]))      # `click`'s answer leads
        _,a,b = max(found)
        self.sure = min(1.,sum(s-(s>1) for s,x,y in found if max(abs(x-a),abs(y-b))<apart))    # Votes near the first spot
        out = []
        for _,x,y in sorted(found,reverse=True):
            if all(max(abs(x-a),abs(y-b))>=apart for a,b in [*tried,*out]):
                out.append((x,y))
            if len(out)==n:
                break
        p.forget()
        return out

    @torch.no_grad()
    def ask(self,images,text):
        self.p.state = self.p.screen = None                 # Room for the checker; the next look reads afresh
        m,words = self.holo,self.holo.core.language_model
        turn = [{"role":"user","content":[*[{"type":"image"} for _ in images],{"type":"text","text":text+" Answer Yes or No."}]}]
        s = m.proc.apply_chat_template(turn,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        batch = m.proc(text=[s],images=images,return_tensors="pt").to("cuda")
        short,words.layers = words.layers,self.layers
        try:
            h = m.net.model(**batch,use_cache=False).last_hidden_state[0,-1].float()
        finally:
            words.layers = short
        return float(torch.logsumexp(self.rows[0]@h,0)-torch.logsumexp(self.rows[1]@h,0))

    def answers(self,before,after,at,label):
        small = lambda im:im.resize((1344,756),3)
        return dict(spot=self.ask([small(before),cut(before,at)],SPOT%label),
                    effect=self.ask([small(before),small(after)],EFFECT%label),
                    both=self.ask([cut(before,at),cut(after,at,mark=False),small(after)],BOTH%label))

    def judge(self,before,after,at,label):
        """How sure it is that the click was right. Below zero it doubts it."""
        a = self.answers(before,after,at,label)
        return sum((a[k]-self.scale[k][0])/self.scale[k][1] for k in a)-self.scale["line"]


TAGS = re.compile(r"<[^>]+>")
KEYS = re.compile(r"\s*(?:\([^)]*\)|\[[^\]]*\]|[\u2013\u2014-]\s+(?:(?:Ctrl|Shift|Alt|Cmd)\b.*|\S))\s*$",re.I)     # A trailing shortcut
FILLER = set("a an the this that my to of for please open click press choose pick select use tool button menu icon panel".split())
PICK = ('Controls on the screen, with where each one is (0-100 across, 0-100 down):\n%s\n0. none of these\n\n'
        'The user wants to: "%s". Which control should be clicked? Use 0 if no control in the list clearly fits. '
        'Answer with its number only.')


class Named(Checked):
    """Reads the accessibility names too: the 4B picks a control by name, or says that none fits."""
    def listed(self,tree,size,most=250):
        out,seen = [],set()
        for name,role,b in tree:
            name = " ".join(TAGS.sub(" ",name.split("<span")[0]).split())[:60]
            key = name,round(b[0]/8),round(b[1]/8)
            if len(name)<1 or key in seen or (b[2]-b[0])*(b[3]-b[1])>.2*size[0]*size[1]:
                continue
            seen.add(key)
            out.append((name,role,b))
        return out[:most]

    @staticmethod
    def exact(some,label):
        """The one control whose name is just what was asked for, or None. Needs no model."""
        plain = lambda t:[w for w in re.findall(r"\w+",KEYS.sub("",t).lower()) if w not in FILLER]
        want = plain(label)
        same = [c for c in some if want and plain(c[0])==want]
        return same[0] if len(same)==1 else None

    @torch.no_grad()
    def by_name(self,tree,size,label,image=None):
        """(control, chance) or (None, chance that no name fits)."""
        some = self.listed(tree,size)
        if not some:
            return None,1.
        same = None if image else self.exact(some,label)
        if same:
            return same,1.
        rows = "\n".join(f"{i}. {n} ({r}) at {(b[0]+b[2])/2/size[0]*100:.0f},{(b[1]+b[3])/2/size[1]*100:.0f}"
                         for i,(n,r,b) in enumerate(some,1))
        m,words = self.holo,self.holo.core.language_model
        content = ([{"type":"image"}] if image else [])+[{"type":"text","text":PICK%(rows,label)}]
        s = m.proc.apply_chat_template([{"role":"user","content":content}],tokenize=False,add_generation_prompt=True,
                                       enable_thinking=False)
        batch = m.proc(text=[s],images=[image.resize((896,512),3)] if image else None,return_tensors="pt").to("cuda")
        sure,said,past,mask = 1.,"",None,batch["attention_mask"]
        short,words.layers = words.layers,self.layers
        try:
            for _ in range(3):
                left = [str(i) for i in range(len(some)+1) if str(i).startswith(said)]
                keys = sorted({q[len(said)] for q in left if len(q)>len(said)})+(["end"] if said in left else [])
                if keys==["end"]:
                    break
                if past is None:                    # The list is read once; each further digit is one more token
                    out = m.net.model(**batch,use_cache=True)
                else:
                    mask = torch.nn.functional.pad(mask,(0,1),value=1)
                    out = m.net.model(input_ids=torch.tensor([[self.token[said[-1]]]],device="cuda"),attention_mask=mask,
                                      position_ids=torch.full((3,1,1),mask.size(1)-1,device="cuda"),
                                      past_key_values=past,use_cache=True)
                past,h = out.past_key_values,out.last_hidden_state[0,-1].float()
                chance = torch.stack([self.digits[k]@h for k in keys]).softmax(0)
                chance = chance.tolist()
                best = max(range(len(keys)),key=chance.__getitem__)
                sure *= chance[best]
                if keys[best]=="end":
                    break
                said += keys[best]
        finally:
            words.layers = short
        return (some[int(said)-1] if int(said) else None),sure
