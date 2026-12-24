"""One nyx-1 that clicks, reads button names and talks, from a single FP8 copy of its weights.

Talking replays two recorded CUDA graphs per round. The first lets a small helper guess seven words; the second runs
nyx-1 over them at once and keeps the words it would have said itself. Everything has a fixed place in memory, so
taking back a wrong guess is a matter of where the next one is written.

  python forge/nyx1_one.py             talk to it
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading
import time

from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd as recur
from safetensors import safe_open
import torch
from torch.nn import functional as F

from fast_fp8 import BLOCK, TILES, multiply, pack
from fast_steps import gates, norm, side_by_side, swiglu, taps, turned
from nyx1_judge import Named

BEST = "D:/nyx_data/phase12/keep/own3-219.pt"
HELPER = Path("D:/nyx_data/talk/helper.safetensors")       # SpaceB-Lab/Qwen3.5-4B-DFlash2, Apache 2.0
READS = (1,5,9,13,17,21,25,29)                              # nyx-1's layers the helper reads
MASK,WINDOW,CHOICES = 248077,2048,16
PLAN = Path(os.environ.get("NYX1_PLAN","D:/nyx_data/talk/plan.pt"))      # what he learned about planning; clicks never see it


def times(x,w):
    """x @ W.T for one packed or plain matrix, x of any leading shape."""
    flat = x.reshape(-1,x.size(-1))
    y = F.scaled_mm(*(lambda a:(a[0],w[0].t(),a[1],BLOCK,w[1],BLOCK))(pack(flat)),swizzle_a=TILES,swizzle_b=TILES,
                    output_dtype=torch.bfloat16) if isinstance(w,tuple) else flat@w.t()
    return y.view(*x.shape[:-1],-1)


def look(q,k,v,hide):
    """Attention with several query heads on each key head. They share one product: spreading the keys over them would
    copy the whole memory every time."""
    heads,n,d = q.shape
    s = (q.reshape(k.size(0),-1,d)@k.transpose(1,2)).float()/d**.5
    s = (s.view(heads,n,-1)+hide).softmax(-1).to(q.dtype)
    return (s.view(k.size(0),-1,k.size(1))@v).view(heads,n,d)


class Helper:
    """Guesses the next seven words from what nyx-1's layers saw. It only proposes."""
    def __init__(self,path,slots,fp8=True):
        with safe_open(str(path),"pt",device="cuda") as f:
            w = {k:f.get_tensor(k) for k in f.keys()}
        big = lambda k,t:fp8 and t.ndim==2 and t.size(1)%32==0 and t.size(0)>=1024 and "codebook" not in k
        self.w = {k:pack(t) if big(k,t) else t.float() if "norm" in k else t for k,t in w.items()}
        self.depth = 1+max(int(k.split(".")[1]) for k in w if k.startswith("layers."))
        self.joined = {}
        for i in range(self.depth if fp8 else 0):           # One table for what shares an input
            at = f"layers.{i}."
            for name,keys in (("qkv",("self_attn.q_proj","self_attn.k_proj","self_attn.v_proj")),("mlp",("mlp.gate_proj","mlp.up_proj"))):
                whole,views = side_by_side(*(self.w[at+k+".weight"] for k in keys))
                self.joined[at+name] = whole
                self.w.update({at+k+".weight":v for k,v in zip(keys,views)})
            q,scale = self.joined[at+"qkv"]
            self.joined[at+"kv"] = q[4096:],scale[scale.numel()*4096//6144:]
        self.k,self.v = (torch.zeros(self.depth,8,slots,128,dtype=torch.bfloat16,device="cuda") for _ in range(2))
        self.freq = 1/1e7**(torch.arange(0,128,2,device="cuda").float()/128)
        self.order = torch.arange(slots,device="cuda")

    def rope(self,at):
        a = at[:,None].float()*self.freq
        a = torch.cat((a,a),-1)
        return a.cos().bfloat16(),a.sin().bfloat16()

    def heads(self,i,x,cos,sin,ask=False):
        """Keys and values, and with `ask` the queries too."""
        w,at,skip = self.w,f"layers.{i}.",4096 if ask else 0
        y = times(x,self.joined[at+("qkv" if ask else "kv")])
        k = turned(y[:,skip:skip+1024].reshape(-1,8,128),w[at+"self_attn.k_norm.weight"],cos,sin)
        v = y[:,skip+1024:].reshape(-1,8,128).transpose(0,1)
        return (turned(y[:,:4096].reshape(-1,32,128),w[at+"self_attn.q_norm.weight"],cos,sin),k,v) if ask else (k,v)

    def read(self,seen,slot):
        """seen: (words, 8*2560) from nyx-1's layers."""
        x = norm(times(seen,self.w["fc.weight"]),self.w["hidden_norm.weight"])
        cos,sin = self.rope(slot)
        for i in range(self.depth):
            k,v = self.heads(i,x,cos,sin)
            self.k[i].index_copy_(1,slot,k)
            self.v[i].index_copy_(1,slot,v)

    def mix(self,x,kernel,base):
        """Two-word causal mixing inside the guess, by groups of 16."""
        k = kernel.repeat_interleave(16,-1)+base            # (words, 2, 2560)
        return x*k[:,0]+F.pad(x[:-1],(0,0,1,0))*k[:,1]

    def guess(self,x,start,anchor,head):
        """x: (8, 2560) the last word then seven blanks."""
        w,n = self.w,x.size(0)
        slot = start+torch.arange(n,device="cuda")
        cos,sin = self.rope(slot)
        far = slot[:,None]-self.order[None]
        see = torch.cat(((far<WINDOW)&(self.order[None]<start),torch.ones(n,n,dtype=torch.bool,device="cuda")),1)
        hide = torch.zeros(see.shape,device="cuda").masked_fill(~see,-torch.inf)
        for i in range(self.depth):
            at = f"layers.{i}."
            y = norm(x,w[at+"input_layernorm.weight"])
            kernel = times(y,w[at+"attention_conv.kernel_projection.weight"]).view(n,2,2,160)
            base = w[at+"attention_conv.base_kernel"]
            y = self.mix(y,kernel[:,0],base[0])
            q,k,v = self.heads(i,y,cos,sin,True)
            k,v = torch.cat((self.k[i],k),1),torch.cat((self.v[i],v),1)
            y = look(q,k,v,hide).transpose(0,1).reshape(n,-1)
            x = x+self.mix(times(y,w[at+"self_attn.o_proj.weight"]),kernel[:,1],base[1])
            y = norm(x,w[at+"post_attention_layernorm.weight"])
            kernel = times(y,w[at+"mlp_conv.kernel_projection.weight"]).view(n,2,2,160)
            base = w[at+"mlp_conv.base_kernel"]
            y = self.mix(y,kernel[:,0],base[0])
            y = multiply(swiglu(times(y,self.joined[at+"mlp"])),w[at+"mlp.down_proj.weight"])
            x = x+self.mix(y,kernel[:,1],base[1])
        x = norm(x,w["norm.weight"])[1:]
        alone,which = times(x,head).float().topk(CHOICES,-1,sorted=False)
        gate = times(x,w["candidate_selector.hidden_projection.weight"]).float()
        after = w["candidate_selector.successor_codebook"][which].float()
        last,path = anchor,[]
        for i in range(n-1):
            before = w["candidate_selector.predecessor_codebook"][last].float()[0]
            best = (alone[i]+after[i]@(before*gate[i])).argmax(-1,keepdim=True)
            last = which[i].gather(0,best)
            path.append(last)
        return torch.cat(path)


class One(Named):
    """`where`-style clicks and names come from the parent classes; `say` streams words."""
    SLOTS,AHEAD,SHORT = int(os.environ.get("NYX1_SLOTS",32768)),8,96

    def __init__(self,init=BEST,fp8=True,helper=HELPER,plan=PLAN):
        super().__init__(init,fp8=fp8,head=True)
        self.free = threading.Event()                       # Cleared while a click needs the GPU
        self.free.set()
        lm,new = self.holo.core.language_model,lambda *s,t=torch.bfloat16:torch.zeros(*s,dtype=t,device="cuda")
        self.lm,n,L = lm,self.AHEAD,self.SLOTS
        self.end = self.holo.proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.table = lm.embed_tokens.rows
        self.freq = lm.rotary_emb.inv_freq.float().cuda()
        self.order = torch.arange(L,device="cuda")
        self.kind = [(i+1)%4==0 for i in range(len(self.layers))]
        self.kv = {i:(new(4,1,L,256),new(4,1,L,256)) for i,full in enumerate(self.kind) if full}
        self.memory = {i:dict(state=new(1,32,128,128,t=torch.float32),raw=new(1,n+3,8192),k=new(1,n,16,128),v=new(1,n,32,128),
                              g=new(1,n,32,t=torch.float32),b=new(1,n,32,t=torch.float32))
                       for i,full in enumerate(self.kind) if not full}
        self.joined = [self._join(layer,full) for layer,full in zip(self.layers,self.kind)]
        self.last_norm = 1+lm.norm.weight.detach().float()
        self.helper = Helper(helper,L)
        word = lambda *s:torch.zeros(*s,dtype=torch.long,device="cuda")
        self.count,self.was,self.start,self.shift,self.last = word(1),word(1),word(1),word(1),word(1)
        self.words,self.blank = new(n,2560),self.table[MASK].cuda()
        self.seen,self.first = new(n,len(READS)*2560),new(2560)
        self.guessed,self.said,self.which = word(n-1),word(n),word(n,64)
        self.odds = new(n,64,t=torch.float32)
        self.graphs = None
        self.learned = self._plan(plan) if plan and Path(plan).is_file() else None

    # Planning ------------------------------------------------------------------------------------------------------
    def _plan(self,path):
        """The small extra weights of talk_train.py, joined the way the big tables are: {(layer, table): (down, up)}."""
        ck,made,self.alone = torch.load(path,map_location="cuda",weights_only=True)["extra"],{},[]
        for i,full in enumerate(self.kind):
            part = "self_attn" if full else "linear_attn"
            for table,names in (("mix",[f"{part}.{k}" for k in (("q_proj","k_proj","v_proj") if full else ("in_proj_qkv","in_proj_z"))]),
                                ("mlp",["mlp.gate_proj","mlp.up_proj"]),("out",[f"{part}."+("o_proj" if full else "out_proj")]),("down",["mlp.down_proj"])):
                pairs = [(ck[f"{i}.{n}.a"],ck[f"{i}.{n}.b"]) for n in names]
                down,up = torch.cat([a for a,_ in pairs]),torch.block_diag(*[b.float() for _,b in pairs])
                made[i,table] = down.bfloat16(),(2*up).bfloat16()
                self.alone += [(self.layers[i].get_submodule(n),a.bfloat16(),(2*b.float()).bfloat16()) for n,(a,b) in zip(names,pairs)]
        return made

    def _more(self,i,table,x,y):
        """y, what the big table made of x, plus what he learned."""
        if self.learned is None:
            return y
        down,up = self.learned[i,table]
        return y+F.linear(F.linear(x,down),up)

    @contextmanager
    def _planning(self):
        """The same for the library's own pass over a long page."""
        hooks = [m.register_forward_hook(lambda mod,args,out,a=a,b=b:out+F.linear(F.linear(args[0].to(a.dtype),a),b))
                 for m,a,b in (self.alone if self.learned is not None else ())]
        try:
            yield
        finally:
            for h in hooks:
                h.remove()

    def _join(self,layer,full):
        """One table for what shares an input. The layer's own tables become views of it, so clicks use the same memory."""
        if not hasattr(layer.mlp.gate_proj,"packed"):
            raise ValueError("Talking needs the FP8 weights")
        a = layer.self_attn if full else layer.linear_attn
        above = lambda m:1+m.weight.detach().float()        # Its norms keep what they add to 1
        made = dict(before=above(layer.input_layernorm),after=above(layer.post_attention_layernorm))
        if full:
            made.update(q=above(a.q_norm),k=above(a.k_norm))
        for name,some in (("mlp",(layer.mlp.gate_proj,layer.mlp.up_proj)),
                          ("mix",(a.q_proj,a.k_proj,a.v_proj) if full else (a.in_proj_qkv,a.in_proj_z))):
            made[name],views = side_by_side(*(m.packed[0] for m in some))
            for m,v in zip(some,views):
                m.packed = [v]
        if not full:
            made.update(ab=torch.cat((a.in_proj_a.weight,a.in_proj_b.weight)).detach().t().contiguous(),
                        taps=a.conv1d.weight[:,0].detach().float().contiguous())
        return made

    # One round, in fixed memory ------------------------------------------------------------------------------------
    def _settle(self):
        """Move the running memories past the words that were kept; the rest of the last guess leaves no trace."""
        keep = (torch.arange(self.AHEAD,device="cuda")<self.count).float()[None,:,None]
        at = self.count+torch.arange(3,device="cuda")
        for m in self.memory.values():
            recur(q=m["k"],k=m["k"],v=m["v"],g=m["g"]*keep,beta=m["b"]*keep,scale=1.,initial_state=m["state"],
                  inplace_final_state=True,use_qk_l2norm_in_kernel=True)
            m["raw"][:,:3].copy_(m["raw"].index_select(1,at))

    def _guess(self):
        self._settle()
        slot = self.was+torch.arange(self.AHEAD,device="cuda")
        self.helper.read(self.seen,slot)
        x = self.blank[None].expand(self.AHEAD,-1).clone()
        x[0] = self.first
        self.guessed.copy_(self.helper.guess(x,self.start,self.last,self.head))

    def _mixer(self,i,m,x):
        n,s,j = x.size(0),self.memory[i],self.joined[i]
        y = self._more(i,"mix",x,times(x,j["mix"]))
        s["raw"][0,3:].copy_(y[:,:8192])
        q = x.new_empty(1,n,16,128)
        taps(s["raw"][0],j["taps"],q,s["k"],s["v"])
        gates(x@j["ab"],m.A_log,m.dt_bias,s["g"],s["b"])
        o,_ = recur(q=q,k=s["k"],v=s["v"],g=s["g"],beta=s["b"],scale=128**-.5,initial_state=s["state"],use_qk_l2norm_in_kernel=True)
        o = m.norm(o.reshape(-1,128),y[:,8192:].reshape(-1,128)).reshape(n,-1)
        return self._more(i,"out",o,times(o,m.out_proj.packed[0]))

    def _attend(self,i,a,x,slot,rope,hide):
        n,y = x.size(0),self._more(i,"mix",x,times(x,self.joined[i]["mix"]))
        q,gate = y[:,:8192].reshape(n,16,512).chunk(2,-1)
        K,V = self.kv[i]
        K[:,0].index_copy_(1,slot,turned(y[:,8192:9216].reshape(n,4,256),self.joined[i]["k"],*rope))
        V[:,0].index_copy_(1,slot,y[:,9216:].reshape(n,4,256).transpose(0,1))
        y = look(turned(q,self.joined[i]["q"],*rope),K[:,0],V[:,0],hide).transpose(0,1).reshape(n,-1)
        y = y*gate.reshape(n,-1).sigmoid()
        return self._more(i,"out",y,times(y,a.o_proj.packed[0]))

    def _check(self):
        slot = self.start+torch.arange(self.AHEAD,device="cuda")
        angle = (slot+self.shift)[:,None].float()*self.freq
        angle = torch.cat((angle,angle),-1)
        rope = angle.cos().bfloat16(),angle.sin().bfloat16()
        hide = torch.zeros(self.AHEAD,self.SLOTS,device="cuda").masked_fill(self.order[None]>slot[:,None],-torch.inf)
        x,seen = self.words,[]
        for i,layer in enumerate(self.layers):
            y = norm(x,self.joined[i]["before"])
            x = x+(self._attend(i,layer.self_attn,y,slot,rope,hide) if self.kind[i] else self._mixer(i,layer.linear_attn,y))
            y = norm(x,self.joined[i]["after"])
            wide,down = times(y,self.joined[i]["mlp"]),layer.mlp.down_proj.packed[0]
            if self.learned is None:
                x = x+multiply(swiglu(wide),down)
            else:
                gate,up = self._more(i,"mlp",y,wide).chunk(2,-1)
                y = F.silu(gate)*up
                x = x+self._more(i,"down",y,times(y,down))
            if i in READS:
                seen.append(x)
        self.seen.copy_(torch.cat(seen,-1))
        odds,which = times(norm(x,self.last_norm),self.head).float().topk(64,-1)
        self.odds.copy_(odds)
        self.which.copy_(which)
        self.said.copy_(which[:,0])

    def record(self):
        """Run both steps twice, then record them."""
        for step in (self._guess,self._check)*2:
            step()
        pool,self.graphs = torch.cuda.graph_pool_handle(),[]
        for step in (self._guess,self._check):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,pool=pool):
                step()
            self.graphs.append(g)

    # Talking -------------------------------------------------------------------------------------------------------
    def _open(self,batch):
        """Read the conversation once and put every memory in its fixed place. Returns the first word."""
        words,seen,hooks = self.lm,{},[]
        self.holo.net.model.rope_deltas = None              # Otherwise the last screenshot's offset stays for a plain chat
        short,words.layers = words.layers,self.layers
        try:
            hooks = [self.layers[i].register_forward_hook(lambda m,a,out,i=i:seen.__setitem__(i,out)) for i in READS]
            with self._planning():
                out = self.holo.net.model(**batch,use_cache=True)
        finally:
            words.layers = short
            for h in hooks:
                h.remove()
        past,n = out.past_key_values,batch["input_ids"].size(1)
        for i,(K,V) in self.kv.items():
            K[:,0,:n].copy_(past.key_cache[i][0])
            V[:,0,:n].copy_(past.value_cache[i][0])
        for i,m in self.memory.items():
            m["state"].copy_(past.recurrent_states[i])
            m["raw"][:,:3].copy_(past.conv_states[i][...,-3:].transpose(1,2))
        seen = torch.cat([seen[i][0] for i in READS],-1)
        a = max(0,n-WINDOW)
        self.helper.read(seen[a:],torch.arange(a,n,device="cuda"))
        delta = getattr(self.holo.net.model,"rope_deltas",None)
        self.shift.fill_(int(delta.flatten()[0]) if delta is not None else 0)
        self.count.zero_()
        self.start.fill_(n)
        self.was.fill_(n)
        return n,times(out.last_hidden_state[:,-1],self.head).float().topk(64,-1)

    def _walk(self,ids):
        """A short chat goes through the recorded rounds, eight words at a time: quicker than one long pass."""
        for m in self.memory.values():
            for t in m.values():
                t.zero_()
        self.shift.zero_()
        self.count.zero_()
        self.was.zero_()
        self.last.fill_(int(ids[0]))
        self.first.copy_(self.table[int(ids[0])])
        for at in range(0,len(ids),self.AHEAD):
            now = ids[at:at+self.AHEAD]
            self.start.fill_(at)
            self.graphs[0].replay()
            self.words[:len(now)].copy_(self.table[now])
            self.graphs[1].replay()
            self.count.fill_(len(now))
            self.was.fill_(at)
        self.start.fill_(len(ids))
        return len(ids),(self.odds[len(now)-1:len(now)].clone(),self.which[len(now)-1:len(now)].clone())

    @staticmethod
    def _choose(odds,which,heat):
        if heat<=0:
            return int(which[0])
        p = (odds/heat).softmax(-1)
        p[(p.cumsum(-1)-p)>=.95] = 0
        return int(which[torch.multinomial(p,1)])

    @contextmanager
    def quiet(self):
        """Clicks go first: talking waits between two rounds, about 10 ms apart."""
        self.free.clear()
        try:
            yield
        finally:
            self.free.set()

    @torch.no_grad()
    def tokens(self,batch,most=400,heat=0.):
        if self.graphs is None:
            self.record()
        n = batch["input_ids"].size(1)
        n,(odds,which) = self._walk(batch["input_ids"][0].cpu()) if "pixel_values" not in batch and n<=self.SHORT else self._open(batch)
        word,made = self._choose(odds[0].cpu(),which[0].cpu(),heat),1
        self.rounds = 0
        yield [word]
        while word!=self.end and made<most and n+self.AHEAD<self.SLOTS:
            self.free.wait()
            self.last.fill_(word)
            self.first.copy_(self.table[word])
            self.graphs[0].replay()
            guess = self.guessed.tolist()
            self.words.copy_(self.table[[word,*guess]])
            self.graphs[1].replay()
            if heat<=0:
                said = self.said.tolist()
            else:
                odds,which = self.odds.cpu(),self.which.cpu()
                said = []
                for j in range(self.AHEAD):
                    said.append(self._choose(odds[j],which[j],heat))
                    if j<len(guess) and guess[j]!=said[j]:
                        break
            good = 0
            while good<len(guess) and good<len(said)-1 and guess[good]==said[good]:
                good += 1
            new = said[:good+1]
            if self.end in new:
                new = new[:new.index(self.end)+1]
            self.count.fill_(len(new))
            self.was.fill_(n)
            n += len(new)
            self.start.fill_(n)
            word,made,self.rounds = new[-1],made+len(new),self.rounds+1
            yield new

    def ask(self,messages,image=None,tools=None):
        """The chat as nyx-1 reads it. image goes with the last message."""
        if isinstance(messages,str):
            messages = [dict(role="user",content=messages)]
        rows = [dict(m) for m in messages]
        if image is not None:
            rows[-1]["content"] = [dict(type="image"),dict(type="text",text=rows[-1]["content"])]
        proc = self.holo.proc
        s = proc.apply_chat_template(rows,tokenize=False,add_generation_prompt=True,enable_thinking=False,tools=tools)
        return proc(text=[s],images=[image] if image is not None else None,return_tensors="pt").to("cuda")

    def say(self,messages,image=None,most=400,heat=0.,tools=None):
        """Yields text as it comes. Afterwards `spoke` holds first-word time, words and words a second."""
        tok = self.holo.proc.tokenizer
        start,first,ids,shown = time.perf_counter(),None,[],""
        for new in self.tokens(self.ask(messages,image,tools),most,heat):
            ids += [t for t in new if t!=self.end]
            text = tok.decode(ids)
            first = first or time.perf_counter()
            if text.endswith("\ufffd"):                     # Half of a character: wait for the rest
                continue
            yield text[len(shown):]
            shown = text
        spent = time.perf_counter()-first
        self.spoke = dict(first=first-start,tokens=len(ids),rate=(len(ids)-1)/max(spent,1e-9),
                          kept=(len(ids)-1)/max(self.rounds,1),total=time.perf_counter()-start)


if __name__=="__main__":
    one,past = One(),[]
    while True:
        try:
            line = input("\nyou  ").strip()
        except (EOFError,KeyboardInterrupt):
            break
        if not line:
            break
        past.append(dict(role="user",content=line))
        print("nyx  ",end="")
        text = ""
        for part in one.say(past,most=1500,heat=.6):
            text += part
            print(part,end="",flush=True)
        past.append(dict(role="assistant",content=text))
        print(f"\n     {one.spoke['rate']:.0f} tokens a second, first word in {one.spoke['first']*1000:.0f} ms")
