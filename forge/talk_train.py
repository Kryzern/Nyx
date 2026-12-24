"""Teach nyx-1 to plan: small extra weights on every language layer, used only while he talks. Clicking never sees them.

  python forge/talk_train.py NAME --data a.jsonl b.jsonl [--epochs 2] [--lr 1e-4] [--smoke]
Each line: {"messages": [...], "wrote": "...", "weight": 1.0}. Only what he writes is trained, not what he reads."""
import argparse, json, math, random, time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from fast_attention import quick
from fast_fp8 import swap
from innerzoom import engine

SAVE = Path("E:/nyx_night/talk")
FULL, LINEAR = ("q_proj", "k_proj", "v_proj", "o_proj"), ("in_proj_qkv", "in_proj_z", "out_proj")


class Extra(nn.Module):
    """base(x) + B(A x). B starts at zero, so training starts from exactly the old nyx-1."""
    def __init__(self, base, rank):
        super().__init__()
        self.base, self.on = base, True
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device="cuda"))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device="cuda"))
        nn.init.normal_(self.a, std=1/math.sqrt(base.in_features))

    def forward(self, x):
        y = self.base(x)
        return y+F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))*2 if self.on else y


def attach(layers, rank):
    made = {}
    for i, block in enumerate(layers):
        full = hasattr(block, "self_attn") and block.self_attn is not None
        for part, names in (("self_attn" if full else "linear_attn", FULL if full else LINEAR), ("mlp", ("gate_proj", "up_proj", "down_proj"))):
            parent = getattr(block, part)
            for n in names:
                made[f"{i}.{part}.{n}"] = e = Extra(getattr(parent, n), rank)
                setattr(parent, n, e)
    return made


def encode(proc, row):
    head = proc.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    a, b = proc.tokenizer(head)["input_ids"], proc.tokenizer(row["wrote"]+"<|im_end|>")["input_ids"]
    return a, b


class Learner:
    def __init__(self, rank, init=None, keep=0):
        net = quick(engine())                               # the same merged weights he talks with
        self.holo = net.model
        self.lm, self.head = self.holo.core.language_model, self.holo.net.lm_head
        for q in self.holo.net.parameters():
            q.requires_grad_(False)
        self.holo.core.visual = None                        # pages are read as text
        torch.cuda.empty_cache()
        for layer in self.holo.layers:                      # the frozen weights in 8 bits, both ways, as he runs in Nyx
            for m in [m for m in layer.modules() if isinstance(m, nn.Linear) and m.bias is None and m.in_features % 32 == 0 and m.out_features >= 1024]:
                swap(m, learn=True)
        torch.cuda.empty_cache()
        self.extra = attach(self.holo.layers, rank)
        if init:
            ck = torch.load(init, map_location="cuda", weights_only=True)
            for k, e in self.extra.items():
                e.a.data.copy_(ck["extra"][k+".a"])
                e.b.data.copy_(ck["extra"][k+".b"])
        self.params = [p for e in self.extra.values() for p in (e.a, e.b)]
        for block in self.holo.layers[keep:]:               # the first `keep` layers remember instead of computing twice
            run = block.forward
            block.forward = (lambda run: lambda *a, **k: checkpoint(run, *a, use_reentrant=False, **k) if torch.is_grad_enabled() else run(*a, **k))(run)

    def loss(self, rows):
        """rows: (what he reads, what he writes, weight) as tokens. Short ones get blanks behind them, which nothing looks back at."""
        n = max(len(a)+len(b) for a, b, _ in rows)
        n = math.ceil(n/64)*64
        ids = torch.zeros(len(rows), n, dtype=torch.long)
        at, want, weight = [], [], []
        for i, (a, b, w) in enumerate(rows):
            ids[i, :len(a)+len(b)] = torch.tensor(a+b)
            at += [i*n+len(a)-1+k for k in range(len(b))]
            want += b
            weight += [w]*len(b)
        x = self.lm.embed_tokens(ids).detach().requires_grad_()
        y = self.lm(inputs_embeds=x, use_cache=False).last_hidden_state.reshape(-1, x.size(-1))
        logits = self.head(y[torch.tensor(at, device="cuda")]).float()
        want, weight = torch.tensor(want, device="cuda"), torch.tensor(weight, device="cuda")
        each = F.cross_entropy(logits, want, reduction="none")
        right = (logits.argmax(-1) == want)
        whole, k = 0, 0
        for _, b, _ in rows:
            whole += bool(right[k:k+len(b)].all())
            k += len(b)
        return (each*weight).sum(), weight.sum().item(), whole

    def save(self, path, **more):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(extra={f"{k}.{n}": getattr(e, n).detach().half().cpu() for k, e in self.extra.items() for n in "ab"}, **more), path)


def batches(rows, room, rng):
    """Rows of like length together, at most `room` tokens at once, in random order."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0])+len(rows[i][1])+rng.random()*120)
    out, now = [], []
    for i in order:
        n = len(rows[i][0])+len(rows[i][1])
        if now and n*(len(now)+1) > room:
            out.append(now)
            now = []
        now.append(i)
    out += [now] if now else []
    rng.shuffle(out)
    return out


def main(a):
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    raw = [json.loads(l) for f in a.data for l in open(f, encoding="utf8")]
    t = Learner(a.rank, a.init)
    rows = [(*encode(t.holo.proc, r), float(r.get("weight", 1))) for r in raw]
    rows = [r for r in rows if len(r[0])+len(r[1]) <= a.longest]
    held = [(*encode(t.holo.proc, json.loads(l)), 1.) for l in open(a.held, encoding="utf8")][:a.checks] if a.held else []
    held = [r for r in held if len(r[0])+len(r[1]) <= a.longest]
    size = sorted(len(r[0])+len(r[1]) for r in rows)
    print(f"{len(rows)} of {len(raw)} steps, tokens median {size[len(size)//2]} 90% {size[len(size)*9//10]}, {sum(size)/1e6:.1f}M in all; weights {sum(p.numel() for p in t.params)/1e6:.1f}M; "
          f"memory {torch.cuda.memory_allocated()/2**30:.1f} GB", flush=True)
    plan = [b for _ in range(math.ceil(a.epochs)) for b in batches(rows, a.room, rng)]
    plan = plan[:int(len(plan)*a.epochs/math.ceil(a.epochs))]
    if a.smoke:
        plan = [max(plan, key=lambda b: len(b)*max(len(rows[i][0])+len(rows[i][1]) for i in b))]*2+plan[:a.smoke-2]
    steps = max(1, len(plan)//a.gather)
    opt = torch.optim.AdamW(t.params, lr=a.lr, weight_decay=.01, betas=(.9, .98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/max(5, steps*.04))*(.05+.475*(1+math.cos(math.pi*min(1, s/steps)))))

    def check(name):
        with torch.no_grad():
            tot = n = good = 0
            for b in batches(held, a.room, random.Random(1)):
                l, w, g = t.loss([held[i] for i in b])
                tot, n, good = tot+l.item(), n+w, good+g
        print(f"CHECK {name}: loss {tot/max(n, 1):.4f}, whole answers right {good} of {len(held)}", flush=True)
        return tot/max(n, 1)
    if held:
        check("before")
    start, tot, n, good, seen, words, norm, tight = time.time(), 0., 0., 0, 0, 0, 0., 0
    for k, b in enumerate(plan, 1):
        parts = [b]
        while parts:
            some = parts.pop()
            try:
                loss, w, g = t.loss([rows[i] for i in some])
                if not torch.isfinite(loss):
                    raise FloatingPointError("loss is not a number")
                (loss/(w*a.gather)*(len(some)/len(b))).backward()
                tot, n, good, seen, words = tot+loss.item(), n+w, good+g, seen+len(some), words+sum(len(rows[i][0])+len(rows[i][1]) for i in some)
            except torch.OutOfMemoryError:                  # memory in pieces: tidy up, then the same in two halves
                loss = None
                torch.cuda.empty_cache()
                tight += 1
                if len(some) > 1:
                    parts += [some[:len(some)//2], some[len(some)//2:]]
                elif tight > 60:
                    raise
        if k % a.gather == 0:
            norm = float(nn.utils.clip_grad_norm_(t.params, 1.))
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
        if k % (5 if a.smoke else 100) == 0 or k == len(plan):
            m = (time.time()-start)/60
            print(f"{k}/{len(plan)} loss {tot/n:.4f} whole {good/seen:.2f} | {words/(m*60):.0f} tokens/s, {m:.1f} min, {m/k*(len(plan)-k):.0f} left, norm {norm:.2f}, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB, {tight} tight", flush=True)
            torch.cuda.empty_cache()
            tot, n, good, seen = 0., 0., 0, 0
        if (not a.smoke or a.saves == 1) and (k % max(1, len(plan)//a.saves) == 0 or k == len(plan)):
            l = check(f"{k}") if held else 0
            t.save(SAVE/a.name/f"at{k}.pt", rank=a.rank, held=l, args={x: str(v) for x, v in vars(a).items()})
            t.save(SAVE/a.name/"last.pt", rank=a.rank, held=l)
    print("DONE", a.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--held")
    p.add_argument("--checks", type=int, default=400)
    p.add_argument("--init")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--room", type=int, default=9000, help="tokens in one go")
    p.add_argument("--gather", type=int, default=2)
    p.add_argument("--longest", type=int, default=6000)
    p.add_argument("--saves", type=int, default=6)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--smoke", type=int, default=0)
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.84)
    main(p.parse_args())
