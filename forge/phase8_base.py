"""Phase 8 baseline: stock models with the vendor prompt at several input sizes. Evaluation only.

Runs one image at a time, resumes from its own JSONL, and never reads a label before scoring.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import time

from PIL import Image
import torch
from transformers import AttentionInterface, AutoModelForImageTextToText, AutoProcessor

from screenspot_pro import BASE


RESULTS = Path(__file__).resolve().parents[1]/"results"
OUT = RESULTS/"nyx_phase8"/"baseline"
MODELS = {"4b":RESULTS/"holo_processor","08b":RESULTS/"holo_08b"}
SCHEMA = {"properties":{
    "x":{"description":"X coordinate as integer in [0, 1000]","maximum":1000,"minimum":0,
         "title":"X","type":"integer"},
    "y":{"description":"Y coordinate as integer in [0, 1000]","maximum":1000,"minimum":0,
         "title":"Y","type":"integer"}},
    "required":["x","y"],"title":"VisualLocalizerOutput","type":"object"}
PROMPT = ("Localize an element on the GUI image according to the provided target "
          "and output a click position.\n"
          f" * You must output a valid JSON following the format: {SCHEMA}\n"
          " Your target is:\n")


def subset(rows,every):
    """A fixed pseudo-random slice by example ID, so every model sees the same targets."""
    return [r for r in rows if int(hashlib.sha256(r["id"].encode()).hexdigest(),16)%every==0]


def fit(size,pixels):
    """Largest multiple-of-32 size within the budget. Never enlarge a screenshot."""
    ratio = min(1.,math.sqrt(pixels/math.prod(size)))
    return tuple(max(32,round(n*ratio/32)*32) for n in size)


def parse(text):
    m = re.match(r'\s*(\d{1,4})\s*,\s*"y"\s*:\s*(\d{1,4})\b',text)
    if not m or max(map(int,m.groups()))>1000:
        return None
    return [int(v)/1000 for v in m.groups()]


def hit(xy,box):
    return xy is not None and box[0]<=xy[0]<box[2] and box[1]<=xy[1]<box[3]


def unmasked(module,query,key,value,attention_mask,scaling=None,**kwargs):
    """Causal attention for one unpadded sequence. A dense 4K mask costs about 10 GiB."""
    n = module.num_key_value_groups
    key,value = (x.repeat_interleave(n,1) if n>1 else x for x in (key,value))
    steps = query.size(2)
    if query.size(0)!=1 or (steps>1 and steps!=key.size(2)):
        raise ValueError("Expected one full prompt, then single tokens")
    out = torch.nn.functional.scaled_dot_product_attention(query,key,value,is_causal=steps>1,scale=scaling)
    return out.transpose(1,2).contiguous(),None


AttentionInterface.register("nyx_causal",unmasked)


class Stock:
    def __init__(self,name):
        folder = MODELS[name]
        self.proc = AutoProcessor.from_pretrained(folder,local_files_only=True)
        self.net = AutoModelForImageTextToText.from_pretrained(
            folder,local_files_only=True,use_safetensors=True,dtype=torch.bfloat16,
            device_map={"":"cuda"},attn_implementation="sdpa").eval().requires_grad_(False)
        self.net.model.language_model.config._attn_implementation = "nyx_causal"

    @torch.no_grad()
    def locate(self,image,label,pixels):
        view = image.resize(fit(image.size,pixels),Image.Resampling.LANCZOS)
        msg = [{"role":"user","content":[{"type":"image"},{"type":"text","text":PROMPT+label}]}]
        # Equivalent to structured output for this schema: only the two integers are free.
        text = self.proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,
                                             enable_thinking=False)+'{"x": '
        batch = self.proc(text=[text],images=[view],return_tensors="pt").to("cuda")
        n = batch["input_ids"].size(1)
        y = self.net.generate(**batch,do_sample=False,max_new_tokens=14,use_cache=True)
        reply = self.proc.tokenizer.decode(y[0,n:],skip_special_tokens=True)
        return parse(reply),reply,n


def run(name,pixels,every,limit):
    OUT.mkdir(parents=True,exist_ok=True)
    rows = subset(json.loads((BASE/"manifest.json").read_bytes()),every)[:limit]
    path = OUT/f"{name}-{pixels}-every{every}.jsonl"
    done = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    if [r["id"] for r in done]!=[r["id"] for r in rows[:len(done)]]:
        raise ValueError("Incompatible partial results")
    model = Stock(name) if len(done)<len(rows) else None
    with path.open("a",encoding="utf8") as f:
        for i,row in enumerate(rows[len(done):],len(done)+1):
            with Image.open(BASE/"images"/row["image"]) as im:
                image = im.convert("RGB")
            torch.cuda.synchronize()
            start = time.perf_counter()
            xy,reply,tokens = model.locate(image,row["label"],pixels)
            ms = (time.perf_counter()-start)*1000
            done.append(dict(id=row["id"],box=row["box"],size=list(image.size),xy=xy,reply=reply,
                             tokens=tokens,ms=ms,hit=hit(xy,row["box"])))
            f.write(json.dumps(done[-1])+"\n")
            f.flush()
            if i%20==0 or i==len(rows):
                print(name,pixels,i,"/",len(rows),"hits",sum(r["hit"] for r in done),
                      "median ms",round(statistics.median(r["ms"] for r in done)),flush=True)
    return done


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model",choices=MODELS)
    p.add_argument("--pixels",type=int,default=16777216)
    p.add_argument("--every",type=int,default=5)
    p.add_argument("--limit",type=int)
    args = p.parse_args()
    torch.set_num_threads(3)
    records = run(args.model,args.pixels,args.every,args.limit)
    print("DONE",args.model,args.pixels,sum(r["hit"] for r in records),"/",len(records),
          "invalid",sum(r["xy"] is None for r in records),
          "peak GiB",round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
