"""Stock Holo reads the close-ups that the shared pointer proposed. Labels only mark the answers."""
import argparse
import json
import math
from pathlib import Path
import statistics
import time

from PIL import Image
import torch

from innerzoom import DETAIL
from phase8_base import BASE, PROMPT, Stock, hit, parse, subset
from region_data import atomic
from zoom_pointer import around


OUT = Path(__file__).resolve().parents[1]/"results"/"nyx_phase9"


@torch.no_grad()
def read(model,views,label):
    """One batch of same-size close-ups. Returns points and the log-probability of each answer."""
    msg = [{"role":"user","content":[{"type":"image"},{"type":"text","text":PROMPT+label}]}]
    text = model.proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,
                                          enable_thinking=False)+'{"x": '
    found = []
    for view in views:
        batch = model.proc(text=[text],images=[view],return_tensors="pt").to("cuda")
        n = batch["input_ids"].size(1)
        y = model.net.generate(**batch,do_sample=False,max_new_tokens=14,use_cache=True,
                               output_logits=True,return_dict_in_generate=True)
        ids = y.sequences[0,n:]
        reply = model.proc.tokenizer.decode(ids,skip_special_tokens=True)
        # Score only the digits: the punctuation is fixed by the schema.
        total = 0.
        for step,i in zip(y.logits,ids.tolist()):
            piece = model.proc.tokenizer.decode([i])
            if piece.strip().isdigit():
                total += float(step[0].float().log_softmax(-1)[i])
            if "}" in piece:
                break
        found.append((parse(reply),total))
    return found


def main(trace,name,every):
    rows = subset(json.loads((BASE/"manifest.json").read_bytes()),every)
    trace = json.loads(Path(trace).read_bytes())["trace"]
    if [(r["image"],r["label"]) for r in rows]!=[(r["image"],r["label"]) for r in trace]:
        raise ValueError("Unpaired trace")
    model = Stock("4b")
    out,last = [],None
    for i,(row,t) in enumerate(zip(rows,trace),1):
        if row["image"]!=last:
            with Image.open(BASE/"images"/row["image"]) as im:
                image = im.convert("RGB")
            last = row["image"]
        rects = [around(image.size,p) for p in t["places"]]
        start = time.perf_counter()
        answers = read(model,[image.crop(r).resize(DETAIL,Image.Resampling.LANCZOS) for r in rects],row["label"])
        ms = (time.perf_counter()-start)*1000
        points = [None if a is None else [(r[k]+a[k]*(r[k+2]-r[k]))/image.size[k] for k in (0,1)]
                  for r,(a,_) in zip(rects,answers)]
        out.append(dict(id=row["id"],points=points,logp=[p for _,p in answers],pick=t["pick"],ms=ms,
                        hits=[hit(p,row["box"]) for p in points],ours=t["hit"]))
        if i%40==0 or i==len(rows):
            n = len(out)
            pct = lambda f:round(100*sum(f(r) for r in out)/n,1)
            print(name,i,"our pick",pct(lambda r:r["hits"][r["pick"]]),"first",pct(lambda r:r["hits"][0]),
                  "surest",pct(lambda r:r["hits"][max(range(len(r["logp"])),key=lambda j:r["logp"][j])]),
                  "any",pct(lambda r:any(r["hits"])),"ours",pct(lambda r:r["ours"]),
                  "or ours",pct(lambda r:r["ours"] or any(r["hits"])),
                  "ms",round(statistics.median(r["ms"] for r in out)),flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    atomic(OUT/f"reader-{name}.json",out)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("name")
    p.add_argument("--every",type=int,default=5)
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.84)
    main(a.trace,a.name,a.every)
