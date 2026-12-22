"""Turn interface names into requests. Holo sees each element boxed in red and says what a user would ask.

Boxes are never changed, only the wording. Prompts are grouped by token length, so batches need no padding.
"""
import argparse
from collections import defaultdict
import json
import random
import re
import sys
import time

from PIL import Image, ImageDraw
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from phase8_base import MODELS
from phase8_data import ROOT
from phase9_train import read, rows_for
from region_data import atomic


VIEW = (672,384)
STYLES = ("Say what they want to do, using a verb.","Say what the element does, without copying its name exactly.",
          "Mention the panel, dialog or area it belongs to.","Describe it by what it looks like and what it is for.",
          "Say it as a goal they want to reach.")
ASK = ("This is part of a screenshot of {app}. One element is outlined in red. Its interface name is \"{name}\". "
       "Write the short request a person would give an assistant to make it click exactly this element. {style} "
       "Use 3 to 10 words. Never mention the red outline. Reply with only the request.")


def crop(image,box):
    w,h = image.size
    x,y = (box[0]+box[2])/2*w,(box[1]+box[3])/2*h
    tw,th = min(w,VIEW[0]),min(h,VIEW[1])
    l,t = min(max(round(x-tw/2),0),w-tw),min(max(round(y-th/2),0),h-th)
    view = image.crop((l,t,l+tw,t+th))
    ImageDraw.Draw(view).rectangle((box[0]*w-l-4,box[1]*h-t-4,box[2]*w-l+4,box[3]*h-t+4),outline=(255,0,0),width=3)
    return view if view.size==VIEW else view.resize(VIEW,Image.Resampling.LANCZOS)


def clean(text):
    text = " ".join(text.strip().strip('"').split())
    text = text.split("\n")[0].rstrip(".")
    if not 2<=len(text.split())<=14 or len(text)>110 or "<|" in text or re.search(r"\bred\b|outlin|highlighted",text,re.I):
        return None
    return text


@torch.no_grad()
def write(proc,net,items,batch):
    """items: (view, app, name, style). Returns one cleaned request or None for each."""
    groups = defaultdict(list)
    for i,(view,app,name,style) in enumerate(items):
        msg = [{"role":"user","content":[{"type":"image"},{"type":"text","text":ASK.format(app=app,name=name,style=style)}]}]
        text = proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        groups[len(proc.tokenizer(text)["input_ids"])].append((i,text,view))
    found = [None]*len(items)
    for some in groups.values():
        for k in range(0,len(some),batch):
            idx,texts,views = zip(*some[k:k+batch])
            data = proc(text=list(texts),images=list(views),return_tensors="pt").to("cuda")
            if not data["attention_mask"].all():
                raise ValueError("Unexpected padding")
            y = net.generate(**data,do_sample=True,temperature=.7,top_p=.9,max_new_tokens=24,use_cache=True)
            for i,row in zip(idx,proc.tokenizer.batch_decode(y[:,data["input_ids"].size(1):],skip_special_tokens=True)):
                found[i] = clean(row)
    return found


def main(a):
    torch.manual_seed(5)
    rng = random.Random(5)
    rows,held = rows_for(23,True)
    path = ROOT/"words"/(a.name+".json")
    path.parent.mkdir(exist_ok=True)
    skip = set(json.loads(open(a.used).read())) if a.used else set()
    rows = [g for g in rows if g.get("source")=="groundcua" and g["image"] not in skip and max(g["size"])>=1600][:a.screens]
    if a.held:
        rows = held
    folder = MODELS["4b"]
    proc = AutoProcessor.from_pretrained(folder,local_files_only=True)
    net = AutoModelForImageTextToText.from_pretrained(folder,local_files_only=True,use_safetensors=True,
        dtype=torch.bfloat16,device_map={"":"cuda"},attn_implementation="sdpa").eval()
    out,kept,tried,start = [],0,0,time.time()
    for k in range(0,len(rows),a.group):
        some = rows[k:k+a.group]
        items,where = [],[]
        for g in some:
            image = read(g)
            for name,box in rng.sample(g["targets"],min(a.labels,len(g["targets"]))):
                items.append((crop(image,box),g["name"].split("/")[0],name,rng.choice(STYLES)))
                where.append((g,name,box))
        said = write(proc,net,items,a.batch)
        made = defaultdict(list)
        for (g,name,box),text in zip(where,said):
            tried += 1
            kept += text is not None
            made[g["image"]].append((name,box,text))
        out += [dict({n:g[n] for n in ("image","name","size","source")},targets=made[g["image"]]) for g in some]
        if k==0 or (k//a.group)%10==0 or k+a.group>=len(rows):
            atomic(path,dict(groups=out))
            print("WORDS",len(out),"screens",kept,"/",tried,"min %.1f"%((time.time()-start)/60),
                  "peak %.1f"%(torch.cuda.max_memory_allocated()/2**30),flush=True)
        if a.show and k==0:
            for (g,name,_),text in zip(where,said):
                print("SAY",g["name"].split("/")[0],"|",name,"->",text,flush=True)


if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf8")
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--screens",type=int,default=2400)
    p.add_argument("--labels",type=int,default=4)
    p.add_argument("--group",type=int,default=32)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--used",default="")
    p.add_argument("--held",action="store_true",help="rewrite the held-out screens instead")
    p.add_argument("--show",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.84)
    main(a)
