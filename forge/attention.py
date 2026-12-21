"""Read spatial evidence directly from Holo's pretrained query/key projections."""
import argparse
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile

from PIL import Image
import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from holo import DEPTHS, Holo
from pointer import Pointers, points
from replay import RESULTS, load_verified


WORK = RESULTS / "nyx_attention"
SIZE = (768, 448)
SCREENSPOT_REVISION = "5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c"


def examples(part):
    if part in ("train", "calibrate"):
        # Exclude every ten-minute group held out by the original experiment.
        rows = []
        for line in (RESULTS/"atlas_attention/grounding.jsonl").read_text().splitlines():
            row = json.loads(line)
            group = row["group"][:12]
            value = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16)
            if value % 20 >= 2 and (part=="train") == (row["split"]=="train"):
                rows.append((row["image"], row["instruction"], row["bbox"]))
        return rows
    if part in ("dev", "test"):
        return json.loads((RESULTS/"nyx_ground/splits.json").read_bytes())[part]
    if part != "screenspot":
        raise ValueError("Unknown dataset")
    labels = RESULTS/"screenspot_v2/screenspot_desktop_v2.json"
    return [(r["img_filename"], r["instruction"], r["bbox"]) for r in json.loads(labels.read_bytes())
            if r["data_source"]=="windows"]


def images(part, rows):
    with ExitStack() as stack:
        archive = None
        if part == "screenspot":
            archive = stack.enter_context(ZipFile(RESULTS/"screenspot_v2/screenspotv2_image.zip"))
        for name, query, bbox in rows:
            if archive:
                source = io.BytesIO(archive.read("screenspotv2_image/"+name))
            else:
                source = RESULTS/("atlas_eval" if part in ("dev","test") else "atlas_attention")/name
            with Image.open(source) as im:
                if archive:
                    x, y, w, h = bbox
                    bbox = (x/im.width, y/im.height, (x+w)/im.width, (y+h)/im.height)
                yield im.convert("RGB"), query, bbox


class SpatialReadout:
    """Collect only five text rows per head, not the quadratic attention matrix."""
    def __init__(self, model):
        self.model = model
        tok = model.proc.tokenizer
        self.bracket = tok.encode("[", add_special_tokens=False)
        self.suffix = tok.encode('". Output only its center as [x, y], integers normalized to 0-1000.'
                                 '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n[',
                                 add_special_tokens=False)
        if len(self.bracket) != 1:
            raise ValueError("Unsupported Holo tokenizer")

    def inputs(self, views, queries):
        data = self.model.inputs(views, queries, pixels=max(i.width*i.height for i in views))
        # Prefill the known output delimiter, never a target coordinate.
        for key in ("input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids"):
            if key in data:
                value = {"input_ids":self.bracket[0], "attention_mask":1}.get(key, 0)
                data[key] = torch.cat([data[key], torch.full_like(data[key][:,:1], value)], dim=1)
        return data

    @torch.no_grad()
    def extract(self, batch, depth=32, include_old=False):
        return self.features(batch, depth, include_old)

    def features(self, batch, depth, include_old):
        """Same taps for inference and adapter training; respect the caller's grad mode."""
        if depth not in DEPTHS:
            raise ValueError("Invalid decoder depth")
        model = self.model
        mask = batch["input_ids"] == model.net.config.image_token_id
        n = mask.shape[0]
        grids = batch["image_grid_thw"].tolist()
        h, w = (s//2 for s in grids[0][1:])
        if any(g != [1,2*h,2*w] for g in grids):
            raise ValueError("Group equal image sizes in each batch")
        image_idx = mask.nonzero(as_tuple=True)[1].reshape(n, h*w)
        idx = torch.tensor([-len(self.suffix)-1,-len(self.suffix),-11,-2,-1],device=mask.device)
        scores, hidden = [], []
        qk = {}

        def record(mod, args, output):
            qk[mod] = output.transpose(1,2)

        def compute(mod, args, kwargs, out):
            q, k = apply_rotary_pos_emb(qk.pop(mod.q_norm), qk.pop(mod.k_norm),
                                        *kwargs["position_embeddings"])
            k = k.gather(2, image_idx[:,None,:,None].expand(-1,k.shape[1],-1,k.shape[-1]))
            q = q[:,:,idx,:].reshape(n,k.shape[1],-1,k.shape[-1])
            dot = (q @ k.transpose(-2,-1)) * mod.scaling
            scores.append(dot.reshape(n,-1,h,w))

        def old(mod, args, output):
            x = output[0] if isinstance(output,tuple) else output
            image = x.gather(1,image_idx[...,None].expand(-1,-1,x.size(-1)))
            hidden.append(torch.cat([image,x[:,-2:-1]],1))

        # Use a dedicated inference instance. Restore modules and hooks even on OOM.
        language = model.core.language_model
        with ExitStack() as hooks:
            hooks.callback(setattr, language, "layers", model.layers)
            language.layers = model.layers[:depth]
            for d in DEPTHS:
                if d>depth:
                    break
                block = model.layers[d-1]
                attn = block.self_attn
                for norm in (attn.q_norm,attn.k_norm):
                    hooks.enter_context(norm.register_forward_hook(record))
                hooks.enter_context(attn.register_forward_hook(compute,with_kwargs=True))
                if include_old:
                    hooks.enter_context(block.register_forward_hook(old))
            model.core(**batch, use_cache=False)
        return torch.cat(scores,1).half(), (torch.stack(hidden) if include_old else None)


@torch.no_grad()
def materialize(part, batch_size, limit):
    rows = examples(part)[:limit]
    cache = WORK/part
    cache.mkdir(parents=True,exist_ok=True)
    model = Holo(RESULTS/"holo_processor")
    readout = SpatialReadout(model)
    head = Pointers().cuda()
    head.load_state_dict(load_verified()["weights"])
    start = time.monotonic()
    for i in range(0,len(rows),batch_size):
        chunk = rows[i:i+batch_size]
        path = cache/f"{i:06d}.pt"
        key = hashlib.sha256(json.dumps(chunk).encode()).hexdigest()
        if path.exists() and torch.load(path,map_location="cpu",weights_only=True)["key"] == key:
            continue
        ims, qs, boxes = zip(*images(part,chunk))
        ims = [im.resize(SIZE, Image.Resampling.BILINEAR) for im in ims]
        inp = readout.inputs(ims,qs)
        x, old = readout.extract(inp,include_old=True)
        logits, shift = head(old)
        xy = points(logits, shift, x.shape[-2:]).transpose(0,1)
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite attention")
        tmp = path.with_suffix(".part")
        torch.save(dict(key=key, maps=x.cpu(),boxes=torch.tensor(boxes),xy=xy.cpu(),
                        confidence=logits.softmax(-1).amax(-1).T.cpu()),tmp)
        tmp.replace(path)
        if i%(batch_size*10)==0 or i+batch_size>=len(rows):
            print(part,i+len(chunk),"/",len(rows),round(time.monotonic()-start,2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch", type=int,default=6)
    args = parser.parse_args()
    torch.set_num_threads(3)
    materialize(args.part,args.batch,args.limit)
