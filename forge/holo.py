"""Frozen Holo3.1-4B: matched generation and direct-action probe inputs."""
import json
import math
from pathlib import Path
import re
import time

from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


DEPTHS = tuple(range(4, 33, 4))
REVISION = "8c88265a5a159bfd1492db9243733dd2e6e04a6e"


def parse_point(text):
    # Reject multiple actions, malformed coordinates and points outside the screen.
    pairs = re.findall(r"[\[(]\s*(\d{1,4})\s*,\s*(\d{1,4})\s*[\])]", text)
    if len(pairs) != 1 or max(map(int, pairs[0])) > 1000:
        return None
    return [int(n) / 1000 for n in pairs[0]]


class Holo:
    def __init__(self, folder="holo"):
        self.proc = AutoProcessor.from_pretrained(folder, local_files_only=True)
        self.proc.tokenizer.padding_side = "left"
        self.net = AutoModelForImageTextToText.from_pretrained(
            folder, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
            device_map={"": "cuda"}, attn_implementation="sdpa").eval().requires_grad_(False)
        self.core = self.net.model
        self.layers = self.core.language_model.layers
        assert len(self.layers) == 32 and self.net.config.text_config.hidden_size == 2560

    def inputs(self, images, instructions, pixels=768*448):
        prompts, views = [], []
        for im, query in zip(images, instructions, strict=True):
            ratio = min(1., math.sqrt(pixels / (im.width * im.height)))
            dims = tuple(max(32, round(size * ratio / 32) * 32) for size in im.size)
            views.append(im.convert("RGB").resize(dims, Image.Resampling.LANCZOS))
            msg = [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": "Locate this GUI element: " + json.dumps(query) +
                 ". Output only its center as [x, y], integers normalized to 0-1000."}]}]
            prompts.append(self.proc.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        return self.proc(text=prompts, images=views, padding=True, return_tensors="pt").to("cuda")

    @torch.no_grad()
    def generate(self, batch):
        y = self.net.generate(**batch, do_sample=False, max_new_tokens=32, use_cache=True)
        text = self.proc.batch_decode(y[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        return [parse_point(t) for t in text], text

    @torch.no_grad()
    def features(self, batch, exit_at=None):
        if exit_at is not None and exit_at not in DEPTHS:
            raise ValueError("Exit must follow a full attention block")
        mask = batch["input_ids"] == self.net.config.image_token_id
        grids = batch["image_grid_thw"].tolist()
        assert all(t == 1 and (h, w) == tuple(grids[0][1:]) for t, h, w in grids)
        h, w = (v // self.net.config.vision_config.spatial_merge_size for v in grids[0][1:])
        idx = mask.nonzero(as_tuple=True)[1].reshape(len(grids), h*w)
        # The final prompt token can attend to both the image and the instruction.
        idx = torch.cat([idx, torch.full_like(idx[:, :1], mask.shape[1]-1)], 1)
        hidden = []

        def tap(module, args, out):
            x = out[0] if isinstance(out, tuple) else out
            hidden.append(x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1])))

        depths = (exit_at,) if exit_at else DEPTHS
        hooks = [self.layers[d-1].register_forward_hook(tap) for d in depths]
        language = self.core.language_model
        try:
            # Single-threaded inference only. Do not build a KV cache across partial passes.
            if exit_at:
                language.layers = self.layers[:exit_at]
            self.core(**batch, use_cache=False)
        finally:
            if exit_at:
                language.layers = self.layers
            for hook in hooks:
                hook.remove()
        assert len(hidden) == len(depths)
        return torch.stack(hidden), (h, w)


if __name__ == "__main__":
    sample = Path("sample")
    rows = [json.loads(l) for l in (sample / "grounding.jsonl").read_text().splitlines()][:2]
    holo = Holo()
    batch = holo.inputs([Image.open(sample / r["image"]) for r in rows], [r["instruction"] for r in rows])
    for i in range(3):
        start = time.perf_counter()
        x, grid = holo.features(batch)
        torch.cuda.synchronize()
        print(x.shape, grid, round(time.perf_counter()-start, 3), torch.isfinite(x).all().item())
    print(holo.generate(batch), [r["bbox"] for r in rows])
    print("peak GiB", torch.cuda.max_memory_allocated()/2**30)
