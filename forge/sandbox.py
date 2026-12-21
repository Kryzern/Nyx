"""Closed-loop CSS control tests. Input goes only to a private, offline Chromium page."""
import argparse
import io
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
import torch

from motor import H, W, Motor, atomic, decode


PAGE = """<!doctype html><style>
body {margin:0; background:#17222d; overflow:hidden}
div {position:absolute;transform:translate(-50%,-50%);box-sizing:border-box}
#track {width:400px;height:7px;background:#566776;border-radius:5px;left:256px}
#target,#noise,#drop {width:42px;height:42px;border:2px solid #cedaea;border-radius:12px}
#drop {width:58px;height:58px;border-style:dashed;border-radius:6px}
#cover {inset:0;transform:none;background:repeating-linear-gradient(35deg,#222c 0 14px,#555d 14px 28px)}
</style><div id="track"></div><div id="drop"></div><div id="noise"></div>
<div id="target"></div><div id="cover"></div><script>
const el=id=>document.getElementById(id);
function place(id,x,y,color) {
  let s=el(id).style;s.left=x+'px';s.top=y+'px';if(color)s.background=color;
}
let kind, value, rx, ry, held, result;
window.setup = ([task,x,y,dx,dy,source,dest,other]) => {
  kind=task;rx=dx;ry=dy;value=null;held=false;result={actions:0,ok:false};
  el('track').hidden=task!=='slider'; el('track').style.top=y+'px';
  el('target').hidden=task==='absent';el('cover').hidden=task!=='blocked';
  el('drop').hidden=task!=='drag';place('drop',dx,dy,dest);
  place('target',x,y,source);place('noise',256,y<160?246:66,other);
};
document.onpointerdown=e=>{
  result.actions++;
  if(e.target!==el('target'))return;
  held=true;el('target').setPointerCapture(e.pointerId);
};
document.onpointermove=e=>{
  if(!held)return;
  if(kind==='slider'){
    value=Math.round(Math.min(100,Math.max(0,(e.clientX-56)/4)));
    el('target').style.left=56+4*value+'px';
  }else if(kind==='drag')place('target',e.clientX,e.clientY);
};
document.onpointerup=e=>{
  if(held)result.ok=kind==='slider'?value===rx:kind==='drag'?
    Math.hypot(e.clientX-rx,e.clientY-ry)<=24:kind==='click';
  held=false;
};
window.check=()=>result;
</script>"""


def css(rgb):
    return "rgb(%d,%d,%d)" % tuple(rgb)


@torch.inference_mode()
def propose(model, page, colours):
    image = Image.open(io.BytesIO(page.screenshot())).convert("RGB").resize((W, H), Image.Resampling.BOX)
    rgb = torch.from_numpy(np.array(image)).cuda().float() / 255
    goal = torch.tensor(colours, device="cuda").float() / 255
    with torch.autocast("cuda", dtype=torch.bfloat16):
        xy, act = decode(model(rgb.expand(len(colours), 8, -1, -1, -1), goal))
    return (xy * 4).tolist(), bool(act.all().item())


def trial(model, page, kind, rng):
    a, b, other = rng.sample([(228, 91, 51), (70, 185, 237), (226, 192, 70),
                              (82, 222, 137), (218, 108, 211)], 3)
    x, y = rng.randint(60, 170), rng.randint(65, 255)
    dx, dy = rng.randint(348, 445), rng.randint(65, 255)
    if kind == "slider":
        dx = rng.randint(1, 99)
    elif rng.random() < .5:
        x, dx = dx, x
    page.evaluate("args=>window.setup(args)", [kind, x, y, dx, dy, css(a), css(b), css(other)])
    points, act = propose(model, page, [a, b] if kind == "drag" else [a])
    if act:
        page.mouse.move(*points[0])
        page.mouse.down()
        if kind == "slider":
            # Known track geometry and numeric goal, not a learned slider value.
            page.mouse.move(56 + 4 * dx, points[0][1], steps=3)
        elif kind == "drag":
            page.mouse.move(*points[1], steps=4)
        page.mouse.up()
    result = page.evaluate("window.check()")
    return result["actions"] == 0 if kind in ("blocked", "absent") else result["ok"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=50)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.25)
    ck = torch.load(args.folder / "best.pt", weights_only=True, map_location="cpu")
    model = Motor()
    model.load_state_dict(ck["model"])
    model.to("cuda", memory_format=torch.channels_last).eval()
    rng = random.Random(6743)
    record = {"step": ck["run"]["step"], "per_task": args.count, "passed": {}}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": W * 4, "height": H * 4}, offline=True)
        page.set_content(PAGE)
        for task in ("click", "drag", "slider", "absent", "blocked"):
            score = sum(trial(model, page, task, rng) for _ in range(args.count))
            record["passed"][task] = score
            print(task, score, "/", args.count, flush=True)
        browser.close()
    record["ts"] = time.time()
    atomic(args.folder / "sandbox.json", json.dumps(record).encode())
