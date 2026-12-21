"""Fresh, offline browser trajectories for a frozen checkpoint. No physical desktop input."""
import argparse
import io
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
import torch

from motor import H, W, Motor, atomic
from stream import Stream


HTML = """<!doctype html><style>
body{margin:0;background:linear-gradient(105deg,#162631,#10141b);overflow:hidden}
button{position:absolute;width:40px;height:40px;transform:translate(-50%,-50%);
  border:1px solid #fff7;border-radius:40%;box-shadow:0 3px 5px #0004}
#veil{position:fixed;inset:0;background:#303640cc}
</style><button id="a"></button><button id="b"></button><button id="c"></button>
<div id="veil" hidden></div>
<script>
let count=0,hit=false;
document.addEventListener('pointerdown',e=>{count++;hit=e.target.id==='a'});
window.draw=([targets,blocked])=>{
  count=0;hit=false;
  document.querySelectorAll('button').forEach((el,i)=>{
    let [x,y,color,visible]=targets[i]; el.hidden=!visible;
    el.style.left=x+'px';el.style.top=y+'px';el.style.background=color;
  });
  document.querySelector('#veil').hidden=!blocked;
};
window.result=()=>[count,hit];
</script>"""


def scene(rng, task):
    colours = rng.sample([(226, 98, 86), (75, 199, 221), (211, 155, 78), (90, 180, 114)], 3)
    if task in ("twin", "lost"):
        colours[1] = colours[0]
    tracks = []
    for i in range(3):
        x, y = rng.uniform(50, 462), rng.uniform(52, 268)
        vx, vy = rng.uniform(-18, 18), rng.uniform(-15, 15)
        phase = rng.uniform(0, math.tau)
        tracks.append([(480 - abs((x + t * vx) % 896 - 448),
                        288 - abs((y + t * vy + 12 * math.sin(t * .45 + phase)) % 512 - 256))
                       for t in range(10)])
    return colours, tracks


def trial(page, stream, rng, task):
    colours, tracks = scene(rng, task)
    stream.reset(torch.tensor(colours[0], device="cuda").float() / 255)
    for t in (*range(8), 9):
        targets = []
        for i, colour in enumerate(colours):
            hidden = ((i == 1 and t < 2) or (i == 0 and task == "lost" and t >= 5)
                      or (i == 0 and task == "blink" and t == 7))
            targets.append((*tracks[i][t], "rgb(%d,%d,%d)" % colour, not hidden))
        page.evaluate("window.draw", [targets, task == "blocked" and t >= 7])
        if t == 9:
            break
        pic = Image.open(io.BytesIO(page.screenshot())).convert("RGB").resize((W, H), Image.Resampling.BOX)
        xy, act = stream.push(torch.from_numpy(np.array(pic)).cuda().float() / 255)
    if act.item():
        page.mouse.click(*(xy[0] * 4).tolist())
    count, hit = page.evaluate("window.result()")
    return count == 0 if task in ("blocked", "lost") else hit


def main(folder, trials):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.25)
    ck = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    m = Motor()
    m.load_state_dict(ck["model"])
    stream = Stream(m.to("cuda", memory_format=torch.channels_last))
    rng = random.Random(8893515)
    record = {"step": ck["run"]["step"], "per_task": trials, "passed": {}}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": W * 4, "height": H * 4}, offline=True)
        page.set_content(HTML)
        for task in ("moving", "blink", "twin", "lost", "blocked"):
            hits = sum(trial(page, stream, rng, task) for _ in range(trials))
            record["passed"][task] = hits
            print(task, hits, "/", trials, flush=True)
        browser.close()
    record["ts"] = time.time()
    atomic(folder / "motion_test.json", json.dumps(record).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    main(args.folder, args.count)
