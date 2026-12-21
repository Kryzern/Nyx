"""Local Holo baseline: only isolated Chrome contexts, no system input or saved profile."""
import argparse
import io
import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

from PIL import Image
from playwright.sync_api import sync_playwright
import torch

from holo import Holo, REVISION


RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "nyx_ground"


def report(task, **result):
    path = OUT / "apps.json"
    data = json.loads(path.read_bytes()) if path.exists() else {}
    data[task] = dict(revision=REVISION, policy="unmodified Holo + bounded UI harness",
                      ts=time.time(), **result)
    if result["status"] != "testing":
        (OUT / result["folder"] / "result.json").write_text(json.dumps(data[task], indent=2))
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf8")
    tmp.replace(path)
    print(task, result["status"], flush=True)


@torch.no_grad()
def decide(model, image, prompt, limit=16, choices=None, grammar=None):
    msg = [{"role":"user", "content":[{"type":"image"}, {"type":"text", "text":prompt}]}]
    text = model.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False)
    batch = model.proc(text=[text], images=[image], return_tensors="pt").to("cuda")
    if choices:
        ids = [model.proc.tokenizer.encode(c, add_special_tokens=False) for c in choices]
        if any(len(x) != 1 for x in ids):
            raise ValueError("Expected single-token actions")
        logits = model.net(**batch, logits_to_keep=1, use_cache=False).logits[0,-1]
        return choices[logits[[x[0] for x in ids]].argmax().item()]
    constraints = {}
    if grammar is not None:
        start = batch["input_ids"].size(1)
        constraints["prefix_allowed_tokens_fn"] = lambda _,ids: grammar(ids[start:].tolist())
    outputs = model.net.generate(**batch, max_new_tokens=limit, do_sample=False, use_cache=True,
                                 **constraints)
    return model.proc.batch_decode(outputs[:, batch["input_ids"].size(1):],
                                   skip_special_tokens=True)[0].strip()


def capture(page, dest):
    raw = page.screenshot(timeout=10000)
    dest.write_bytes(raw)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def game(model, browser, folder):
    page = browser.new_page(viewport=dict(width=640,height=704), offline=True)
    page.goto((RESULTS/"game2048.html").as_uri())
    moves, stuck = [], []
    for i in range(41):
        screen = capture(page, folder/f"turn-{i:02d}.png")
        score, tile, count = map(int, re.fullmatch(
            r"2048 score=(\d+) max=(\d+) moves=(\d+)", page.title()).groups())
        if score >= 300 or i == 40 or len(stuck) == 4:
            break
        allowed = [d for d in ("up", "down", "left", "right") if d not in stuck]
        raw = decide(model, screen, "You are playing 2048. Merge equal tiles to score points. "
                     "Pick the best single arrow move from " + ", ".join(allowed) +
                     ". Respond with just the direction word, no explanation.", choices=allowed)
        answer = raw.strip(" .\"'").lower()
        if answer not in allowed:
            moves.append(dict(rejected=raw))
            break
        before = page.title()
        page.keyboard.press("Arrow"+answer.title())
        changed = before != page.title()
        stuck = [] if changed else stuck + [answer]
        moves.append(dict(direction=answer, before=before, after=page.title()))
    return dict(status="passed" if score >= 300 else "failed", score=score, highest=tile,
                valid_moves=count, attempts=len(moves), trace=moves)


def youtube(model, browser, folder, *, pointer=None):
    width,height = (1920,1080) if pointer else (1280,736)
    page = browser.new_page(viewport=dict(width=width, height=height), locale="en-US")
    def proposal(image,goal):
        if pointer:
            return pointer.propose(image,goal)["pixel"]
        coords,_ = model.generate(model.inputs([image],[goal],width*height))
        return [coords[0][0]*width,coords[0][1]*height] if coords[0] else None

    page.set_default_timeout(10000)
    page.goto("https://www.youtube.com/", wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(3500)
    history = []
    for index, goal in enumerate(("YouTube search text box at the top",
                                  "Beethoven Moonlight Sonata music video result, not an ad")):
        image = capture(page, folder/f"youtube-{index}.png")
        if urlsplit(page.url).hostname != "www.youtube.com" or page.get_by_text(
                re.compile("confirm you.re not a bot|before you continue to youtube",re.I)).count():
            return dict(status="blocked", reason="Guest access or consent required")
        point = proposal(image,goal)
        if not point:
            return dict(status="failed", reason="Invalid point", trace=history)
        x, y = point
        history.append([x/width,y/height])
        # The policy must find the UI element. The verifier can veto but never retarget a click.
        kind = page.evaluate("""([x,y,strict])=>{
            if(location.hostname!=='www.youtube.com' || document.querySelector('dialog[open]'))return 'blocked';
            const e=document.elementFromPoint(x,y);
            if(e?.matches('input[name=search_query],input#search')) return 'search';
            const a=e?.closest('a[href*="/watch?v="]');
            const item=a?.closest('ytd-video-renderer');
            if(a?.hostname==='www.youtube.com' && item &&
               (!strict || /moonlight/i.test(item.querySelector('#video-title')?.textContent||'')))return 'video';
            return 'unknown'
        }""", [x,y,pointer is not None])
        if kind != ("search","video")[index]:
            return dict(status="failed", reason="Pointer did not land on the permitted control", trace=history)
        page.mouse.click(x,y)
        if index == 0:
            if not page.evaluate("document.activeElement.matches('input[name=search_query],input#search')"):
                return dict(status="blocked",reason="Search focus changed",trace=history)
            page.keyboard.type("Beethoven Moonlight Sonata first movement")
            page.keyboard.press("Enter")
        page.wait_for_timeout(5500)
    def sample():
        return page.evaluate("""()=>{const v=document.querySelector('video');
            return [document.title, v?.currentTime, v?.paused,
            !!document.querySelector('.ad-showing'),v?.currentSrc?.length>0]}""")
    # An ad can run under the correct video title. Only permit the player's Skip control.
    first = sample()
    until = time.monotonic()+90
    skips = 0
    while (first[3] or not first[4]) and time.monotonic()<until:
        if first[3] and skips < 3 and page.locator(".ytp-ad-skip-button:visible, "
                                                    ".ytp-skip-ad-button:visible").count():
            image = capture(page, folder/f"ad-{skips}.png")
            point = proposal(image,"Skip ad button on the right of the video")
            skips += 1
            if point:
                x, y = point
                if page.evaluate("""([x,y])=>!!document.elementFromPoint(x,y)?.closest(
                    '.ytp-ad-skip-button,.ytp-skip-ad-button')""", [x,y]):
                    page.mouse.click(x,y)
                    history.append([x/width,y/height])
        page.wait_for_timeout(2000)
        first = sample()
    page.wait_for_timeout(4200)
    last = sample()
    capture(page,folder/"youtube-playback.png")
    passed = (all("moonlight" in row[0].lower() and not row[2] and not row[3] and row[4]
                  for row in (first,last)) and last[1]-first[1] > 2)
    return dict(status="passed" if passed else "failed", muted=True, trace=history, playback=[first,last])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="+", choices=("game","youtube"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    holo = Holo(RESULTS/"holo_processor")
    with sync_playwright() as pw:
        for task in args.tasks:
            output = OUT / (task+"-"+str(time.time_ns()))
            output.mkdir()
            report(task, status="testing", folder=output.name)
            chrome = pw.chromium.launch(channel="chrome", headless=True, args=["--mute-audio"])
            try:
                result = {"game":game, "youtube":youtube}[task](holo, chrome, output)
                report(task, folder=output.name, **result)
            except Exception as exc:
                report(task, folder=output.name, status="error", error=type(exc).__name__)
                print(type(exc).__name__, flush=True)
            finally:
                chrome.close()
