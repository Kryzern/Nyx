"""Nyx in web apps whose tools mostly have no accessible names: does its click land on the right one?

Nyx runs whole (Gemini Live decides, Nyx acts); the page logs every press and marks it against the tool's own rectangle.
Runs on the virtual monitor in a separate muted Chrome, in background mode, so nothing moves on the user's screen.

    python bench/toolbench.py --label base --env SLIP_NYX1=0
    python bench/toolbench.py --label nyx1 --env SLIP_NYX1=1        (needs forge/nyx1_server.py running)
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests")]

import argparse
import ast
import json
import os
import statistics
import time
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "toolbench"
APPS = "jspaint,minipaint,method,geogebra,piskel"
SKIP = {"close the on-screen keyboard", "open the flip and rotate window"}      # needed only as a step inside a longer task


def tasks() -> dict:
    """App addresses, steps and the page search from nyx1_tasks.py, without its model imports."""
    src = (Path(__file__).with_name("nyx1_tasks.py")).read_text(encoding="utf8")
    keep = [n for n in ast.parse(src).body if isinstance(n, ast.Assign) and any(
        getattr(t, "id", getattr(getattr(t, "elts", [None])[0], "id", "")) in ("C", "TASKS", "FRESH", "FIND") for t in n.targets)]
    space: dict = {"json": json}
    exec(compile(ast.Module(keep, []), "nyx1_tasks", "exec"), space)
    return space


WATCH = """(()=>{const b=%s;window.__press=[];window.addEventListener('pointerdown',e=>{
 window.__press.push([Math.round(e.clientX),Math.round(e.clientY),b.some(r=>e.clientX>=r[0]&&e.clientX<=r[2]&&e.clientY>=r[1]&&e.clientY<=r[3])])},true);return 1})()"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="base")
    ap.add_argument("--apps", default=APPS)
    ap.add_argument("--only", default="", help="words a step must contain")
    ap.add_argument("--env", action="append", default=[])
    args = ap.parse_args()
    os.environ.setdefault("SLIP_BACKGROUND", "1")
    for kv in args.env:
        k, _, v = kv.partition("=")
        os.environ[k.strip()] = v
    import v2_suite as S
    space = tasks()
    find, apps = space["FIND"], {**space["TASKS"], **space["FRESH"]}
    rect, stop, chrome = S.main_rect(), S._background_guards(), S.SharedChrome
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        browser = chrome.get(rect)
        for app in args.apps.split(","):
            url, steps = apps[app]
            for step in steps:
                if step[0] != space["C"] or step[1] in SKIP or args.only not in step[1]:
                    continue
                say, want = step[1], step[2]
                try:
                    chrome.navigate("about:blank")
                    chrome.navigate(url)
                except Exception:                           # "Leave this page?" holds the tab: start a clean window
                    chrome.quit()
                    browser = chrome.get(rect)
                    chrome.navigate(url)
                boxes, end = [], time.time() + 25
                while time.time() < end and not boxes:
                    time.sleep(.7)
                    try:
                        boxes = json.loads(chrome.eval(find % json.dumps(want)) or "[]")
                    except Exception:
                        boxes = []
                if not boxes:
                    print("GONE", app, "|", say, flush=True)
                    continue
                time.sleep(1.5)
                try:
                    boxes = json.loads(chrome.eval(find % json.dumps(want)) or "[]") or boxes
                except Exception as e:                      # the page is busy: skip the step in both arms, keep the run
                    print("BUSY", app, "|", say, repr(e)[:60], flush=True)
                    continue
                chrome.eval(WATCH % json.dumps([b[:4] for b in boxes]))
                goal = f"{say[0].upper()}{say[1:]}. One click is enough; then call done."
                run = S.run_stream(goal, browser.hwnd, rect, max_steps=5, timeout=45, confirm="auto")
                press = json.loads(chrome.eval("JSON.stringify(window.__press||[])") or "[]")
                row = dict(label=args.label, app=app, say=say, first=bool(press and press[0][2]), any=any(p[2] for p in press),
                           last=bool(press and press[-1][2]), press=press, box=[b[:5] for b in boxes[:3]],
                           wall_s=run["wall_s"], calls=run["calls"], status=run["status"], answer=str(run["answer"])[:200],
                           log=run["log"][-14:], ts=time.time())
                rows.append(row)
                with (OUT / f"{args.label}.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print("RIGHT" if row["first"] else "later" if row["any"] else "WRONG" if press else "NONE ", app, "|", say,
                      "| presses", len(press), "|", run["wall_s"], "s |", run["status"], flush=True)
    finally:
        chrome.quit()
        stop()
    if rows:
        print(f"ALL {args.label}: first click right {sum(r['first'] for r in rows)} of {len(rows)}, right at some point "
              f"{sum(r['any'] for r in rows)}, no click {sum(not r['press'] for r in rows)}, median {statistics.median(r['wall_s'] for r in rows)} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
