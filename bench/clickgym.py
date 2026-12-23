"""Click Gym: how well does the agent hit things? One target per trial among distractors,
six kinds (named buttons, labelled checkboxes, unnamed icons, tiny dots, shapes drawn on a
canvas, grid squares). Every click is logged by the page with hit/miss and pixel distance
from the target's centre. Results go to results/clickgym.jsonl and a table is printed.

    python clickgym.py [--trials-per-kind 5] [--kinds icon,grid,...] [--label name]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import win32con
import win32gui

ROOT = Path(__file__).resolve().parents[1]   # the repo (code in nyx/)
sys.path.insert(0, str(ROOT))
import v2_suite as S                                     # noqa: E402

PORT = 9334
OUT = ROOT / "results" / "clickgym.jsonl"
KINDS = ["button", "checkbox", "icon", "tiny", "canvas", "grid"]


def cdp(method: str, params: dict):
    from websockets.sync.client import connect
    pages = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json", timeout=3).read())
    page = next(p for p in pages if p.get("type") == "page" and "clickgym" in p.get("url", ""))
    with connect(page["webSocketDebuggerUrl"], max_size=2 ** 24, open_timeout=5) as ws:
        ws.send(json.dumps({"id": 1, "method": method, "params": params}))
        while True:
            msg = json.loads(ws.recv(timeout=8))
            if msg.get("id") == 1:
                return msg.get("result", {})


def page_eval(expr: str):
    return cdp("Runtime.evaluate", {"expression": expr, "returnByValue": True}).get("result", {}).get("value")


def open_chrome(rect) -> int:
    before = set(S._chrome_windows())
    url = (S.WEB / "clickgym.html").as_uri() + "?kind=button&seed=1"
    subprocess.Popen([S.CHROME, f"--user-data-dir={S.PROFILE}", "--no-first-run", "--no-default-browser-check",
                      "--disable-session-crashed-bubble", "--hide-crash-restore-bubble", "--new-window", f"--remote-debugging-port={PORT}",
                      *S.CHROME_PAINT_FLAGS, *S.chrome_geometry(rect), url])
    # Pick the window that actually shows the gym: Chrome briefly opens a blank helper
    # window first (live: the gym targeted it and every click was refused).
    for _ in range(80):
        time.sleep(0.25)
        new = [h for h in S._chrome_windows() if h not in before and win32gui.IsWindow(h)
               and win32gui.GetWindowText(h).startswith("Click Gym")]
        if new:
            time.sleep(1.0)
            return new[0]
    raise RuntimeError("Click Gym window did not appear")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials-per-kind", type=int, default=5)
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--label", default="gym")
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--env", action="append", default=[], help="K=V for the agent (A/B switches)")
    args = ap.parse_args()
    for kv in args.env:
        k, _, v = kv.partition("=")
        os.environ[k.strip()] = v
    rect = S.main_rect()
    stop = S._background_guards()                # SLIP_BACKGROUND=1: never take the user's foreground
    hwnd = open_chrome(rect)
    rows = []
    try:
        for kind in args.kinds.split(","):
            for t in range(args.trials_per_kind):
                seed = args.seed0 + t * 7919 + KINDS.index(kind) * 31
                url = (S.WEB / "clickgym.html").as_uri() + f"?kind={kind}&seed={seed}"
                cdp("Page.navigate", {"url": url})
                time.sleep(1.2)
                gym = page_eval("JSON.stringify(Object.assign(window.__gym, {scr: [window.screenX + (outerWidth - innerWidth) / 2, "
                                "window.screenY + (outerHeight - innerHeight) - (outerWidth - innerWidth) / 2, devicePixelRatio]}))")
                gym = json.loads(gym) if gym else {}
                goal = f"Click {gym.get('desc')} once, then call done."
                from v2_runtime import ensure_foreground
                if not win32gui.GetWindowText(hwnd).startswith("Click Gym"):
                    raise RuntimeError(f"gym window lost: {win32gui.GetWindowText(hwnd)!r}")
                ensure_foreground(hwnd)
                run = S.run_stream(goal, hwnd, rect, max_steps=4, timeout=40, confirm="auto")
                got = json.loads(page_eval("JSON.stringify(window.__gym)") or "{}")
                clicks = got.get("clicks", [])
                first = clicks[0] if clicks else None
                row = dict(label=args.label, kind=kind, seed=seed, desc=gym.get("desc"),
                           size=round(max(gym["target"]["w"], gym["target"]["h"])) if gym.get("target") else None,
                           first_hit=bool(first and first["hit"]), any_hit=any(c["hit"] for c in clicks),
                           first_dist=first["dist"] if first else None, n_clicks=len(clicks),
                           wall_s=run["wall_s"], calls=run["calls"], status=run["status"], think_ms=run["think_ms"],
                           log=run["log"][-10:], scr=gym.get("scr"), target=gym.get("target"),
                           clicks=clicks)
                rows.append(row)
                with OUT.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                mark = "HIT " if row["first_hit"] else ("late" if row["any_hit"] else "MISS")
                print(f"{mark} {kind:8s} size={row['size']:>4} dist={row['first_dist']} clicks={row['n_clicks']} "
                      f"{row['wall_s']:>5}s  {row['desc']}", flush=True)
    finally:
        stop()
        if win32gui.IsWindow(hwnd):
            win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
    print("\nkind       first-click hits   any hit   median dist   median time")
    for kind in args.kinds.split(","):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        ds = sorted(r["first_dist"] for r in rs if r["first_dist"] is not None)
        ws = sorted(r["wall_s"] for r in rs)
        print(f"{kind:9s}  {sum(r['first_hit'] for r in rs)}/{len(rs):<16} {sum(r['any_hit'] for r in rs)}/{len(rs):<7} "
              f"{ds[len(ds)//2] if ds else '-':>8} px   {ws[len(ws)//2]:>8} s")
    total = len(rows)
    print(f"TOTAL first-click {sum(r['first_hit'] for r in rows)}/{total}, any {sum(r['any_hit'] for r in rows)}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
