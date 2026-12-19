"""Request for another app than the target window: the brain must switch/open it.
usage: wrong_window.py haiku|live"""
import json, subprocess, sys, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / _d) for _d in ("nyx", "bench", "tests")]
REPO = Path(__file__).resolve().parents[2]
import v2_suite as S  # noqa: E402
import win32gui

brain = sys.argv[1]
rect = S.main_rect()
task = S.WebForm(); task.setup(rect)
goal = ("haiku: " if brain == "haiku" else "live: ") + "use the Calculator app to work out 12 times 7 and tell me the result"
try:
    cmd = [sys.executable, str(REPO / "nyx" / "v2_stream.py"), "--execute", "--status-stdout", "--hwnd", str(task.hwnd),
           "--display", ",".join(map(str, rect)), "--confirm", "auto", "--max-steps", "30", "--timeout", "180", "--goal-stdin"]
    p = subprocess.Popen(cmd, cwd=str(REPO), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        if line.startswith("@@ready"): break
    t0 = time.perf_counter(); p.stdin.write(goal + "\n"); p.stdin.flush(); out = {}
    for line in p.stdout:
        line = line.rstrip()
        if line.startswith("@@status"): print(f"  {time.perf_counter()-t0:5.1f}s {line[9:180]}", flush=True)
        elif line.startswith("{"): out = json.loads(line)
    p.wait()
    calc = []
    win32gui.EnumWindows(lambda h, _: calc.append(h) if win32gui.IsWindowVisible(h) and win32gui.GetWindowText(h) == "Calculator" else None, None)
    ok = "84" in (out.get("answer") or "") and bool(calc)
    print("RESULT", brain, ok, round(time.perf_counter()-t0,1), "s | calc windows", len(calc), "|", (out.get("answer") or "")[:150])
finally:
    task.teardown() if hasattr(task, "teardown") else None
