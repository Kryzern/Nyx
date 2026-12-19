"""Two requests through the bar's path on one window: 'haiku: <part 1>' then a short
follow-up with no prefix. The follow-up must stay on Haiku and know the first request."""
import json, subprocess, sys, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / _d) for _d in ("nyx", "bench", "tests")]
REPO = Path(__file__).resolve().parents[2]
import v2_suite as S  # noqa: E402

def ask(hwnd, rect, goal):
    cmd = [sys.executable, str(REPO / "nyx" / "v2_stream.py"), "--execute", "--status-stdout", "--hwnd", str(hwnd),
           "--display", ",".join(map(str, rect)), "--confirm", "auto", "--max-steps", "30", "--timeout", "200",
           "--goal-stdin"]
    p = subprocess.Popen(cmd, cwd=str(REPO), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        if line.startswith("@@ready"):
            break
    t0 = time.perf_counter()
    p.stdin.write(goal + "\n"); p.stdin.flush()
    last = None
    for line in p.stdout:
        line = line.rstrip()
        if line.startswith("@@status"):
            print(f"  {time.perf_counter()-t0:5.1f}s {line[9:200]}", flush=True)
        elif line.startswith("{"):
            last = json.loads(line)
    p.wait()
    return last

rect = S.main_rect()
task = S.WebForm(); task.setup(rect)
try:
    a = ask(task.hwnd, rect, "haiku: fill in the first name Ada and last name Lovelace, nothing else")
    print("1:", a.get("brain"), a.get("status"))
    b = ask(task.hwnd, rect, "now finish it")
    print("2:", b.get("brain"), b.get("status"), (b.get("answer") or "")[:200])
    print("CHECK", task.check({}))
finally:
    task.teardown() if hasattr(task, "teardown") else None
