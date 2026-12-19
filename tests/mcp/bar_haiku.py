"""The bar's path with the Haiku brain: v2_stream --status-stdout --goal-stdin, request typed as
'haiku: ...', on the mock form page. Prints the status lines the bar would show and the check."""
import json
import subprocess
import sys
import time

from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / _d) for _d in ("nyx", "bench", "tests")]
REPO = Path(__file__).resolve().parents[2]
import v2_suite as S  # noqa: E402

rect = S.main_rect()
task = S.WebForm()
task.setup(rect)
try:
    cmd = [sys.executable, str(REPO / "nyx" / "v2_stream.py"), "--execute", "--status-stdout", "--hwnd", str(task.hwnd),
           "--display", ",".join(map(str, rect)), "--confirm", "auto", "--max-steps", "30", "--timeout", "240",
           "--goal-stdin"]
    p = subprocess.Popen(cmd, cwd=str(REPO), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:                       # wait for the pre-warm
        if line.startswith("@@ready"):
            break
    t0 = time.perf_counter()
    p.stdin.write((sys.argv[1] if len(sys.argv) > 1 else "haiku: ") + task.goal + "\n")
    p.stdin.flush()
    for line in p.stdout:
        line = line.rstrip()
        if line.startswith("@@status") or line.startswith("{"):
            print(f"{time.perf_counter() - t0:6.1f}s {line[:220]}", flush=True)
    p.wait()
    ok, detail = task.check({})
    print("CHECK", ok, detail)
finally:
    task.teardown() if hasattr(task, "teardown") else None
