"""Voice + planner without a mic: a synthesized request plays as speech; the planner must plan
while Live works, and the form must end up submitted."""
import os, subprocess, sys, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / _d) for _d in ("nyx", "bench", "tests")]
REPO = Path(__file__).resolve().parents[2]
import v2_suite as S  # noqa: E402
rect = S.main_rect()
task = S.WebForm(); task.setup(rect)
try:
    cmd = [sys.executable, str(REPO / "nyx" / "v2_stream.py"), "--execute", "--hwnd", str(task.hwnd), "--display",
           ",".join(map(str, rect)), "--confirm", "auto", "--no-overlay", "--max-steps", "40", "--timeout", "75",
           "--voice-script", f"2={REPO / 'results' / 'voice_test' / 'form.wav'}"]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "SLIP_PLANNER": sys.argv[1] if len(sys.argv) > 1 else "haiku"}
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=200)
    for l in (p.stdout + p.stderr).splitlines():
        if l.startswith(("[you]", "[planner]", "[call", "[done", "[voice]", "[slipstream]", "Traceback")) or "Error" in l:
            print(l[:200])
    print("CHECK", task.check({}), round(time.perf_counter() - t0, 1), "s")
finally:
    task.teardown() if hasattr(task, "teardown") else None
