"""Real-task suite for the V2 agent: each task has an automatic ground-truth check.

Runs v2_agent.py as a subprocess per attempt, on the secondary display, and prints one
table: success rate, median wall time, median tokens. Nothing outside the sandbox folder
F:\\Slipstream\\results\\sandbox is created or changed; Calculator is reset by UIA; Paint is
closed without saving.

    .venv\\Scripts\\python.exe v2_bench.py --repeats 3
    .venv\\Scripts\\python.exe v2_bench.py --only explorer-folder,calc-add --repeats 5
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]

import argparse
import ctypes
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))

import win32con
import win32gui

from os_events import list_monitors
from v2_live_run import PaintTask, Uia, find_calculator, ink_pixels, open_calculator

ROOT = Path(__file__).resolve().parents[1]   # the repo (code in nyx/)
# Inside Windows Sandbox the Explorer tasks use a folder on the VM's own disk. The shared
# folder mapped in from the host is slow and keeps deleted folders "delete pending" while
# Explorer has them open, so the reset between tasks failed (FileExistsError) and Explorer's
# rename box opened late enough to lose the typed name ("New folder (2)").
_IN_VM = os.environ.get("USERNAME", "").lower() == "wdagutilityaccount"
SANDBOX = Path(os.environ.get("SLIP_TEST_DIR") or (r"C:\slip_tasks\sandbox" if _IN_VM else ROOT / "results" / "sandbox"))
PYTHON = sys.executable
RESULTS = ROOT / "results" / "v2_bench.jsonl"


def display_rect() -> tuple[int, int, int, int]:
    mon = next(m for m in list_monitors() if not m["primary"])
    return tuple(mon["rect"])


def run_agent(goal: str, rect, window: str, sandbox: bool, max_steps: int, arm: str = "ordered_jpeg",
              expect_text: str | None = None) -> dict:
    if arm == "stream":
        cmd = [PYTHON, str(ROOT / "nyx" / "v2_stream.py"), "--execute", "--window", window,
               "--display", ",".join(map(str, rect)), "--max-steps", str(max_steps), goal]
    else:
        cmd = [PYTHON, str(ROOT / "nyx" / "v2_agent.py"), "--execute", "--high-res", "--arm", arm, "--window", window,
               "--display", ",".join(map(str, rect)), "--max-steps", str(max_steps), goal]
    if sandbox:
        cmd[3:3] = ["--sandbox", str(SANDBOX)]
    if expect_text and arm == "stream":
        cmd[3:3] = ["--expect-text", expect_text]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=180)
    wall = time.perf_counter() - t0
    summary = {}
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("{"):
            try:
                summary = json.loads(line)
            except ValueError:
                pass
            break
    turns = [l for l in proc.stdout.splitlines() if l.startswith(("[turn", "[call"))]
    return dict(wall_s=round(wall, 1), status=summary.get("status", "crash"),
                tokens=summary.get("total_tokens"), turns=len(turns),
                tail=(proc.stdout + proc.stderr).strip().splitlines()[-3:])


# ---------------------------------------------------------------- Explorer tasks
def _cabinets() -> list[int]:
    out: list[int] = []
    win32gui.EnumWindows(lambda h, _: out.append(h) if win32gui.GetClassName(h) == "CabinetWClass"
                         and win32gui.IsWindowVisible(h) else None, None)
    return out


class ExplorerTask:
    window = "sandbox"
    sandbox = True

    def setup(self, rect) -> None:
        # A killed run can leave the folder half-deleted or open in Explorer: retry, then
        # clear what is left inside instead of failing the task with FileExistsError.
        for _ in range(5):
            shutil.rmtree(SANDBOX, ignore_errors=True)
            if not SANDBOX.exists():
                break
            time.sleep(0.5)
        SANDBOX.mkdir(parents=True, exist_ok=True)
        for child in SANDBOX.iterdir():
            shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)
        self.prepare()
        before = set(_cabinets())
        subprocess.Popen(["explorer.exe", str(SANDBOX)])
        for _ in range(40):
            time.sleep(0.25)
            new = [h for h in _cabinets() if h not in before]
            if new:
                break
        else:
            raise RuntimeError("Explorer window did not open")
        self.hwnd = new[0]
        win32gui.MoveWindow(self.hwnd, rect[0] + 40, rect[1] + 700, 1000, 760, True)
        time.sleep(0.8)

    def prepare(self) -> None:
        pass

    def teardown(self) -> None:
        if win32gui.IsWindow(self.hwnd):
            win32gui.PostMessage(self.hwnd, win32con.WM_CLOSE, 0, 0)
        time.sleep(0.5)

    def names(self) -> set[str]:
        return {p.name for p in SANDBOX.iterdir()}


class ExplorerFolder(ExplorerTask):
    name = "explorer-folder"
    expect_text = "SlipTest"
    goal = "In the File Explorer window, create a new folder in the current folder and name it SlipTest"

    def check(self) -> tuple[bool, str]:
        got = self.names()
        return got == {"SlipTest"} and (SANDBOX / "SlipTest").is_dir(), f"sandbox: {sorted(got)}"


class ExplorerRename(ExplorerTask):
    name = "explorer-rename"
    # .slipdata has no app: Enter on a selected sandbox file can never launch an editor
    # (live: Enter on notes.txt opened Notepad). Unknown extensions are always shown.
    expect_text = "report.slipdata"
    goal = "In the File Explorer window, rename the file notes.slipdata to report.slipdata"

    def prepare(self) -> None:
        (SANDBOX / "notes.slipdata").write_text("hello\n", encoding="utf8")

    def check(self) -> tuple[bool, str]:
        got = self.names()
        return got == {"report.slipdata"}, f"sandbox: {sorted(got)}"


class ExplorerMove(ExplorerTask):
    name = "explorer-move"
    goal = "In the File Explorer window, move the file photo.slipdata into the folder Archive"

    def prepare(self) -> None:
        (SANDBOX / "Archive").mkdir()
        (SANDBOX / "photo.slipdata").write_text("x\n", encoding="utf8")

    def check(self) -> tuple[bool, str]:
        inside = (SANDBOX / "Archive" / "photo.slipdata").is_file()
        return inside and self.names() == {"Archive"}, f"sandbox: {sorted(self.names())}, in Archive: {inside}"


# ---------------------------------------------------------------- Calculator tasks
class CalcTask:
    window = "Calculator"
    sandbox = False

    def setup(self, rect) -> None:
        self.hwnd = find_calculator() or open_calculator(rect)
        # Top of the display, clear of the apps the other tasks place below it (live: an
        # overlapping Calculator made the window fence refuse Explorer clicks, correctly).
        win32gui.MoveWindow(self.hwnd, rect[0] + 40, rect[1] + 20, 420, 640, True)
        time.sleep(0.3)
        self.uia = Uia(self.hwnd)
        for _ in range(2):
            self.uia.invoke("clearEntryButton")
        time.sleep(0.3)

    def teardown(self) -> None:
        self.uia.invoke("clearEntryButton")

    def check(self) -> tuple[bool, str]:
        text = self.uia.name("CalculatorResults")
        value = text.replace("Display is", "").strip().replace(",", "")
        return value == self.expected, text


CalcTask.expect_text = property(lambda self: f"Display is {self.expected}")


class CalcAdd(CalcTask):
    name = "calc-add"
    goal = "In the Calculator, compute 12 + 30 and show the result"
    expected = "42"


class CalcMul(CalcTask):
    name = "calc-mul"
    goal = "In the Calculator, compute 9 times 8 and show the result"
    expected = "72"


# ---------------------------------------------------------------- Paint task
class PaintLine:
    name = "paint-line"
    window = "Paint"
    sandbox = False
    goal = "In Paint, select the Pencil tool and draw a horizontal line across the middle of the canvas"

    def setup(self, rect) -> None:
        self.task = PaintTask()
        self.hwnd = self.task.open(rect)
        self.uia = Uia(self.hwnd)
        time.sleep(1.0)
        self.canvas = self.uia.rect("image")
        self.before = ink_pixels(self.canvas)

    def teardown(self) -> None:
        self.task.close(self.hwnd, self.uia)

    def check(self) -> tuple[bool, str]:
        added = ink_pixels(self.canvas) - self.before
        return added > 150, f"{added} new ink pixels"


TASKS = {t.name: t for t in (ExplorerFolder, ExplorerRename, ExplorerMove, CalcAdd, CalcMul, PaintLine)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--only", help="comma-separated task names")
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--arm", default="ordered_jpeg", choices=["ordered_jpeg", "persistent_video", "change_crop_overview", "stream"])
    args = ap.parse_args()
    names = args.only.split(",") if args.only else list(TASKS)
    rect = display_rect()
    calc = find_calculator()
    if calc:                                     # keep it out of the other apps' area
        win32gui.MoveWindow(calc, rect[0] + 40, rect[1] + 20, 420, 640, True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    table = []
    for name in names:
        rows = []
        for i in range(args.repeats):
            task = TASKS[name]()
            try:
                task.setup(rect)
                res = run_agent(task.goal, rect, task.window, task.sandbox, args.max_steps, args.arm,
                                getattr(task, "expect_text", None))
                time.sleep(0.5)
                ok, detail = task.check()
            except Exception as exc:
                res, ok, detail = dict(wall_s=None, status="setup_error", tokens=None, turns=0, tail=[]), False, repr(exc)
            finally:
                try:
                    task.teardown()
                except Exception:
                    pass
            row = dict(run=stamp, arm=args.arm, task=name, attempt=i + 1, ok=ok, detail=detail, **res)
            rows.append(row)
            with RESULTS.open("a", encoding="utf8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{name} #{i + 1}: {'PASS' if ok else 'FAIL'} | {res['status']} | {res['wall_s']} s | "
                  f"{res['turns']} turns | {res['tokens']} tok | {detail}", flush=True)
        walls = [r["wall_s"] for r in rows if r["ok"] and r["wall_s"]]
        toks = [r["tokens"] for r in rows if r["ok"] and r["tokens"]]
        table.append((name, sum(r["ok"] for r in rows), len(rows),
                      statistics.median(walls) if walls else None, statistics.median(toks) if toks else None))
    print("\nTASK               PASS   MEDIAN s (passes)   MEDIAN tokens")
    for name, ok, n, wall, tok in table:
        print(f"{name:18} {ok}/{n}    {wall if wall is not None else '-':>8}            {tok if tok is not None else '-'}")
    total_ok = sum(t[1] for t in table); total = sum(t[2] for t in table)
    print(f"OVERALL            {total_ok}/{total} = {100 * total_ok / max(1, total):.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
