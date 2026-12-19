"""Films Nyx inside Windows Sandbox for the launch video (queued as a "py:" job by
F:\\nyx-video\\tools\\film_host.py). For each shot it sets up the task's page, opens the real Nyx
bar with Ctrl+Space, types the request, presses Enter and waits until Nyx is done.

Writes results/film/<session>/shots.jsonl (wall-clock times of each submit and end, the run
folder) and trace.jsonl (every input Nyx sent, via SLIP_INPUT_TRACE).

    python scripts/sandbox/film.py SESSION shot,shot,...
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "nyx"), str(ROOT / "bench")]
ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))

SESSION = sys.argv[1] if len(sys.argv) > 1 else time.strftime("%Y%m%d-%H%M%S")
OUT = ROOT / "results" / "film" / SESSION
OUT.mkdir(parents=True, exist_ok=True)
os.environ["SLIP_INPUT_TRACE"] = str(OUT / "trace.jsonl")
os.environ.setdefault("SLIP_CHROME_SIZE", "3000x1860")
os.environ.setdefault("SLIP_CHROME_SCALE", "2")
os.environ.setdefault("SLIP_CHROME_LANG", "en-US")

import v2_suite as S                                      # noqa: E402  (after the env above)

# shot -> (suite task, what the user types into the bar)
SHOTS = {
    "youtube": ("yt-song", "play sandstorm by darude on youtube"),
    "excalidraw": ("excalidraw-flow", "make a flow chart explaining how a transformer works, simply"),
    "form": ("web-form", None),
    "store": ("web-store", "add the cheapest usb-c cable and a wireless mouse to my cart"),
    "everest": ("wiki-everest", "what year was mount everest first climbed?"),
    "2048": ("game-2048", "play this 2048 game until you hit 300 points"),
}


def log(**row) -> None:
    row["wall"] = time.time()
    with open(OUT / "shots.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


KEYEVENTF_KEYUP, KEYEVENTF_UNICODE = 0x2, 0x4


class KI(ctypes.Structure):
    _fields_ = [("wVk", ctypes.c_ushort), ("wScan", ctypes.c_ushort), ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong), ("dwExtraInfo", ctypes.c_size_t)]


class INPUT(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("ki", KI), ("pad", ctypes.c_byte * 32)]
    _anonymous_ = ("u",)
    _fields_ = [("type", ctypes.c_ulong), ("u", _U)]


def send(vk=0, scan=0, flags=0):
    i = INPUT(type=1); i.ki = KI(vk, scan, flags, 0, 0)
    ctypes.windll.user32.SendInput(1, ctypes.byref(i), ctypes.sizeof(INPUT))


def chord(*vks):
    for v in vks: send(vk=v)
    for v in reversed(vks): send(vk=v, flags=KEYEVENTF_KEYUP)


def type_like_a_person(text: str):
    for ch in text:
        send(scan=ord(ch), flags=KEYEVENTF_UNICODE); send(scan=ord(ch), flags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)
        time.sleep(0.055 if ch != " " else 0.09)


def launcher_size() -> int:
    p = ROOT / "results" / "launcher.log"
    return p.stat().st_size if p.exists() else 0


def wait_done(start: int, timeout: float) -> str:
    p = ROOT / "results" / "launcher.log"
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(0.5)
        try:
            with open(p, "rb") as f:
                f.seek(start); new = f.read().decode("utf-8", "replace")
        except OSError:
            continue
        for state in ('"state": "done"', '"state": "stopped"'):
            if state in new:
                return state.split('"')[3]
    return "timeout"


def newest_run() -> str:
    runs = sorted((p for p in (ROOT / "results" / "runs").glob("*") if p.is_dir()), key=lambda p: p.stat().st_mtime)
    return runs[-1].name if runs else ""


def main() -> None:
    names = (sys.argv[2] if len(sys.argv) > 2 else ",".join(SHOTS)).split(",")
    rect = S.main_rect()
    chord(0x1B)                                             # close the Start menu the sandbox opens with
    for exe in ("chrome.exe", "msedge.exe"):                # inside the throwaway sandbox only: a clean desk
        subprocess.run(["taskkill", "/IM", exe, "/F"], capture_output=True)
    time.sleep(1.5)
    time.sleep(1)
    log(event="session", rect=rect)
    for name in names:
        task_name, said = SHOTS[name]
        task = S.TASKS[task_name]()
        if name == "everest":                               # English results whatever the sandbox's IP says
            task.url = "https://www.google.com/?hl=en&gl=us"
        said = said or task.goal
        try:
            task.setup(rect)
            time.sleep(2.5)                                 # a calm first frame
            from v2_runtime import ensure_foreground
            ensure_foreground(task.hwnd)
            time.sleep(0.6)
            log(event="submit", shot=name, text=said)
            # The bar hides itself from capture while Nyx works; the video draws it from this log.
            run = S.run_stream(said, task.hwnd, rect, max_steps=task.max_steps, timeout=task.timeout,
                               confirm="auto", apps=getattr(task, "apps", ""))
            log(event="end", shot=name, state=run.get("status"), answer=str(run.get("answer") or "")[:300],
                run=newest_run())
            time.sleep(3.0)                                 # hold on the result
            try:
                ok, detail = task.check({"answer": ""})
            except Exception as e:
                ok, detail = None, repr(e)
            log(event="checked", shot=name, ok=ok, detail=str(detail)[:200])
        except Exception as e:
            log(event="error", shot=name, error=repr(e)[:300])
        finally:
            try:
                task.teardown()
            except Exception:
                pass
            time.sleep(1.5)
    log(event="finished")


if __name__ == "__main__":
    main()
