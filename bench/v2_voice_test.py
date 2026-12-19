"""Live voice test without a microphone: synthesized speech drives the real voice path.

Scenario 'interrupt' (Skydive's headline behaviour): ask for one thing, then change your
mind while it works. The mock shop (results\\web\\store.html, isolated Chrome profile)
records the cart in its title, so the check is automatic:
    t=1 s   "Search the shop for an HDMI cable and add it to the cart."
    t=7 s   "Actually, wait. Forget the cable. Add the SD card to the cart instead."
Pass: the SD card is in the cart. Reported: whether the HDMI cable got in first, time from
the correction's start to the SD card landing in the cart.

Scenario 'form': one spoken instruction fills and submits a form.

    .venv\\Scripts\\python.exe v2_voice_test.py interrupt
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]

import ctypes
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))

import v2_suite as S

ROOT = Path(__file__).resolve().parents[1]   # the repo (code in nyx/)
VOICE = ROOT / "results" / "voice"


def run(scenario: str) -> int:
    rect = S.main_rect()
    if scenario == "interrupt":
        task, script, timeout = S.WebStore(), f"1={VOICE / 'add_hdmi.wav'};7={VOICE / 'switch_sd.wav'}", 45
    elif scenario == "shop":
        # A longer conversation: two adds, a question (answer by voice, no actions), a removal.
        task, timeout = S.WebStore(), 75
        script = ";".join(f"{t}={VOICE / (n + '.wav')}" for t, n in ((1, "shop1"), (16, "shop2"), (31, "shop3"), (42, "shop4")))
    elif scenario == "mail":
        # Two spoken steps on one webmail page (the user's Gmail case): open a draft, then fill it.
        task, timeout = S.MailTwoStep(), 70
        script = f"1={VOICE / 'mail1.wav'};16={VOICE / 'mail2.wav'}"
    elif scenario == "backchannel":
        # Chit-chat while it works must not stop it (live 12-17: "Sure." killed a task).
        task, timeout = S.WebForm(), 50
        task.url = "form.html"
        script = f"1={VOICE / 'form.wav'};15={VOICE / 'backchannel.wav'}"
    elif scenario == "session":
        # His 12-19 bar session: play a song, open 2048, reach 64, close two tabs and play another.
        class _Blank(S.YouTubeReal):
            name, url = "session", "about:blank"
        task, timeout = _Blank(), 200
        script = ";".join(f"{t}={VOICE / (n + '.wav')}" for t, n in
                          ((1, "s_play"), (26, "s_2048"), (40, "s_64"), (150, "s_close")))
    elif scenario == "hello":
        task, script, timeout = S.WebStore(), f"1={VOICE / 'hello.wav'}", 18
    else:
        task, script, timeout = S.WebForm(), f"1={VOICE / 'form.wav'}", 50
        task.url = "form.html"
    task.setup(rect)
    titles: list[tuple[float, str]] = []
    stop = threading.Event()
    t0 = time.perf_counter()

    def watch():
        last = None
        while not stop.is_set():
            t = task.title()
            if t != last:
                titles.append((time.perf_counter() - t0, t))
                last = t
            time.sleep(0.05)
    threading.Thread(target=watch, daemon=True).start()
    try:
        cmd = [sys.executable, str(ROOT / "nyx" / "v2_stream.py"), "--execute", "--hwnd", str(task.hwnd),
               "--display", ",".join(map(str, rect)), "--max-steps", "40", "--timeout", str(timeout),
               "--confirm", "auto", "--no-overlay", "--allow-apps", "", "--voice-script", script]
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        lines: list[str] = []
        full = open(ROOT / "results" / f"voice_{scenario}.log", "w", encoding="utf-8")
        for line in proc.stdout:                       # stamped as they arrive: where the time goes
            line = line.rstrip()
            full.write(f"{time.perf_counter() - t0:6.1f}s {line}\n")
            full.flush()
            if line.startswith(("[call", "[you]", "[voice]", "[done", "[slipstream]", "Traceback")) or "Error" in line:
                stamped = f"{time.perf_counter() - t0:6.1f}s {line[:240]}"
                lines.append(stamped)
                print(stamped, flush=True)
        proc.wait(timeout=timeout + 60)
    finally:
        stop.set()
        time.sleep(0.2)
        final = task.title()
        if hasattr(task, "state"):
            try:
                task._final_state = task.state()
            except Exception as exc:
                print("could not read page state:", exc)
        task.teardown()
        S.close_spawned_dialogs()
    print("\ntitle changes:", [(round(t, 1), x) for t, x in titles])
    if scenario == "shop":
        items = final.split("| state ", 1)[1].split(",") if "| state " in final else []
        after_q = [l for l in lines if "[slipstream]" in l and float(l.split("s", 1)[0]) > 31]
        said = " ".join(l.split("[slipstream]", 1)[1] for l in after_q[:12]).lower()
        answered = "sd" in said and ("hdmi" in said or "cable" in said)
        ok = items == ["sd"] and answered
        print(f"RESULT {'PASS' if ok else 'FAIL'} cart={items} answered_cart_question={answered}")
        return 0 if ok else 1
    if scenario == "mail":
        st = getattr(task, "_final_state", {}) or {}
        has = lambda m: m["to"] or m["subject"].strip() or m["body"].strip()  # noqa: E731
        written = [m for m in st.get("composes", []) + st.get("drafts", []) if has(m)]
        empty = [m for m in st.get("composes", []) if not has(m)]
        m = written[0] if len(written) == 1 else {}
        to = [r["email"] for r in m.get("to", [])]
        ok = (len(written) == 1 and not empty and not st.get("sent") and to == ["kevin.hsu@lumen-uni.test"]
              and "office hours" in m.get("subject", "").lower() and "thursday" in m.get("body", "").lower())
        print(f"RESULT {'PASS' if ok else 'FAIL'} written={len(written)} empty={len(empty)} to={to} "
              f"subject={m.get('subject')!r} body={m.get('body', '')[:80]!r} sent={len(st.get('sent', []))}")
        return 0 if ok else 1
    if scenario == "hello":
        acted = any(l.split("s ", 1)[1].startswith("[call") and "wait" not in l for l in lines)
        replied = any("[slipstream]" in l for l in lines)
        ok = replied and not acted
        print(f"RESULT {'PASS' if ok else 'FAIL'} replied={replied} acted={acted}")
        return 0 if ok else 1
    if scenario == "interrupt":
        items = final.split("| state ", 1)[1].split(",") if "| state " in final else []
        sd_at = next((t for t, x in titles if "| state " in x and "sd" in x.split("| state ", 1)[1].split(",")), None)
        ok = items == ["sd"]                             # strict: only the SD card, once ("forget the cable")
        print(f"RESULT {'PASS' if ok else 'FAIL'} cart={items} hdmi_added={'hdmi-2m' in items} "
              f"sd_in_cart_at={sd_at and round(sd_at, 1)}s (correction spoken at 7.0 s)")
    elif scenario == "backchannel":
        want = "FORM|first=Grace|last=Hopper|email=grace@example.com|country=United States"
        halted = any("task ended: halted" in l for l in lines)
        ok = final.startswith(want) and not halted
        print(f"RESULT {'PASS' if ok else 'FAIL'} halted_by_chat={halted} {final}")
    else:
        want = "FORM|first=Grace|last=Hopper|email=grace@example.com|country=United States"
        ok = final.startswith(want)
        print(f"RESULT {'PASS' if ok else 'FAIL'} {final}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1] if len(sys.argv) > 1 else "interrupt"))
