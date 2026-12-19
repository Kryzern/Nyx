"""Sandbox probe: does an Excalidraw shapes paste land? (12-19: it didn't while filming.)
Writes results/film/paste_probe.txt."""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "nyx"), str(ROOT / "bench")]
import ctypes
ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
os.environ.setdefault("SLIP_CHROME_SIZE", "3000x1860"); os.environ.setdefault("SLIP_CHROME_SCALE", "2")
import v2_suite as S, diagram_paste as D
import win32clipboard, win32gui
out = ROOT / "results" / "film" / "paste_probe.txt"
lines = []
def say(*a):
    lines.append(" ".join(map(str, a))); out.write_text("\n".join(lines), encoding="utf-8")

from film import chord          # same SendInput helpers
rect = S.main_rect()
task = S.TASKS["excalidraw-flow"](); task.setup(rect); time.sleep(3)
from v2_runtime import ensure_foreground, _mouse_events, _send_input
ensure_foreground(task.hwnd)
l, t, r, b = win32gui.GetWindowRect(task.hwnd)
spot = (l + (r - l) // 5, t + (b - t) * 3 // 4)        # empty canvas, away from the welcome menu
_send_input(_mouse_events("clickpx", *spot)); time.sleep(0.6)
lay = D.layout({"nodes": [{"id": "a", "label": "Alpha"}, {"id": "b", "label": "Beta"}], "edges": [{"from": "a", "to": "b"}]})
txt = D.to_excalidraw(lay)
say("json chars", len(txt), txt[:120])
for attempt in range(3):
    D._set_clipboard(text=txt)
    win32clipboard.OpenClipboard(); back = win32clipboard.GetClipboardData(win32clipboard.CF_UNICODETEXT); win32clipboard.CloseClipboard()
    say("clipboard readback ok", back == txt)
    time.sleep(0.3 + attempt)
    chord(0x11, 0x56)                                 # ctrl+v
    time.sleep(2.5)
    ok, detail = task.check({"answer": ""})
    say("attempt", attempt, "->", detail)
    from PIL import ImageGrab
    ImageGrab.grab().save(str(out.with_name(f"paste_probe_{attempt}.jpg")))
    if "shapes=0" not in str(detail):
        break
# a plain text paste, for comparison: Excalidraw makes a text element from plain text
D._set_clipboard(text="hello plain text"); time.sleep(0.5); chord(0x11, 0x56); time.sleep(2)
say("plain text ->", task.check({"answer": ""})[1])
ImageGrab.grab().save(str(out.with_name("paste_probe_text.jpg")))
say("focus", win32gui.GetWindowText(win32gui.GetForegroundWindow()))
task.teardown()
say("done")
