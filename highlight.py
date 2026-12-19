"""Skydive-style on-screen annotation: a glowing box and a short label drawn over any app.

Runs as its own process: click-through (WS_EX_TRANSPARENT), never activates, hidden from
screen capture so the agent's own video never sees it, and closes itself after `seconds`.

    python highlight.py LEFT TOP RIGHT BOTTOM SECONDS "label text"
"""
from __future__ import annotations

import ctypes as c
import sys
import time

import win32api
import win32con
import win32gui
from PIL import Image, ImageDraw, ImageFilter

from overlay import _Surface, _font

CLASS = "SlipstreamHighlight"
PAD = 28


def render(w: int, h: int, label: str, t: float) -> Image.Image:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    box = (PAD, PAD, w - PAD, h - PAD - (48 if label else 0))
    pulse = 0.75 + 0.25 * abs(((t * 1.2) % 2) - 1)
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(glow).rounded_rectangle(box, 14, outline=(64, 156, 255, int(200 * pulse)), width=10)
    img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(9)))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(box, 14, outline=(120, 190, 255, 255), width=4)
    if label:
        font = _font(26, 560)
        tw = int(d.textlength(label, font=font))
        lx = max(PAD, min(box[0], w - tw - 40 - PAD))
        ly = box[3] + 10
        d.rounded_rectangle((lx, ly, lx + tw + 32, ly + 40), 20, fill=(16, 18, 22, 235))
        d.text((lx + 16, ly + 6), label, font=font, fill=(255, 255, 255, 255))
    return img


def main() -> None:
    c.windll.user32.SetProcessDpiAwarenessContext(c.c_void_p(-4))
    l, t, r, b = (int(v) for v in sys.argv[1:5])
    seconds = float(sys.argv[5]) if len(sys.argv) > 5 else 4.0
    label = sys.argv[6] if len(sys.argv) > 6 else ""
    font_w = int(len(label) * 15 + 60)
    w = max(r - l, font_w) + 2 * PAD
    h = (b - t) + 2 * PAD + (48 if label else 0)
    pos = (l - PAD, t - PAD)
    surface = _Surface()
    t0 = time.perf_counter()

    def proc(hwnd, msg, wparam, lparam):
        if msg == win32con.WM_TIMER:
            el = time.perf_counter() - t0
            if el > seconds:
                win32gui.DestroyWindow(hwnd)
                return 0
            surface.blit(hwnd, render(w, h, label, el), pos)
            return 0
        if msg == win32con.WM_DESTROY:
            win32gui.PostQuitMessage(0)
            return 0
        return win32gui.DefWindowProc(hwnd, msg, wparam, lparam)

    wc = win32gui.WNDCLASS()
    wc.lpszClassName = CLASS
    wc.lpfnWndProc = proc
    wc.hInstance = win32api.GetModuleHandle(None)
    win32gui.RegisterClass(wc)
    ex = (win32con.WS_EX_LAYERED | win32con.WS_EX_TOPMOST | win32con.WS_EX_TOOLWINDOW
          | win32con.WS_EX_TRANSPARENT | 0x08000000)                     # click-through, no activate
    hwnd = win32gui.CreateWindowEx(ex, CLASS, "Slipstream highlight", win32con.WS_POPUP,
                                   pos[0], pos[1], w, h, 0, 0, wc.hInstance, None)
    c.windll.user32.SetWindowDisplayAffinity(hwnd, 0x11)                # WDA_EXCLUDEFROMCAPTURE
    surface.blit(hwnd, render(w, h, label, 0), pos)
    win32gui.ShowWindow(hwnd, win32con.SW_SHOWNOACTIVATE)
    c.windll.user32.SetTimer(hwnd, 1, 50, None)
    win32gui.PumpMessages()


if __name__ == "__main__":
    main()
