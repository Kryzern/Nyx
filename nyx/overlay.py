"""Slipstream floating bar: sleek modern top pill with downward-expanding text,
60 fps refresh, Ctrl+Space summon/dismiss, and live full-duplex microphone toggle.

Run as its own process:
    python overlay.py --app              # interactive launcher bar (Ctrl+Space)
    python overlay.py <l> <t> <r> <b>    # standalone status card reading stdin JSON
"""
from __future__ import annotations

import ctypes as c
import json
import math
import sys
import threading
import time
from ctypes import wintypes as wt

import win32api
import win32con
import win32gui
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 720, 380
BAR_W, BAR_H = 560, 48
FONT_PATH = r"C:\Windows\Fonts\SegUIVar.ttf"
CLASS = "SlipstreamWorkingOverlay"
WM_APP_REDRAW = win32con.WM_APP + 1
WDA_EXCLUDEFROMCAPTURE = 0x11


def _font(size: int, weight: int = 500) -> ImageFont.FreeTypeFont:
    try:
        f = ImageFont.truetype(FONT_PATH, size)
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
        return f
    except Exception:
        return ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", size)


PILL_FONT = _font(16, 520)
TITLE_FONT = _font(15, 620)
CAPTION_FONT = _font(16, 460)
SMALL_FONT = _font(13, 500)


def _wrap_lines(text: str, font: ImageFont.FreeTypeFont, max_w: float, max_lines: int = 6) -> list[str]:
    """Word-wrap `text` into at most `max_lines` lines fitting within `max_w` pixels."""
    if not text:
        return []
    words = text.replace("\r", "").split()
    if not words:
        return []
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip() if cur else w
        if font.getlength(cand) <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
                if len(lines) >= max_lines:
                    break
            # Hard-break an extra-long single token if needed
            while len(w) > 1 and font.getlength(w) > max_w:
                cut = max(1, int(len(w) * max_w / max(1.0, font.getlength(w))))
                lines.append(w[:cut])
                w = w[cut:]
                if len(lines) >= max_lines:
                    w = ""
                    break
            cur = w
    if cur and len(lines) < max_lines:
        lines.append(cur)
    if len(lines) == max_lines and words:
        last = lines[-1]
        if font.getlength(last) > max_w:
            while last and font.getlength(last + "…") > max_w:
                last = last[:-1]
            lines[-1] = last + "…"
    return lines


def _draw_mic_icon(d: ImageDraw.ImageDraw, cx: float, cy: float, color, muted: bool = False) -> None:
    """Clean crisp vector microphone glyph."""
    # Capsule
    d.rounded_rectangle((cx - 3.5, cy - 8, cx + 3.5, cy + 1), radius=3.5, fill=color)
    # U-cradle
    d.arc((cx - 6.5, cy - 5, cx + 6.5, cy + 5), start=0, end=180, fill=color, width=2)
    # Stem & base
    d.line((cx, cy + 5, cx, cy + 8.5), fill=color, width=2)
    d.line((cx - 4, cy + 8.5, cx + 4, cy + 8.5), fill=color, width=2)
    if muted:
        d.line((cx - 7, cy - 7, cx + 7, cy + 7), fill=(150, 158, 175, 220), width=2)


def _draw_orb(d: ImageDraw.ImageDraw, cx: float, cy: float, t: float, state: str, voice: bool) -> None:
    """Compact glowing status orb inside the bar."""
    pulse = 0.5 + 0.5 * math.sin(t * (5.2 if (state == "working" or voice) else 2.2))
    if voice:
        core = (244, 63, 94, 255)       # vivid coral-red for live duplex mic
        halo = (244, 63, 94, int(55 + 65 * pulse))
    elif state == "working":
        core = (56, 189, 248, 255)      # crisp sky-cyan while acting
        halo = (56, 189, 248, int(50 + 65 * pulse))
    elif state == "done":
        core = (52, 211, 153, 255)      # emerald on done
        halo = (52, 211, 153, 55)
    elif state == "stopped":
        core = (251, 146, 60, 255)      # amber on stop
        halo = (251, 146, 60, 45)
    else:
        core = (96, 165, 250, 255)      # calm blue on idle
        halo = (96, 165, 250, int(35 + 25 * pulse))
    hr = 10 + 3.5 * pulse
    d.ellipse((cx - hr, cy - hr, cx + hr, cy + hr), fill=halo)
    d.ellipse((cx - 5.5, cy - 5.5, cx + 5.5, cy + 5.5), fill=core)
    d.ellipse((cx - 2.2, cy - 2.8, cx + 0.8, cy - 0.2), fill=(255, 255, 255, 190))


class Card:
    def __init__(self, rect):
        self.state = "working"
        self.caption = ""
        self.caption_at = time.perf_counter()
        self.stop_box = (0, 0, 0, 0)
        self.input_box = (0, 0, 0, 0)
        self.mic_box = (0, 0, 0, 0)
        self.input = ""
        self.editing = False
        self.voice_on = False
        self.hwnd = None
        self._cap_h = 0.0
        left, top, right, _ = rect
        self.pos = (left + (right - left - W) // 2, top + 10)

    STREAM_CPS = 160.0          # snappy streaming caption reveal

    def render(self, t: float) -> Image.Image:
        """Modern dark-glass floating pill with downward-expanding input & caption boxes."""
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)

        px = (W - BAR_W) // 2
        py = 10
        text_left = px + 44
        right_btns_w = 82 if (self.state == "working" or self.voice_on) else 48
        input_max_w = BAR_W - 44 - right_btns_w

        # Compute dynamic height for the top pill if the user typed multiple lines
        input_lines: list[str] = []
        if self.state == "idle" and self.input:
            input_lines = _wrap_lines(self.input, PILL_FONT, input_max_w, max_lines=4)
        line_h = 22
        ph = max(BAR_H, 24 + len(input_lines) * line_h) if len(input_lines) > 1 else BAR_H
        rad = 24 if ph == BAR_H else 18

        # Soft elevation shadow + sleek dark-glass pill
        d.rounded_rectangle((px - 2, py + 3, px + BAR_W + 2, py + ph + 5), radius=rad + 2, fill=(0, 0, 0, 75))
        border_col = (244, 63, 94, 150) if self.voice_on else (
            (56, 189, 248, 130) if self.state == "working" else (
                (255, 255, 255, 58) if self.editing else (255, 255, 255, 34)
            )
        )
        d.rounded_rectangle((px, py, px + BAR_W, py + ph), radius=rad,
                            fill=(15, 17, 23, 244), outline=border_col, width=1)

        # Status orb (vertically centered in top row)
        row_cy = py + BAR_H / 2
        _draw_orb(d, px + 24, row_cy, t, self.state, self.voice_on)

        # Mic button (always visible on the right!)
        mic_r = 15
        mic_cx = px + BAR_W - 24
        mic_cy = row_cy
        if self.voice_on:
            pulse = 0.5 + 0.5 * math.sin(t * 5.0)
            d.ellipse((mic_cx - mic_r - 3, mic_cy - mic_r - 3, mic_cx + mic_r + 3, mic_cy + mic_r + 3),
                      fill=(244, 63, 94, int(35 + 45 * pulse)))
            d.ellipse((mic_cx - mic_r, mic_cy - mic_r, mic_cx + mic_r, mic_cy + mic_r),
                      fill=(225, 29, 72, 245))
            _draw_mic_icon(d, mic_cx, mic_cy, (255, 255, 255, 255), muted=False)
        else:
            d.ellipse((mic_cx - mic_r, mic_cy - mic_r, mic_cx + mic_r, mic_cy + mic_r),
                      fill=(255, 255, 255, 16), outline=(255, 255, 255, 32), width=1)
            _draw_mic_icon(d, mic_cx, mic_cy, (186, 194, 210, 230), muted=True)
        self.mic_box = (int(mic_cx - mic_r - 3), int(mic_cy - mic_r - 3),
                        int(mic_cx + mic_r + 3), int(mic_cy + mic_r + 3))

        # Stop button (shown while working or voice active)
        if self.state == "working" or self.voice_on:
            sb_r = 14
            sb_cx = mic_cx - 36
            sb_cy = row_cy
            d.ellipse((sb_cx - sb_r, sb_cy - sb_r, sb_cx + sb_r, sb_cy + sb_r),
                      fill=(255, 255, 255, 22), outline=(255, 255, 255, 45), width=1)
            d.rounded_rectangle((sb_cx - 4.5, sb_cy - 4.5, sb_cx + 4.5, sb_cy + 4.5),
                                radius=1.5, fill=(248, 250, 252, 255))
            self.stop_box = (int(sb_cx - sb_r - 3), int(sb_cy - sb_r - 3),
                             int(sb_cx + sb_r + 3), int(sb_cy + sb_r + 3))
        else:
            self.stop_box = (0, 0, 0, 0)

        # Input text or live state label
        if self.state == "idle" and not self.voice_on:
            self.input_box = (px, py, int(mic_cx - mic_r - 6), py + ph)
            if input_lines:
                start_y = py + 13 if len(input_lines) > 1 else row_cy
                for idx, line in enumerate(input_lines):
                    ly = start_y + idx * line_h if len(input_lines) > 1 else row_cy
                    anchor = "lt" if len(input_lines) > 1 else "lm"
                    d.text((text_left, ly), line, font=PILL_FONT, fill=(243, 245, 249, 255), anchor=anchor)
                last_line = input_lines[-1]
                caret_x = text_left + PILL_FONT.getlength(last_line) + 2
                caret_y = (start_y + (len(input_lines) - 1) * line_h + 9) if len(input_lines) > 1 else row_cy
            else:
                hint = "Type a task and press Enter…" if self.editing else "Ask Slipstream…  (Ctrl+Space · click mic to talk)"
                d.text((text_left, row_cy), hint, font=PILL_FONT, fill=(136, 146, 166, 255), anchor="lm")
                caret_x, caret_y = text_left - 1, row_cy
            if self.editing and int(t * 2.2) % 2 == 0:
                d.rounded_rectangle((caret_x, caret_y - 9, caret_x + 2, caret_y + 9),
                                    radius=1, fill=(96, 165, 250, 255))
        else:
            self.input_box = (0, 0, 0, 0)
            if self.voice_on:
                label = "Listening · Speak anytime to interrupt"
                col = (253, 164, 175, 255)
            elif self.state == "working":
                label = "Working…"
                col = (186, 230, 253, 255)
            elif self.state == "done":
                label = "Done"
                col = (110, 231, 183, 255)
            else:
                label = "Stopped"
                col = (253, 186, 116, 255)
            d.text((text_left, row_cy), label, font=TITLE_FONT, fill=col, anchor="lm")

        # Downward-expanding black text box for status, live replies, and voice transcripts
        if self.caption:
            elapsed_chars = int((time.perf_counter() - self.caption_at) * self.STREAM_CPS) + 1
            visible_text = self.caption[:min(len(self.caption), elapsed_chars)]
            cap_pad_x, cap_pad_y = 18, 12
            cap_w = BAR_W
            cap_max_text_w = cap_w - cap_pad_x * 2
            lines = _wrap_lines(visible_text, CAPTION_FONT, cap_max_text_w, max_lines=9)
            if lines:
                cap_line_h = 22
                target_h = cap_pad_y * 2 + len(lines) * cap_line_h
                prev_h = self._cap_h or target_h
                # Snappy spring expansion downward
                self._cap_h = prev_h + (target_h - prev_h) * 0.45
                if abs(self._cap_h - target_h) < 0.8:
                    self._cap_h = float(target_h)
                ch = min(H - (py + ph + 14), max(40.0, self._cap_h))
                cx, cy = px, py + ph + 8
                cap_rad = 16
                d.rounded_rectangle((cx - 1, cy + 3, cx + cap_w + 1, cy + ch + 4),
                                    radius=cap_rad + 1, fill=(0, 0, 0, 70))
                d.rounded_rectangle((cx, cy, cx + cap_w, cy + ch), radius=cap_rad,
                                    fill=(10, 11, 15, 242), outline=(255, 255, 255, 28), width=1)
                for idx, line in enumerate(lines):
                    ly = cy + cap_pad_y + idx * cap_line_h
                    if ly + cap_line_h <= cy + ch + 4:
                        d.text((cx + cap_pad_x, ly), line, font=CAPTION_FONT,
                               fill=(238, 241, 247, 255), anchor="lt")
        else:
            self._cap_h = 0.0

        return img


class _Surface:
    """One premultiplied 32-bit DIB, reused for every frame."""

    def __init__(self) -> None:
        import struct
        vp = c.c_void_p
        self.gdi, self.user = c.windll.gdi32, c.windll.user32
        for fn, args, res in (("CreateCompatibleDC", [vp], vp), ("CreateDIBSection", [vp, c.c_char_p, c.c_uint, c.POINTER(vp), vp, c.c_uint], vp),
                              ("SelectObject", [vp, vp], vp)):
            f = getattr(self.gdi, fn); f.argtypes, f.restype = args, res
        self.user.GetDC.argtypes, self.user.GetDC.restype = [vp], vp
        self.user.ReleaseDC.argtypes = [vp, vp]
        self.user.UpdateLayeredWindow.argtypes = [vp, vp, vp, vp, vp, vp, c.c_uint, vp, c.c_uint]
        header = struct.pack("<IiiHHIIiiII", 40, W, -H, 1, 32, 0, 0, 0, 0, 0, 0) + b"\0" * 4
        self.screen = self.user.GetDC(None)
        self.dc = self.gdi.CreateCompatibleDC(self.screen)
        self.bits = vp()
        self.bmp = self.gdi.CreateDIBSection(self.dc, header, 0, c.byref(self.bits), None, 0)
        if not self.bmp:
            raise c.WinError()
        self.gdi.SelectObject(self.dc, self.bmp)

    def blit(self, hwnd: int, img: Image.Image, pos) -> None:
        arr = np.asarray(img, dtype=np.uint8)
        a = arr[:, :, 3:4].astype(np.uint16)
        premul = np.empty_like(arr)
        # Premultiplied BGRA in fast vectorized NumPy (~0.4 ms vs ~8 ms PIL ImageChops)
        premul[:, :, 0] = (arr[:, :, 2].astype(np.uint16) * a[:, :, 0] // 255).astype(np.uint8)
        premul[:, :, 1] = (arr[:, :, 1].astype(np.uint16) * a[:, :, 0] // 255).astype(np.uint8)
        premul[:, :, 2] = (arr[:, :, 0].astype(np.uint16) * a[:, :, 0] // 255).astype(np.uint8)
        premul[:, :, 3] = arr[:, :, 3]
        data = premul.tobytes()
        c.memmove(self.bits, data, len(data))

        class BLEND(c.Structure):
            _fields_ = [("op", c.c_ubyte), ("flags", c.c_ubyte), ("alpha", c.c_ubyte), ("fmt", c.c_ubyte)]
        blend = BLEND(0, 0, 255, 1)
        pt, size, src = wt.POINT(*pos), wt.SIZE(W, H), wt.POINT(0, 0)
        self.user.UpdateLayeredWindow(hwnd, self.screen, c.byref(pt), c.byref(size), self.dc,
                                      c.byref(src), 0, c.byref(blend), 2)


_SKIP_TARGET = {"CASCADIA_HOSTING_WINDOW_CLASS", "ConsoleWindowClass", "PseudoConsoleWindow", CLASS,
                "Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd", "Windows.UI.Core.CoreWindow"}


def pick_target(start: int) -> int | None:
    """The app the user means: the window that had focus, or the next real window under it.
    Terminals are never targets (the agent must not type into a console)."""
    user = c.windll.user32
    h = start
    for _ in range(200):
        if not h:
            return None
        cloaked = c.c_int(0)
        c.windll.dwmapi.DwmGetWindowAttribute(h, 14, c.byref(cloaked), 4)
        if (win32gui.IsWindowVisible(h) and not win32gui.IsIconic(h) and not cloaked.value
                and win32gui.GetWindowText(h) and win32gui.GetClassName(h) not in _SKIP_TARGET
                and not win32gui.GetWindow(h, 4)):          # owned popups are not apps
            return h
        h = user.GetWindow(h, 2)                            # GW_HWNDNEXT: next in z-order
    return None


def monitor_of(hwnd: int) -> tuple[int, int, int, int]:
    info = win32api.GetMonitorInfo(win32api.MonitorFromWindow(hwnd, 2))
    return tuple(info["Monitor"])


def _no_feedback():
    """STARTF_FORCEOFFFEEDBACK: starting the background agent must not show the busy cursor."""
    import subprocess
    si = subprocess.STARTUPINFO()
    si.dwFlags |= 0x80
    return si


class Launcher:
    """Idle: a task box. Enter runs v2_stream on the app that had focus; mic toggles full-duplex
    voice + barge-in; Ctrl+Space summons or dismisses the bar."""

    def __init__(self, card: "Card", hwnd: int) -> None:
        self.card, self.hwnd = card, hwnd
        self.target: int | None = None
        self.proc = None
        self.visible = True

    def allow_focus(self, on: bool) -> None:
        ex = win32gui.GetWindowLong(self.hwnd, win32con.GWL_EXSTYLE)
        ex = ex & ~0x08000000 if on else ex | 0x08000000          # WS_EX_NOACTIVATE
        win32gui.SetWindowLong(self.hwnd, win32con.GWL_EXSTYLE, ex)

    def _redraw(self) -> None:
        win32gui.PostMessage(self.hwnd, WM_APP_REDRAW, 0, 0)

    def show_bar(self) -> None:
        """Bring the Slipstream bar up and focus its input box, targeting the active app."""
        fg = c.windll.user32.GetForegroundWindow()
        if fg and fg != self.hwnd:
            self.target = pick_target(fg)
        self.visible = True
        win32gui.ShowWindow(self.hwnd, win32con.SW_SHOW)
        self.begin_typing(keep_target=True)
        self._redraw()

    def dismiss(self) -> None:
        """Hide the Slipstream bar and return focus to the previous app."""
        self.card.editing = False
        self._drop_warm()
        self.visible = False
        self.allow_focus(False)
        win32gui.ShowWindow(self.hwnd, win32con.SW_HIDE)
        if self.target and win32gui.IsWindow(self.target):
            c.windll.user32.SetForegroundWindow(self.target)

    def toggle_bar(self) -> None:
        """Ctrl+Space: summon the bar ready for input, or press again to dismiss it."""
        if not self.visible or not win32gui.IsWindowVisible(self.hwnd):
            self.show_bar()
            return
        if self.proc is not None:
            self.stop()
        self.dismiss()

    def begin_typing(self, *, keep_target: bool = False) -> None:
        if self.card.state not in ("idle", "done", "stopped") or self.card.voice_on:
            return
        if not keep_target:
            self.target = pick_target(c.windll.user32.GetForegroundWindow())
        self.card.state, self.card.editing = "idle", True
        self._prewarm(self.target or "desktop")
        self.allow_focus(True)
        c.windll.user32.SetForegroundWindow(self.hwnd)
        win32gui.SetFocus(self.hwnd)
        self._redraw()

    def on_char(self, ch: int) -> None:
        if not self.card.editing:
            return
        if ch == 13:
            self.submit()
        elif ch == 27:
            self.dismiss()
        elif ch == 8:
            self.card.input = self.card.input[:-1]
            self._redraw()
        elif ch == 22:                                            # ctrl+v
            try:
                import win32clipboard
                win32clipboard.OpenClipboard()
                self.card.input += win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT).replace("\n", " ")
                win32clipboard.CloseClipboard()
            except Exception:
                pass
            self._redraw()
        elif ch >= 32:
            self.card.input += chr(ch)
            self._redraw()

    def _cmd(self, target, voice: bool = False) -> list[str]:
        from pathlib import Path
        here = Path(__file__).resolve().parent
        rect = monitor_of(target if target != "desktop" else win32gui.FindWindow("Progman", None))
        return [sys.executable.replace("pythonw.exe", "python.exe"), str(here / "v2_stream.py"), "--execute",
                "--status-stdout", "--hwnd", str(target), "--display", ",".join(map(str, rect)),
                "--confirm", "countdown", "--max-steps", "200" if voice else "30",
                "--timeout", "900" if voice else "240", *(["--voice", "--speak"] if voice else [])]

    def _spawn(self, cmd: list[str]):
        import os
        import subprocess
        from pathlib import Path
        return subprocess.Popen(cmd, cwd=str(Path(__file__).resolve().parents[1]), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                                creationflags=0x08000000, startupinfo=_no_feedback())

    def _prewarm(self, target) -> None:
        """Start the agent while the user types: imports, capture and input hooks get ready
        (~1.5 s) so Enter goes straight to connecting and acting."""
        self._drop_warm()
        try:
            self.warm = (target, self._spawn(self._cmd(target) + ["--goal-stdin"]))
        except Exception:
            self.warm = None

    def _drop_warm(self) -> None:
        warm, self.warm = getattr(self, "warm", None), None
        if warm and warm[1].poll() is None:
            try:
                warm[1].stdin.write("\n")
                warm[1].stdin.flush()
            except Exception:
                warm[1].kill()

    def _give_back(self) -> None:
        self.allow_focus(False)
        if self.target and win32gui.IsWindow(self.target):
            c.windll.user32.SetForegroundWindow(self.target)

    def toggle_voice(self) -> None:
        """Mic button / Ctrl+Shift+Space: toggle full-duplex voice chat + barge-in mid-task."""
        if self.card.voice_on or self.proc is not None:
            self.card.voice_on = False
            self.stop()
            self._redraw()
            return
        self._drop_warm()
        self.card.editing = False
        self.allow_focus(False)
        fg = c.windll.user32.GetForegroundWindow()
        target = (self.target if (fg == self.hwnd and self.target and win32gui.IsWindow(self.target))
                  else pick_target(fg)) or "desktop"
        self.target = target if target != "desktop" else self.target
        self.visible = True
        self.card.voice_on = True
        win32gui.ShowWindow(self.hwnd, win32con.SW_SHOWNOACTIVATE)
        self.card.state = "working"
        self.card.caption, self.card.caption_at = "Live voice on — chat or ask me to switch tasks anytime", time.perf_counter()
        self._redraw()
        threading.Thread(target=self._run, args=("", target, True), daemon=True).start()

    def submit(self) -> None:
        goal = self.card.input.strip()
        self.card.editing = False
        if not goal:
            self._drop_warm()
            self._give_back()
            return
        target = self.target if self.target and win32gui.IsWindow(self.target) else None
        if target is None:
            target = "desktop"
        self._give_back()
        self.card.input = ""
        self.card.state = "working"
        where = "the desktop" if target == "desktop" else win32gui.GetWindowText(target)[:48]
        self.card.caption, self.card.caption_at = f"Working in {where}", time.perf_counter()
        self._redraw()
        threading.Thread(target=self._run, args=(goal, target, False), daemon=True).start()

    def _run(self, goal: str, target: int, voice: bool = False) -> None:
        from pathlib import Path
        here = Path(__file__).resolve().parent
        answer, status = "", "stopped"
        try:
            warm, self.warm = getattr(self, "warm", None), None
            if warm and not voice and warm[0] == target and warm[1].poll() is None:
                self.proc = warm[1]
                self.proc.stdin.write(goal.replace("\n", " ") + "\n")
                self.proc.stdin.flush()
            else:
                if warm and warm[1].poll() is None:
                    warm[1].kill()
                self.proc = self._spawn(self._cmd(target, voice) + [goal])
            log = open(here.parent / "results" / "launcher.log", "a", encoding="utf-8")
            log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {goal!r}\n")
            for line in self.proc.stdout:
                log.write(line)
                log.flush()
                if line.startswith("@@status "):
                    try:
                        msg = json.loads(line[9:])
                    except ValueError:
                        continue
                    if msg.get("caption") and msg.get("state") in ("working", "done"):
                        self.card.caption, self.card.caption_at = msg["caption"], time.perf_counter()
                        self._redraw()
                elif voice and line.startswith("[you] "):
                    self.card.caption, self.card.caption_at = "“" + line[6:].strip() + "”", time.perf_counter()
                    self._redraw()
                elif voice and line.startswith("[slipstream] "):
                    self.card.caption, self.card.caption_at = line[13:].strip(), time.perf_counter()
                    self._redraw()
                elif line.startswith("{") and '"status"' in line:
                    try:
                        out = json.loads(line)
                        status, answer = out.get("status", ""), out.get("answer", "")
                    except ValueError:
                        pass
            self.proc.wait()
            log.close()
        except Exception as exc:
            answer = f"Could not run: {exc}"
        finally:
            self.proc = None
            self.card.voice_on = False
        if self.card.state != "stopped":
            ok = status in ("done", "unverified")
            self.card.state = "done" if ok else "stopped"
            self.card.caption = answer or ("Done" if ok else f"Stopped: {status}")
            self.card.caption_at = time.perf_counter()
            self._redraw()
        time.sleep(1.8)
        if self.proc is None:
            self.card.state = "idle"
            self._redraw()

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write("stop\n")
                self.proc.stdin.flush()
            except Exception:
                pass


def main() -> None:
    c.windll.user32.SetProcessDpiAwarenessContext(c.c_void_p(-4))
    nums = [a for a in sys.argv[1:] if a.lstrip("-").isdigit()]
    if len(nums) >= 4:
        rect = tuple(int(v) for v in nums[:4])
    else:
        rect = tuple(win32api.GetMonitorInfo(win32api.MonitorFromPoint((0, 0), 1))["Monitor"])
    card = Card(rect)
    surface = _Surface()
    t0 = time.perf_counter()

    launcher_ref: list = []

    def proc(hwnd, msg, wparam, lparam):
        app = launcher_ref[0] if launcher_ref else None
        if msg == win32con.WM_MOUSEACTIVATE:
            return 3                                         # MA_NOACTIVATE
        if msg == win32con.WM_LBUTTONDOWN:
            x, y = win32api.LOWORD(lparam), win32api.HIWORD(lparam)
            l, t, r, b = card.mic_box
            if app and l <= x < r and t <= y < b:
                app.toggle_voice()
                return 0
            l, t, r, b = card.stop_box
            if l <= x < r and t <= y < b:
                if app:
                    app.card.voice_on = False
                    app.stop()
                else:
                    print("stop", flush=True)
                card.state, card.caption, card.caption_at = "stopped", "Stopped by you", time.perf_counter()
                win32gui.PostMessage(hwnd, WM_APP_REDRAW, 0, 0)
                return 0
            l, t, r, b = card.input_box
            if app and l <= x < r and t <= y < b:
                app.begin_typing()
            return 0
        if app and msg == 0x0312:                            # WM_HOTKEY
            if int(wparam) == 1:                             # Ctrl+Space: summon / dismiss bar
                app.toggle_bar()
            elif int(wparam) == 2:                           # Ctrl+Shift+Space: live duplex voice
                app.toggle_voice()
            return 0
        if app and msg == win32con.WM_CHAR:
            app.on_char(int(wparam))
            return 0
        if app and msg == win32con.WM_ACTIVATE and win32api.LOWORD(wparam) == 0:
            card.editing = False
            app.allow_focus(False)
            win32gui.PostMessage(hwnd, WM_APP_REDRAW, 0, 0)
            return 0
        if msg in (win32con.WM_TIMER, WM_APP_REDRAW):
            if not win32gui.IsWindowVisible(hwnd):
                return 0
            surface.blit(hwnd, card.render(time.perf_counter() - t0), card.pos)
            return 0
        if msg == win32con.WM_DESTROY:
            win32gui.PostQuitMessage(0)
            return 0
        return win32gui.DefWindowProc(hwnd, msg, wparam, lparam)

    wc = win32gui.WNDCLASS()
    wc.lpszClassName = CLASS
    wc.lpfnWndProc = proc
    wc.hCursor = win32gui.LoadCursor(0, win32con.IDC_ARROW)
    wc.hInstance = win32api.GetModuleHandle(None)
    win32gui.RegisterClass(wc)
    ex = (win32con.WS_EX_LAYERED | win32con.WS_EX_TOPMOST | win32con.WS_EX_TOOLWINDOW | 0x08000000)
    hwnd = win32gui.CreateWindowEx(ex, CLASS, "Slipstream working", win32con.WS_POPUP,
                                   card.pos[0], card.pos[1], W, H, 0, 0, wc.hInstance, None)
    card.hwnd = hwnd
    c.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
    surface.blit(hwnd, card.render(0), card.pos)
    win32gui.ShowWindow(hwnd, win32con.SW_SHOWNOACTIVATE)
    c.windll.user32.SetTimer(hwnd, 1, 16, None)              # ~60 fps buttery refresh

    def reader():
        for line in sys.stdin:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("quit"):
                win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
                return
            if "state" in msg:
                card.state = msg["state"]
            if "caption" in msg and msg["caption"] != card.caption:
                card.caption, card.caption_at = str(msg["caption"]), time.perf_counter()
            win32gui.PostMessage(hwnd, WM_APP_REDRAW, 0, 0)
        win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)

    if "--app" in sys.argv:
        app = Launcher(card, hwnd)
        card.state = "idle"
        launcher_ref.append(app)
        c.windll.user32.RegisterHotKey(hwnd, 1, 0x0002 | 0x4000, 0x20)           # Ctrl+Space: toggle bar
        c.windll.user32.RegisterHotKey(hwnd, 2, 0x0002 | 0x0004 | 0x4000, 0x20)  # Ctrl+Shift+Space: voice
    elif "--demo" in sys.argv:
        def demo():
            steps = ["Looking at the screen", "Clicking Address and search bar · Typing en.wikipedia.org/wiki/Tokyo",
                     "Pressing enter", "Reading the page", "Scrolling"]
            i = 0
            while True:
                if card.state == "stopped":
                    time.sleep(1.2)
                    win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
                    return
                card.caption, card.caption_at = steps[i % len(steps)], time.perf_counter()
                i += 1
                time.sleep(2.6)
        threading.Thread(target=demo, daemon=True).start()
    if "--app" not in sys.argv and "--demo" not in sys.argv:
        threading.Thread(target=reader, daemon=True).start()
    win32gui.PumpMessages()


if __name__ == "__main__":
    main()
