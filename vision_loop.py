"""The model sees its own hands: recent inputs drawn onto the video it is sent.

A person working a computer watches the pointer, the click and the letters appear; the
model only saw the screen and a JSON report about it, so it typed "BarbieenterBACKSPACE"
into a game, drew a box on top of another and repeated arrows it could not tell it had
drawn. Here every frame the MODEL receives (never the user's screen) carries:

- a ring per recent click (numbered in order), a line with an arrowhead per drag;
- a ghost pointer where it last acted;
- a caption strip listing what it typed and pressed, exactly as sent;
- a 2x zoom inset of the spot it last acted on (small text, thin lines, tile colours).

Marks fade out TRAIL_S seconds after the input, so a quiet screen is shown clean.
"""
from __future__ import annotations

import os
import time
from typing import Any, Sequence

TRAIL_S = 4.0
RING = (255, 0, 255)            # BGR magenta: rare in real UIs
INK = (255, 255, 255)
_POINT_OPS = ("clickpx", "doublepx", "rightpx", "tap", "focus")


class TimedList(list):
    """A list that remembers when each item was appended (DisplayDesk.sent)."""

    def __init__(self, *a: Any) -> None:
        super().__init__(*a)
        self.stamps: list[float] = [0.0] * len(self)

    def append(self, item: Any) -> None:            # noqa: D401 - list API
        super().append(item)
        self.stamps.append(time.monotonic())

    def recent(self, window_s: float = TRAIL_S, now: float | None = None) -> list[tuple[float, Any]]:
        now = time.monotonic() if now is None else now
        out = []
        for stamp, item in zip(reversed(self.stamps), reversed(self)):
            age = now - stamp
            if age > window_s:
                break
            out.append((age, item))
        return out[::-1]


def enabled() -> bool:
    return os.environ.get("SLIP_ANNOTATE", "0") == "1"   # off: no measured gain (host-video1 11/15 vs 13/15)


def _ascii(text: str) -> str:
    named = {"\n": "<Enter>", "\t": "<Tab>", "\b": "<Backspace>"}
    return "".join(named.get(c, c if 32 <= ord(c) < 127 else "?") for c in text)


def caption_lines(recent: Sequence[tuple[float, Any]], limit: int = 4) -> list[str]:
    """What it typed and pressed, oldest first, as literally as it was sent."""
    lines: list[str] = []
    for _, item in recent:
        op = item[0]
        if op == "type":
            lines.append(f'typed "{_ascii(str(item[1]))[:60]}"')
        elif op == "key":
            lines.append(f"pressed {_ascii(str(item[1]))[:30]}")
        elif op == "select_all":
            lines.append("selected the field's text")
        elif op == "scroll":
            lines.append(f"scrolled {'up' if int(item[1]) > 0 else 'down'}")
    return lines[-limit:]


def last_point(recent: Sequence[tuple[float, Any]]) -> tuple[int, int] | None:
    for _, item in reversed(recent):
        if item[0] in _POINT_OPS + ("movepx",):
            return int(item[1]), int(item[2])
        if item[0] == "dragpx":
            return int(item[3]), int(item[4])
    return None


def quiet_corner(img: Any, size: tuple[int, int], *, avoid: tuple[int, int] | None,
                 taken: tuple[int, int, int, int] | None, margin: int = 8) -> tuple[int, int]:
    """Top-left of the corner spot (size w x h) that covers the least: the plainest pixels,
    away from where the model just acted and not on another overlay."""
    import numpy as np
    h, w = img.shape[:2]
    bw, bh = size
    best, best_score = (margin, margin), None
    for x in (margin, w - bw - margin):
        for y in (margin + 90, (h - bh) // 2, h - bh - margin):   # +90: leave a title bar alone
            x, y = max(0, x), max(0, y)
            region = img[y:y + bh, x:x + bw]
            score = float(np.std(region)) if region.size else 1e9
            if avoid is not None and x - 40 <= avoid[0] <= x + bw + 40 and y - 40 <= avoid[1] <= y + bh + 40:
                score += 1e6
            if taken is not None and not (x + bw <= taken[0] or taken[2] <= x or y + bh <= taken[1] or taken[3] <= y):
                score += 1e6
            if best_score is None or score < best_score:
                best, best_score = (x, y), score
    return best


def annotate(jpeg: bytes, origin: tuple[int, int], recent: Sequence[tuple[float, Any]],
             *, quality: int = 85) -> bytes:
    """Draw the recent inputs onto the frame. origin = the frame's top-left in screen pixels."""
    if not recent:
        return jpeg
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jpeg
    clean = img.copy()
    h, w = img.shape[:2]
    ox, oy = origin

    def local(x: int, y: int) -> tuple[int, int]:
        return int(x - ox), int(y - oy)

    n = 0
    for age, item in recent:
        fade = max(0.35, 1.0 - age / TRAIL_S)
        colour = tuple(int(c * fade) for c in RING)
        op = item[0]
        if op in _POINT_OPS:
            n += 1
            p = local(item[1], item[2])
            cv2.circle(img, p, 13, colour, 3, cv2.LINE_AA)
            if op == "doublepx":
                cv2.circle(img, p, 19, colour, 2, cv2.LINE_AA)
            cv2.putText(img, str(n), (p[0] + 14, p[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, str(n), (p[0] + 14, p[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2, cv2.LINE_AA)
        elif op == "dragpx":
            a, b = local(item[1], item[2]), local(item[3], item[4])
            cv2.arrowedLine(img, a, b, colour, 3, cv2.LINE_AA, tipLength=0.08)
            cv2.circle(img, a, 6, colour, -1, cv2.LINE_AA)

    point = last_point(recent)
    if point is not None:
        px, py = local(*point)
        cursor = np.array([[px, py], [px, py + 20], [px + 5, py + 15], [px + 13, py + 15]], np.int32)
        cv2.fillPoly(img, [cursor], (0, 0, 0))
        cv2.polylines(img, [cursor], True, RING, 2, cv2.LINE_AA)
        # Zoom of where it acted (from the clean frame, so the zoom shows the page itself).
        zw, zh = min(180, w // 5), min(110, h // 8)
        x0 = min(max(0, px - zw // 2), max(0, w - zw))
        y0 = min(max(0, py - zh // 2), max(0, h - zh))
        patch = clean[y0:y0 + zh, x0:x0 + zw]
        if patch.size and w >= 600 and h >= 400:
            zoom = cv2.resize(patch, (patch.shape[1] * 2, patch.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
            zh2, zw2 = zoom.shape[:2]
            ix, iy = quiet_corner(clean, (zw2, zh2), avoid=(px, py), taken=None)
            img[iy:iy + zh2, ix:ix + zw2] = zoom
            cv2.rectangle(img, (ix - 2, iy - 2), (ix + zw2 + 1, iy + zh2 + 1), RING, 2)
            cv2.rectangle(img, (x0, y0), (x0 + zw, y0 + zh), RING, 1)
            cv2.putText(img, "zoom", (ix + 4, iy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, RING, 1, cv2.LINE_AA)
            zoom_box = (ix, iy, ix + zw2, iy + zh2)
        else:
            zoom_box = None
    else:
        zoom_box = None

    lines = caption_lines(recent)
    if lines:
        lh = 22
        box_w = min(w - 16, 12 + 11 * max(len(x) for x in lines))
        box_h = lh * len(lines) + 10
        cx, cy = quiet_corner(clean, (box_w, box_h), avoid=point, taken=zoom_box)
        overlay = img.copy()
        cv2.rectangle(overlay, (cx, cy), (cx + box_w, cy + box_h), (0, 0, 0), -1)
        img = cv2.addWeighted(overlay, 0.78, img, 0.22, 0)
        for i, line in enumerate(lines):
            cv2.putText(img, line, (cx + 6, cy + 18 + i * lh), cv2.FONT_HERSHEY_SIMPLEX, 0.55, INK, 1, cv2.LINE_AA)
    ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return data.tobytes() if ok else jpeg
