"""Aim help where an app exposes no controls (games, GL windows): snap a click onto the
slot / icon / button that is actually drawn there, check afterwards whether the click
changed anything, and calibrate first-person camera turns.

Live (Minecraft, custom texture pack): inventory clicks aimed from a downscaled video frame
landed a slot off. Windows' control list is empty for such windows, so this works on the
real full-resolution pixels instead. Deliberately conservative: it only runs on windows
that expose no UI Automation children, and it never moves a click onto something big
(an inventory panel), only onto slot-sized boxes and item-sized blobs.
"""
from __future__ import annotations

import numpy as np

SNAP_RADIUS = 60          # px: how far a click may be pulled (model aim error is ~35-70 px)
MIN_BOX, MAX_BOX = 18, 320
MAX_CONTAINER = 1400


def grab(cx: int, cy: int, r: int) -> tuple[np.ndarray, int, int] | None:
    """BGR pixels of the square of radius r around (cx, cy), and its top-left on screen."""
    try:
        import mss
        with mss.mss() as sct:
            box = {"left": int(cx - r), "top": int(cy - r), "width": 2 * r, "height": 2 * r}
            img = np.asarray(sct.grab(box))[:, :, :3].copy()
        return img, box["left"], box["top"]
    except Exception:
        return None


def candidates(img: np.ndarray):
    """(boxes, containers, blobs) as x, y, w, h inside img. Boxes: outlined rectangles up to
    slot size; containers: bigger outlined panels and fields; blobs: things that stand out
    from the local background (items, icons)."""
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    boxes, containers = [], []
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < MIN_BOX or h < MIN_BOX:
            continue
        approx = cv2.approxPolyDP(c, 0.04 * cv2.arcLength(c, True), True)
        if len(approx) != 4 or cv2.contourArea(c) < 0.6 * w * h:
            continue
        if w <= MAX_BOX and h <= MAX_BOX and 0.6 <= w / h <= 1.7:
            boxes.append((x, y, w, h))
        elif w <= MAX_CONTAINER and h <= MAX_CONTAINER:
            containers.append((x, y, w, h))
    boxes, containers = _dedupe(boxes), _dedupe(containers)

    bg = np.median(img.reshape(-1, 3), axis=0)
    diff = np.abs(img.astype(np.int16) - bg.astype(np.int16)).sum(axis=2)
    mask = (diff > 70).astype(np.uint8)
    k = max(3, int(round(min(img.shape[:2]) / 120)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))   # drop thin outlines
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    blobs = [(int(x), int(y), int(w), int(h)) for x, y, w, h, area in stats[1:]
             if 10 <= w <= MAX_BOX and 10 <= h <= MAX_BOX and area >= 0.25 * w * h]
    return boxes, containers, blobs


def _dedupe(boxes):
    out = []
    for b in sorted(boxes, key=lambda b: b[2] * b[3]):
        if not any(abs(b[0] - o[0]) < 6 and abs(b[1] - o[1]) < 6 and abs(b[2] - o[2]) < 10 for o in out):
            out.append(b)
    return out


def _inside(b, px, py):
    return b[0] <= px < b[0] + b[2] and b[1] <= py < b[1] + b[3]


def _centre(b):
    return (b[0] + b[2] // 2, b[1] + b[3] // 2)


def snap_in_image(img: np.ndarray, px: int, py: int, radius: int = SNAP_RADIUS) -> tuple[int, int] | None:
    """Where in img a click at (px, py) should land, or None to leave it alone.

    Rules, most specific first: on an item -> its centre; inside a slot-sized box -> the item
    in it, else the box centre if it is a normal slot size (not a big multi-slot area);
    near an item or slot -> the nearest, but never across the edge of the panel or field the
    click is in."""
    boxes, containers, blobs = candidates(img)
    # a box holding several items or much bigger than the typical slot is an area, not a slot
    sizes = sorted(max(b[2], b[3]) for b in boxes)
    slot = sizes[len(sizes) // 2] if sizes else None
    is_slot = lambda b: slot is not None and max(b[2], b[3]) <= 1.35 * slot and \
        sum(1 for o in blobs if _inside(b, *_centre(o))) <= 1
    areas = [b for b in boxes if not is_slot(b)]
    slots = [b for b in boxes if is_slot(b)]

    hit = [b for b in blobs if _inside(b, px, py)]
    if hit:
        return _centre(min(hit, key=lambda b: b[2] * b[3]))
    hit = [b for b in slots if _inside(b, px, py)]
    if hit:
        s = min(hit, key=lambda b: b[2] * b[3])
        inner = [o for o in blobs if _inside(s, *_centre(o))]
        return _centre(inner[0]) if inner else _centre(s)
    # don't pull a click out of the field / panel / area it is in
    frame = [b for b in containers + areas if _inside(b, px, py)]
    frame = min(frame, key=lambda b: b[2] * b[3]) if frame else None
    best, best_d = None, radius + 1
    for b in slots + blobs:
        c = _centre(b)
        if frame is not None and not _inside(frame, *c):
            continue
        dx = max(b[0] - px, 0, px - (b[0] + b[2] - 1))
        dy = max(b[1] - py, 0, py - (b[1] + b[3] - 1))
        d = (dx * dx + dy * dy) ** 0.5
        if d < best_d:
            best, best_d = b, d
    return _centre(best) if best is not None else None


def opaque_surface(pt: tuple[int, int]) -> bool:
    """True when the window under the point exposes no UI Automation children (a game or
    GL surface), so there is no control list to aim with."""
    try:
        import comtypes.client
        import win32gui
        top = win32gui.GetAncestor(win32gui.WindowFromPoint((int(pt[0]), int(pt[1]))), 2)
        if not top or win32gui.GetClassName(top) == "SlipstreamRustHud":
            return False
        lib = comtypes.client.GetModule("UIAutomationCore.dll")
        auto = comtypes.client.CreateObject(lib.CUIAutomation, interface=lib.IUIAutomation)
        el = auto.ElementFromPoint(lib.tagPOINT(int(pt[0]), int(pt[1])))
        if not el or el.CurrentControlType not in (50032, 50033):     # Window / Pane only
            return False
        # The deepest element under the point is the bare window or an empty pane: nothing
        # there is described to Windows. (Live: Minecraft's title-bar buttons are children,
        # so "has no children at all" wrongly ruled it out.)
        if el.CurrentNativeWindowHandle == top:
            return True
        return not auto.ControlViewWalker.GetFirstChildElement(el)
    except Exception:
        return False


def snap_on_screen(pt: tuple[int, int]) -> tuple[int, int]:
    r = SNAP_RADIUS + MAX_BOX
    g = grab(pt[0], pt[1], r)
    if g is None:
        return pt
    img, left, top = g
    s = snap_in_image(img, pt[0] - left, pt[1] - top)
    return (left + s[0], top + s[1]) if s else pt


def patch_changed(before: np.ndarray | None, after: np.ndarray | None) -> bool | None:
    """Did anything visibly change in a small patch? None when unknown."""
    if before is None or after is None or before.shape != after.shape:
        return None
    d = np.abs(before.astype(np.int16) - after.astype(np.int16)).sum(axis=2)
    return bool((d > 60).mean() > 0.02)


# ---- first-person camera: how far the picture moves per unit of mouse movement
_turn_gain: float | None = None


def measure_shift(before: np.ndarray, after: np.ndarray) -> tuple[float, float] | None:
    import cv2
    a = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY).astype(np.float32)
    (sx, sy), resp = cv2.phaseCorrelate(a, b)
    return (sx, sy) if resp > 0.05 else None


def turn_gain() -> float | None:
    return _turn_gain


def set_turn_gain(g: float) -> None:
    global _turn_gain
    _turn_gain = g
