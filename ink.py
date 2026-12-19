"""Bounded desktop paths using a Windows synthetic pen, not posted mouse messages."""
import ctypes as c
import math
import time
from ctypes import wintypes as wt

import cv2
import numpy as np
import win32api
import win32gui as gui


class PointerInfo(c.Structure):
    _fields_ = [
        ("kind", wt.DWORD), ("id", wt.DWORD), ("frame", wt.DWORD), ("flags", wt.DWORD),
        ("device", wt.HANDLE), ("window", wt.HWND), ("pixel", wt.POINT), ("metric", wt.POINT),
        ("raw", wt.POINT), ("metric_raw", wt.POINT), ("time", wt.DWORD), ("history", wt.DWORD),
        ("data", wt.INT), ("keys", wt.DWORD), ("counter", c.c_uint64), ("change", wt.DWORD)
    ]


class PenInfo(c.Structure):
    _fields_ = [("pointer", PointerInfo), ("flags", wt.DWORD), ("mask", wt.DWORD),
                ("pressure", wt.DWORD), ("rotation", wt.DWORD), ("tilt_x", wt.INT), ("tilt_y", wt.INT)]


class InfoUnion(c.Union):
    _fields_ = [("pen", PenInfo), ("touch", c.c_byte * (c.sizeof(PointerInfo)+48))]


class Packet(c.Structure):
    _fields_ = [("kind", wt.DWORD), ("info", InfoUnion)]


PEN = 3
DOWN, UPDATE, UP = 0x10000, 0x20000, 0x40000
CONTACT = 0x2 | 0x4 | 0x10
user = c.WinDLL("user32", use_last_error=True)
user.CreateSyntheticPointerDevice.argtypes = [wt.DWORD, wt.DWORD, wt.DWORD]
user.CreateSyntheticPointerDevice.restype = wt.HANDLE
user.InjectSyntheticPointerInput.argtypes = [wt.HANDLE, c.POINTER(Packet), wt.DWORD]
user.DestroySyntheticPointerDevice.argtypes = [wt.HANDLE]
user.DestroySyntheticPointerDevice.restype = None


def inject(device, point, flags):
    packet = Packet(kind=PEN)
    pen = packet.info.pen
    pen.pointer.kind = PEN
    pen.pointer.id = 1
    pen.pointer.pixel = wt.POINT(*point)
    pen.pointer.flags = flags
    pen.mask = 1
    pen.pressure = 512 if flags & 4 else 0
    if not user.InjectSyntheticPointerInput(device, c.byref(packet), 1):
        raise c.WinError(c.get_last_error())


def draw(path, check, stop):
    device = user.CreateSyntheticPointerDevice(PEN, 1, 3)
    if not device:
        raise c.WinError(c.get_last_error())
    last = None
    try:
        for point in path:
            check(point)
            inject(device, point, (DOWN if last is None else UPDATE) | CONTACT)
            last = point
            # Windows Event.wait can round even a 3 ms delay up to 15.6 ms.
            time.sleep(.001)
            if stop.is_set():
                raise InterruptedError("Stopped during stroke")
    finally:
        try:
            if last is not None:
                inject(device, last, UP)
        finally:
            user.DestroySyntheticPointerDevice(device)


SHAPES = {"stroke", "curve", "circle", "ellipse", "drag"}


def parse(op, text):
    values = tuple(map(int, text.split()))
    count = len(values)
    if (not all(0 <= n <= 1000 for n in values) or
            (op == "drag" and count != 4) or
            (op == "stroke" and (count % 2 or not 4 <= count <= 128)) or
            (op == "curve" and count not in (6, 8)) or
            (op == "circle" and count != 3) or (op == "ellipse" and count != 4)):
        raise ValueError("Invalid path: use normalized 0..1000 coordinates and complete points")
    return values


def path(op, values, monitor):
    w, h = monitor["width"]-1, monitor["height"]-1
    scale = np.array([w, h])/1000
    if op in ("circle", "ellipse"):
        center = values[:2]*scale
        radii = (values[2]*min(w,h)/1000 if op == "circle" else values[2:]*scale)
        if np.min(radii) < 1:
            raise ValueError("Radius too small")
        t = np.linspace(0, 2*math.pi, 97)
        points = center + np.column_stack((np.cos(t), np.sin(t)))*radii
        points[-1] = points[0]
    else:
        points = np.reshape(values, (-1, 2))*scale
        if op == "curve":
            t = np.linspace(0, 1, 65)[:, None]
            degree = len(points)-1
            points = sum(p*math.comb(degree, i)*t**i*(1-t)**(degree-i)
                         for i, p in enumerate(points))
    if np.any(points < 0) or np.any(points > [w, h]):
        raise ValueError("Stroke leaves primary screen")
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    length = lengths.sum()
    if not 2 <= length <= 6000:
        raise ValueError("Stroke length must be 2-6000 pixels")
    # Preserve corners while bounding the gap between consecutive pen updates.
    samples = [points[0]]
    for start, end, distance in zip(points, points[1:], lengths):
        samples.extend(np.linspace(start, end, math.ceil(distance/8)+1)[1:])
    pixels = np.rint(samples).astype(int) + [monitor["left"], monitor["top"]]
    return [tuple(map(int, p)) for i, p in enumerate(pixels) if i == 0 or np.any(p != pixels[i-1])]


def coverage(before, after, points):
    # Changes elsewhere (a clock, a toolbar refresh) are not a drawing receipt.
    delta = cv2.absdiff(before, after)[:, :, :3].max(axis=2)
    changed = cv2.dilate((delta > 24).astype(np.uint8), np.ones((9, 9), np.uint8))
    mask = np.zeros_like(changed)
    cv2.polylines(mask, [np.asarray(points, np.int32)], False, 1, 1)
    return float(changed[mask != 0].mean())


def execute(desk, target, paths, revision, result, *, drag=False):
    bounds = gui.GetWindowRect(target)
    child = gui.WindowFromPoint(paths[0][0])
    left, top = gui.ClientToScreen(target, (0, 0))
    _, _, width, height = gui.GetClientRect(target)

    def check(point):
        if (desk.stop.is_set() or desk.instruction_id != revision
                or win32api.GetAsyncKeyState(0x7B) & 0x8000
                or gui.GetForegroundWindow() != target or gui.GetWindowRect(target) != bounds
                or gui.WindowFromPoint(point) != child or gui.GetAncestor(child, 2) != target):
            raise InterruptedError("Stroke interrupted: input, focus or surface changed")

    for points in paths:
        for x, y in points:
            if not (left <= x < left+width and top <= y < top+height):
                raise ValueError("Keep the entire path inside the foreground client area")
            check((x, y))
    if not desk.execute:
        return
    if drag:
        draw(paths[0], check, desk.stop)
        result.update(strokes_sent=1, visual_change="drag", outcome="Check destination in next frame")
        return
    result["coverage"] = []
    for points in paths:
        xs, ys = zip(*points)
        x0, y0 = max(left, min(xs)-5), max(top, min(ys)-5)
        box = (x0, y0, min(left+width, max(xs)+6), min(top+height, max(ys)+6))
        local = [(x-x0, y-y0) for x, y in points]
        before = np.asarray(desk.capture.grab(box))
        draw(points, check, desk.stop)
        result["strokes_sent"] = result.get("strokes_sent", 0)+1
        for delay in (.045, .08, .15):
            desk.stop.wait(delay)
            check(points[-1])
            score = coverage(before, np.asarray(desk.capture.grab(box)), local)
            if score >= .75:
                break
        result["coverage"].append(round(score, 3))
        if score < .75:
            raise ValueError("Stroke not visible along its path. Stop and check the tool and canvas.")
    result["visual_change"] = "stroke"
