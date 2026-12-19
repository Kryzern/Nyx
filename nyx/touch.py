"""Synthetic TOUCH strokes: draw in apps that only accept real pointer input (WinUI Paint)
without moving the user's real cursor.

Measured live on this PC:
- a synthetic PEN stroke moves the real cursor (Windows moves it with the pen);
- posted mouse messages draw nothing in WinUI canvases;
- a synthetic TOUCH stroke draws, leaves the real cursor where it was, and works while
  another window has focus (the touch activates the target window);
- on the portrait secondary monitor (top edge at y=-255) touch landed exactly 255 px above
  the requested point, x exact. `touch_offset` corrects for the virtual desktop's origin.
"""
from __future__ import annotations

import ctypes as c
import time
from ctypes import wintypes as wt
from typing import Callable, Sequence

import ink

PT_TOUCH = 2
DOWN, UPDATE, UP = 0x10000, 0x20000, 0x40000
INRANGE, INCONTACT, PRIMARY = 0x2, 0x4, 0x10
MASK = 1 | 2 | 4                    # contact area, orientation, pressure


class TouchInfo(c.Structure):
    _fields_ = [("pointer", ink.PointerInfo), ("touchFlags", wt.DWORD), ("touchMask", wt.DWORD),
                ("rcContact", wt.RECT), ("rcContactRaw", wt.RECT), ("orientation", wt.DWORD),
                ("pressure", wt.DWORD)]


class _Union(c.Union):
    _fields_ = [("touch", TouchInfo), ("pen", ink.PenInfo)]


class Packet(c.Structure):
    _fields_ = [("kind", wt.DWORD), ("info", _Union)]


_user = c.WinDLL("user32", use_last_error=True)
_user.CreateSyntheticPointerDevice.argtypes = [wt.DWORD, wt.DWORD, wt.DWORD]
_user.CreateSyntheticPointerDevice.restype = wt.HANDLE
_user.InjectSyntheticPointerInput.argtypes = [wt.HANDLE, c.POINTER(Packet), wt.DWORD]
_user.InjectSyntheticPointerInput.restype = wt.BOOL
_user.DestroySyntheticPointerDevice.argtypes = [wt.HANDLE]
_user.DestroySyntheticPointerDevice.restype = None

_device: int | None = None


def _dev() -> int:
    """One long-lived device: destroying it right after lift-off can cancel the stroke."""
    global _device
    if _device is None:
        dev = _user.CreateSyntheticPointerDevice(PT_TOUCH, 1, 1)
        if not dev:
            raise c.WinError(c.get_last_error())
        _device = dev
    return _device


def touch_offset(_monitor_top: int = 0) -> tuple[int, int]:
    """What to ADD to a desktop point so touch lands on it. Touch is placed relative to the
    virtual desktop's top-left, desktop points are relative to the primary monitor (measured:
    virtual top -255 -> touch landed 255 px high)."""
    m = c.windll.user32.GetSystemMetrics
    return (-int(m(76)), -int(m(77)))           # SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN


def _inject(point: tuple[int, int], flags: int) -> None:
    p = Packet(kind=PT_TOUCH)
    t = p.info.touch
    t.pointer.kind = PT_TOUCH
    t.pointer.pixel = wt.POINT(*point)
    t.pointer.flags = flags
    t.touchMask = MASK
    t.rcContact = wt.RECT(point[0] - 2, point[1] - 2, point[0] + 2, point[1] + 2)
    t.orientation = 90
    t.pressure = 32000
    if not _user.InjectSyntheticPointerInput(_dev(), c.byref(p), 1):
        raise c.WinError(c.get_last_error())


def stroke(path: Sequence[tuple[int, int]], check: Callable[[tuple[int, int]], None],
           *, offset: tuple[int, int] = (0, 0)) -> None:
    """Touch down at path[0], move through it, lift at the end. `check(point)` runs before
    every point (in desktop coordinates) and may raise to stop; the contact is always lifted."""
    if len(path) < 2:
        raise ValueError("a stroke needs at least two points")
    ox, oy = offset
    last = None
    try:
        for i, pt in enumerate(path):
            check(pt)
            _inject((pt[0] + ox, pt[1] + oy), (DOWN if i == 0 else UPDATE) | INRANGE | INCONTACT | PRIMARY)
            last = pt
            time.sleep(0.004)
    finally:
        if last is not None:
            time.sleep(0.01)
            _inject((last[0] + ox, last[1] + oy), UP | PRIMARY)
            time.sleep(0.05)


def tap(point: tuple[int, int], *, offset: tuple[int, int] = (0, 0)) -> None:
    """One touch tap at a desktop point (the real cursor never moves)."""
    x, y = point[0] + offset[0], point[1] + offset[1]
    try:
        _inject((x, y), DOWN | INRANGE | INCONTACT | PRIMARY)
        time.sleep(0.03)
    finally:
        _inject((x, y), UP | PRIMARY)
        time.sleep(0.05)
