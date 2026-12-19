"""Pixel-based settle: wait for what the user would SEE to stop changing, not for window events.

Why: the event-based wait (os_events.wait_settled) never goes quiet in Chrome, which repaints
constantly, so every act ran to its 350-1400 ms ceiling (12-18 run logs: settle was 0.8-1.1 s
of a 1.7 s act). Here the target window is sampled ~30 times a second at low resolution:

  * nothing changes for idle_ms after the act      -> done (a no-op or an instant change)
  * something changed and then held still quiet_ms -> done
  * regions that change in nearly every sample (a playing video, an animation) are ignored
    once seen often enough, so a YouTube page still settles
  * ceiling_ms always ends it

Behind SLIP_PIXEL_SETTLE (default on). Result is only "observe now"; never permission to act.
"""
from __future__ import annotations

import os
import time

GRID_X, GRID_Y = 16, 9
STEP = 6                     # sample every 6th pixel each way
PIX_DELTA = 18               # per-sample brightness change that counts
TILE_FRAC = 0.004            # a tile "changed" when this share of its samples changed
MOTION_MIN, MOTION_FRAC = 8, 0.35


def enabled() -> bool:
    return os.environ.get("SLIP_PIXEL_SETTLE", "1") != "0"


class _Grabber:
    def __init__(self):
        import mss
        self.sct = mss.mss()

    def small(self, rect):
        import numpy as np
        l, t, r, b = rect
        shot = self.sct.grab({"left": int(l), "top": int(t), "width": int(r - l), "height": int(b - t)})
        a = np.frombuffer(shot.raw, dtype=np.uint8).reshape(shot.height, shot.width, 4)
        return a[::STEP, ::STEP, 1].astype(np.int16)          # green channel ~ brightness


def _tiles(diff) -> "list[int]":
    import numpy as np
    h, w = diff.shape
    th, tw = max(1, h // GRID_Y), max(1, w // GRID_X)
    d = diff[: th * GRID_Y, : tw * GRID_X].reshape(GRID_Y, th, GRID_X, tw)
    frac = d.mean(axis=(1, 3))
    return [i for i, v in enumerate(frac.ravel()) if v > TILE_FRAC]


def wait(rect, *, quiet_ms: float = 140, idle_ms: float = 220, ceiling_ms: float = 1400,
         interval_ms: float = 30, stop=None) -> dict:
    """Block until the pixels in rect settle. Returns {"result", "ms", "changed", "samples"}."""
    import numpy as np
    t0 = time.perf_counter()
    try:
        g = _Grabber()
        prev = g.small(rect)
    except Exception as e:
        return {"result": "error", "ms": 0.0, "error": repr(e), "changed": False, "samples": 0}
    counts: dict[int, int] = {}
    samples, changed_any = 0, False
    last_change = t0
    result = "ceiling"
    while True:
        if interval_ms:
            time.sleep(interval_ms / 1000)
        now = time.perf_counter()
        try:
            cur = g.small(rect)
        except Exception:
            result = "error"
            break
        samples += 1
        diff = (np.abs(cur - prev) > PIX_DELTA) if cur.shape == prev.shape else np.ones((1, 1), bool)
        prev = cur
        tiles = _tiles(diff) if diff.shape != (1, 1) else list(range(GRID_X * GRID_Y))
        for i in tiles:
            counts[i] = counts.get(i, 0) + 1
        # Motion (a playing video) changes a tile in ~50% of samples at this rate (measured
        # 12-18 on YouTube); a page's response is a short burst. After 8 samples, a tile that
        # changed in >= 35% of them is motion and no longer holds the wait open.
        persistent = {i for i, n in counts.items() if samples >= MOTION_MIN and n >= MOTION_FRAC * samples}
        # A video's edges flicker in the tiles around it now and then: grow the mask one tile.
        grown = set(persistent)
        for i in persistent:
            y, x = divmod(i, GRID_X)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if 0 <= y + dy < GRID_Y and 0 <= x + dx < GRID_X:
                        grown.add((y + dy) * GRID_X + x + dx)
        real = [i for i in tiles if i not in grown]
        if real:
            changed_any = True
            last_change = now
        quiet_for = (now - last_change) * 1000
        if not changed_any and quiet_for >= idle_ms:
            result = "idle"
            break
        if changed_any and quiet_for >= quiet_ms:
            result = "settled"
            break
        if (now - t0) * 1000 >= ceiling_ms:
            break
        if stop is not None and stop():
            result = "stopped"
            break
    try:
        g.sct.close()
    except Exception:
        pass
    return {"result": result, "ms": round((time.perf_counter() - t0) * 1000, 1), "changed": changed_any,
            "samples": samples, "motion_tiles": len([1 for n in counts.values() if samples >= MOTION_MIN and n >= MOTION_FRAC * samples])}
