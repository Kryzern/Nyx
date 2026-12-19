"""Two views in one video frame: the whole window (small) plus a sharp close-up of where the
action is. Behind SLIP_FOVEA=1.

Why: the click gym (2026-12-16) hit named controls 10/10 at 1 px but unnamed icons and tiny
dots 0/9, missing by 100-700 px: at the streamed size a 14 px icon is ~3 px, so the model
could not find it. A wide window (3440x1400) also fills only ~40% of the square picture
the model gets per frame; the close-up goes in that unused space, so detail where it matters
costs no extra tokens and no extra turn.

Coordinates: the model answers in 0..1000 of the whole composite frame. `tile_map` maps
each part back to screen pixels (live_perception.map_atlas_point_to_screen).
"""
from __future__ import annotations

import os

import numpy as np

SIZE = 1536             # composite is square: the model's per-frame picture is square
GAP = 10                # separator between the parts (maps to nothing)
MAG = 1.5               # close-up magnification relative to native screen pixels


def enabled() -> bool:
    return os.environ.get("SLIP_FOVEA", "") not in ("", "0", "false")


def compose(pixels: np.ndarray, window: tuple[int, int, int, int], focus: tuple[int, int] | None):
    """pixels: BGR of the window (screen rect `window`). focus: screen point for the close-up.
    Returns (jpeg bytes, tile_map, (w, h), fovea_screen_rect)."""
    import cv2
    wl, wt, wr, wb = window
    ww, wh = wr - wl, wb - wt
    ph, pw = pixels.shape[:2]
    canvas = np.full((SIZE, SIZE, 3), 24, np.uint8)
    wide_landscape = ww / max(1, wh) >= 1.2
    if wide_landscape:                       # whole window on top, close-up below
        s = SIZE / pw
        wide_w, wide_h = SIZE, max(1, int(round(ph * s)))
        wide_rect = (0, 0, wide_w, wide_h)
        fov_rect = (0, wide_h + GAP, SIZE, SIZE)
    else:                                    # portrait / square window: side by side
        s = SIZE / ph
        wide_w, wide_h = max(1, int(round(pw * s))), SIZE
        wide_rect = (0, 0, wide_w, wide_h)
        fov_rect = (wide_w + GAP, 0, SIZE, SIZE)
    wide = cv2.resize(pixels, (wide_w, wide_h), interpolation=cv2.INTER_AREA)
    canvas[wide_rect[1]:wide_rect[3], wide_rect[0]:wide_rect[2]] = wide

    fw, fh = fov_rect[2] - fov_rect[0], fov_rect[3] - fov_rect[1]
    tile_map = [((wide_rect), (wl, wt, wr, wb))]
    fov_screen = None
    if fw > 64 and fh > 64:
        # screen region shown in the close-up, centred on focus, kept inside the window
        rw, rh = min(ww, int(fw / MAG)), min(wh, int(fh / MAG))
        cx, cy = focus if focus else ((wl + wr) // 2, (wt + wb) // 2)
        x0 = max(wl, min(wr - rw, int(cx - rw / 2)))
        y0 = max(wt, min(wb - rh, int(cy - rh / 2)))
        fov_screen = (x0, y0, x0 + rw, y0 + rh)
        patch = pixels[y0 - wt:y0 - wt + rh, x0 - wl:x0 - wl + rw]
        if patch.size:
            # keep the aspect: fit the region into the panel
            k = min(fw / patch.shape[1], fh / patch.shape[0])
            pw2, ph2 = int(patch.shape[1] * k), int(patch.shape[0] * k)
            up = cv2.resize(patch, (pw2, ph2), interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
            ox, oy = fov_rect[0] + (fw - pw2) // 2, fov_rect[1] + (fh - ph2) // 2
            canvas[oy:oy + ph2, ox:ox + pw2] = up
            tile_map.append(((ox, oy, ox + pw2, oy + ph2), fov_screen))
            cv2.rectangle(canvas, (ox, oy), (ox + pw2 - 1, oy + ph2 - 1), (0, 200, 255), 2)
            cv2.putText(canvas, "CLOSE-UP", (ox + 8, oy + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            # where the close-up is, marked on the whole-window view
            bx0 = wide_rect[0] + int((x0 - wl) * s)
            by0 = wide_rect[1] + int((y0 - wt) * s)
            cv2.rectangle(canvas, (bx0, by0), (bx0 + int(rw * s), by0 + int(rh * s)), (0, 200, 255), 2)
    ok, data = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return data.tobytes(), tuple(tile_map), (SIZE, SIZE), fov_screen


INSTRUCTION = (
    "Each video frame has two parts: the WHOLE window (small) and a sharp CLOSE-UP of part of "
    "it (outlined in orange; the same area is outlined on the whole-window view). Give x,y in "
    "0..1000 of the entire frame, pointing into either part: for small or unnamed targets, "
    "point inside the CLOSE-UP, which is much more precise. To move the close-up somewhere else "
    "first, use a zoom step with x,y on the whole-window view (nothing is clicked).")
