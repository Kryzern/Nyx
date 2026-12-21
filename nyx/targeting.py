import asyncio

import cv2
import numpy as np
from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
from winrt.windows.media.ocr import OcrEngine
from winrt.windows.storage.streams import Buffer


def snap_center(image, hint, rgb=None):
    """Resolve a rough point against nearby, compact high-contrast UI elements."""
    bgr = np.asarray(image)[:, :, :3]
    if rgb is not None:
        color = np.array(list(rgb[::-1]), dtype=np.int16)
        # Allow for quantization and JPEG color shifts without accepting unrelated hues.
        mask = cv2.inRange(bgr, np.maximum(color - 16, 0), np.minimum(color + 16, 255))
    else:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mask = cv2.Canny(gray, 45, 105)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 3 or x == 0 or y == 0 or x+w >= mask.shape[1] or y+h >= mask.shape[0]:
            continue
        if cv2.contourArea(contour) < w*h*.3:
            continue
        center = (x+w//2, y+h//2)
        distance = ((center[0]-hint[0])**2 + (center[1]-hint[1])**2)**.5
        if distance <= 32:
            candidates.append((distance, center))
    candidates.sort()
    # A few pixels of model error can invert the ordering of adjacent candidates.
    if not candidates or (len(candidates) > 1 and
                          (candidates[1][0] < 16 or candidates[1][0] - candidates[0][0] < 8)):
        raise ValueError("No unambiguous control near that point; inspect again")
    return candidates[0][1]


def rail_icons(image, origin):
    """Find icon centers in the narrow Discord rail, not the adjacent channel list."""
    pixels = np.asarray(image)[:, :, :3]
    width = pixels.shape[1]
    background = np.median(pixels[:, width // 10:width // 6], axis=(0, 1))
    mask = (np.abs(pixels.astype(np.int16) - background).max(axis=2) > 20).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    boxes = cv2.connectedComponentsWithStats(mask)[2][1:]
    icons = []
    for x, y, w, h, area in boxes.tolist():
        if not (width * .3 <= w <= width * .94 and .65 * w <= h <= 1.45 * w
                and area >= w * h * .3 and .27 * width < x + w / 2 < .73 * width):
            continue
        b, g, r = np.median(pixels[y:y+h, x:x+w], axis=(0, 1)).astype(int)
        icons.append({"x": origin[0] + x + w // 2, "y": origin[1] + y + h // 2,
                      "color": f"#{r:02x}{g:02x}{b:02x}"})
    return icons


def tooltip_name(gray, anchor_y, scale):
    # The pointer is level with the center of the card, not necessarily its title.
    # Isolate the connected card background so underlying channel text is excluded.
    seed = (round(14 * scale), anchor_y)
    if not (0 <= anchor_y < len(gray) and seed[0] < gray.shape[1]):
        return None
    _, _, _, (x, y, w, h) = cv2.floodFill(gray.copy(), None, seed, 255, 2, 2,
                                           flags=4 | cv2.FLOODFILL_FIXED_RANGE)
    if (w < 35 * scale or h < 20 * scale or x + w >= gray.shape[1]
            or y == 0 or y + h >= len(gray)):
        return None
    title = gray[y:y + min(h, round(34 * scale)), seed[0]:x + w]
    result = asyncio.run(recognize(cv2.resize(title, None, fx=3, fy=3)))
    return result.text.strip() or None


async def recognize(gray):
    engine = OcrEngine.try_create_from_user_profile_languages()
    if engine is None:
        raise RuntimeError("Install Windows OCR for your display language")
    height, width = gray.shape
    buf = Buffer(gray.size)
    buf.length = gray.size
    memoryview(buf)[:] = gray.ravel()
    bitmap = SoftwareBitmap(BitmapPixelFormat.GRAY8, width, height)
    bitmap.copy_from_buffer(buf)
    try:
        return await engine.recognize_async(bitmap)
    finally:
        bitmap.close()


def read_lines(image):
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_BGRA2GRAY)
    result = asyncio.run(recognize(gray))
    rows = []
    for line in result.lines:
        boxes = [w.bounding_rect for w in line.words]
        if not boxes or not line.text.strip():
            continue
        rect = (int(min(b.x for b in boxes)), int(min(b.y for b in boxes)),
                int(max(b.x+b.width for b in boxes)), int(max(b.y+b.height for b in boxes)))
        rows.append((line.text.strip(), rect))
    return rows


def _matches(gray, label):
    result = asyncio.run(recognize(gray))
    wanted = label.casefold().split()
    matches, exact = [], []
    for line in result.lines:
        words = list(line.words)
        tokens = [word.text.casefold() for word in words]
        for i in range(len(words) - len(wanted) + 1):
            if tokens[i:i + len(wanted)] != wanted:
                continue
            boxes = [w.bounding_rect for w in words[i:i + len(wanted)]]
            left, top = min(b.x for b in boxes), min(b.y for b in boxes)
            right = max(b.x + b.width for b in boxes)
            bottom = max(b.y + b.height for b in boxes)
            point = (round((left + right) / 2), round((top + bottom) / 2))
            matches.append(point)
            if tokens == wanted:
                exact.append(point)
    return exact or matches


def label_center(image, label):
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_BGRA2GRAY)
    matches = _matches(gray, label)
    # At small sizes OCR can merge a radio glyph into the label, hiding exact matches.
    if len(matches) != 1 and gray.size <= 2_000_000:
        large = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        refined = _matches(large, label)
        if len(refined) == 1:
            matches = [(refined[0][0]//2, refined[0][1]//2)]
    if len(matches) != 1:
        raise ValueError(f"{len(matches)} exact OCR matches; use inspect and pick a unique row.")
    return matches[0]
