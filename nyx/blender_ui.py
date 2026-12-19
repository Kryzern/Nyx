"""Blender's operator search uses real key events, not Unicode VK_PACKET input."""
import re
import time

import cv2
import numpy as np
import win32gui as gui

from targeting import read_lines


PRIMITIVES = {"torus", "cone", "cube", "cylinder", "plane", "circle", "uv sphere", "ico sphere"}


def words(text):
    return re.findall(r"[a-z0-9]+", text.casefold())


def mesh_name(text):
    name = " ".join(words(text))
    for prefix in ("add mesh ", "add ", "mesh "):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    if name not in PRIMITIVES:
        raise ValueError("Unsupported Blender mesh name")
    return name


def lines(image, scale=2):
    enlarged = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return sorted(read_lines(enlarged), key=lambda item: item[1][1])


def active_object(rows, name):
    pattern = r"\b" + re.escape(name) + r"(?:\.\d{3,})?$"
    for text, _ in rows:
        if "collection" in text.casefold() and re.search(pattern, text.strip(), re.I):
            return text
    return None


def first_mesh(rows, name):
    # OCR can split a single result into separate fragments around its icon.
    for text, (_, top, _, bottom) in rows:
        if "add" not in words(text):
            continue
        parts = sorted((box[0], value) for value, box in rows
                       if top <= (box[1]+box[3])/2 <= bottom)
        tokens = words(" ".join(value for _, value in parts))
        return ("mesh" in tokens and "surface" not in tokens and "nurbs" not in tokens
                and tokens[-len(name.split()):] == name.split())
    return False


def add_mesh(desk, hwnd, name, revision):
    origin = gui.ClientToScreen(hwnd, (0, 0))
    _, _, w, h = gui.GetClientRect(hwnd)
    x, y = origin
    if w < 900 or h < 580:
        raise ValueError("Enlarge Blender and show the Layout workspace")

    def check():
        if (desk.stop.is_set() or desk.instruction_id != revision or gui.GetForegroundWindow() != hwnd
                or gui.ClientToScreen(hwnd, (0, 0)) != origin or gui.GetClientRect(hwnd)[2:] != (w, h)):
            raise InterruptedError("Blender focus, instruction or layout changed")

    def command(op, arg):
        check()
        desk.dispatch(op, arg)

    def grab(box):
        check()
        return np.asarray(desk.capture.grab(box))

    def until(probe, failure):
        deadline = time.monotonic()+1.5
        while not desk.stop.wait(.045):
            value = probe()
            if value:
                return value
            if time.monotonic() >= deadline:
                raise ValueError(failure)
        raise InterruptedError("Stopped")

    header = (x, y, x+min(w, 660), y+min(h, 190))
    command("key", ["esc"])
    desk.stop.wait(.12)
    before = lines(grab(header))
    if not any("object mode" in text.casefold() for text, _ in before):
        raise ValueError("Cannot verify Blender Object Mode. Show the 3D viewport, then retry.")
    if active_object(before, name):
        raise ValueError("Matching mesh already active; refusing to create a duplicate")
    px, py = x+w//3, y+h//3
    popup = (px-35, py-35, min(x+w, px+730), min(y+h, py+320))
    command("movepx", (px, py))
    desk.stop.wait(.065)
    command("key", ["f3"])

    def ready():
        rows = lines(grab(popup))
        return sum("add" in words(text) and "shift" in words(text) for text, _ in rows) >= 2

    until(ready, "Blender F3 search not confirmed. No text sent.")
    for char in name:
        command("key", ["space" if char == " " else char])
    until(lambda: first_mesh(lines(grab(popup), 3), name),
          "First search result is not a verified Mesh entry. Did not press Enter.")
    command("key", ["enter"])
    return until(lambda: active_object(lines(grab(header)), name),
                 "Operator submitted but active object not verified. Do not retry automatically.")
