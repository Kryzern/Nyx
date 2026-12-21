"""Paste a diagram or chart instead of drawing it stroke by stroke.

12-18: Live drew an Excalidraw flowchart click by click for a minute (30+ strokes, ~10
refusals, labels spilling out of boxes). People paste or import diagrams; so does this.

The model gives nodes and edges (or chart numbers). The layout is done here (even
spacing, labels wrapped inside their boxes, arrows bound to box edges), and the result goes
on the clipboard in the richest form the app in front accepts:
  - Excalidraw: its own clipboard JSON, so the shapes stay editable;
  - draw.io / diagrams.net: an mxGraphModel, also editable;
  - anything else: a picture (PNG + DIB).
Switch: SLIP_PASTE_DIAGRAM=0 removes the tool.
"""
from __future__ import annotations

import io
import json
import os
import random
import re
import textwrap
import time
from typing import Any

TOOL: dict[str, Any] = {
    "name": "paste_diagram",
    "description": (
        "Make a flowchart, diagram or chart and paste it into the app in front: a whiteboard (Excalidraw, "
        "draw.io) gets editable boxes and arrows, any other app (docs, slides, chat, mail, Paint) a "
        "clean picture. ALWAYS use this for a diagram, flowchart, mind map, chart or graph instead of "
        "drawing shapes by hand: one call does the layout. Give nodes and edges for a diagram, or chart "
        "for numbers. Keep labels short (2-6 words). To change or add to a diagram you pasted, call it again with "
        "the COMPLETE diagram (every old and new box): it replaces the old one. Never draw or delete by hand "
        "around it. After it pastes, look at the frame and call done."),
    "parameters": {"type": "OBJECT", "properties": {
        "title": {"type": "STRING", "description": "optional heading shown above it"},
        "direction": {"type": "STRING", "description": "right (left to right), down (top to bottom) or auto"},
        "nodes": {"type": "ARRAY", "description": "the boxes, in reading order", "items": {
            "type": "OBJECT", "properties": {
                "id": {"type": "STRING", "description": "short id used by edges, e.g. 'a'"},
                "label": {"type": "STRING", "description": "text in the box"},
                "shape": {"type": "STRING", "description": "box (default), round, diamond (a decision)"},
                "group": {"type": "STRING", "description": "optional: boxes with the same group share a colour (e.g. CPU, GPU)"}}}},
        "edges": {"type": "ARRAY", "description": "arrows; leave empty to join the nodes in order", "items": {
            "type": "OBJECT", "properties": {
                "from": {"type": "STRING", "description": "node id"},
                "to": {"type": "STRING", "description": "node id"},
                "label": {"type": "STRING", "description": "optional text on the arrow"}}}},
        "chart": {"type": "OBJECT", "description": "for a chart of numbers instead of a diagram", "properties": {
            "type": {"type": "STRING", "description": "bar, line or pie"},
            "labels": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "x-axis labels / slices"},
            "series": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
                "name": {"type": "STRING"},
                "values": {"type": "ARRAY", "items": {"type": "NUMBER"}}}}},
            "y_label": {"type": "STRING"}}},
        "format": {"type": "STRING", "description": "auto (default), excalidraw, drawio or image"},
        "keep_old": {"type": "BOOLEAN", "description": "true only for a second, separate diagram; by default a new "
                                                        "paste replaces the diagram you pasted before"},
    }},
}


def enabled() -> bool:
    return os.environ.get("SLIP_PASTE_DIAGRAM", "1") != "0"


# ------------------------------------------------------------------ model
def _graph(args: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    nodes: list[dict] = []
    seen: dict[str, dict] = {}
    for i, n in enumerate(args.get("nodes") or []):
        if isinstance(n, str):
            n = {"id": n, "label": n}
        if not isinstance(n, dict):
            continue
        label = str(n.get("label") or n.get("id") or "").strip()
        nid = str(n.get("id") or label or f"n{i}").strip()
        if not label or nid in seen:
            continue
        shape = str(n.get("shape") or "box").lower()
        shape = "diamond" if "diamond" in shape or "decision" in shape else (
            "ellipse" if shape in ("round", "ellipse", "circle", "oval", "start", "end") else "rect")
        node = {"id": nid, "label": label, "shape": shape, "group": str(n.get("group") or "").strip()}
        nodes.append(node)
        seen[nid] = node
        seen.setdefault(label.casefold(), node)
    edges: list[dict] = []
    for e in args.get("edges") or []:
        if not isinstance(e, dict):
            continue
        a = seen.get(str(e.get("from") or "")) or seen.get(str(e.get("from") or "").casefold())
        b = seen.get(str(e.get("to") or "")) or seen.get(str(e.get("to") or "").casefold())
        if a and b and a is not b:
            edges.append({"from": a["id"], "to": b["id"], "label": str(e.get("label") or "").strip()})
    if not edges and not args.get("edges"):
        edges = [{"from": a["id"], "to": b["id"], "label": ""} for a, b in zip(nodes, nodes[1:])]
    return nodes, edges


FONT = 20
CHAR_W = 0.62 * FONT          # average glyph width: Excalifont runs wide (12-18: labels touched the box edges)
EDGE_FONT = 16
LINE_H = 1.25 * FONT


def _wrap(label: str, width: int = 18) -> list[str]:
    return textwrap.wrap(label, width=width, break_long_words=True) or [label]


def layout(args: dict[str, Any]) -> dict[str, Any]:
    """Layered layout: each node one layer past its deepest parent; boxes sized to their text."""
    nodes, edges = _graph(args)
    if not nodes:
        raise ValueError("no nodes")
    ids = [n["id"] for n in nodes]
    parents: dict[str, list[str]] = {i: [] for i in ids}
    order = {i: k for k, i in enumerate(ids)}
    for e in edges:
        if order[e["from"]] < order[e["to"]]:          # back edges (loops) do not set layers
            parents[e["to"]].append(e["from"])
    layer: dict[str, int] = {}
    for i in ids:                                      # ids are in reading order: parents come first
        layer[i] = max((layer[p] + 1 for p in parents[i] if p in layer), default=0)
    n_layers = max(layer.values()) + 1
    direction = str(args.get("direction") or "auto").lower()
    if direction not in ("right", "down"):
        widest = max(sum(1 for i in ids if layer[i] == k) for k in range(n_layers))
        direction = "right" if widest <= 3 else "down"
    for n in nodes:
        lines = _wrap(n["label"])
        n["lines"] = lines
        tw = max(len(l) for l in lines) * CHAR_W
        th = len(lines) * LINE_H
        pad_x, pad_y = (80, 50) if n["shape"] == "diamond" else (56, 32)
        n["w"] = max(170.0, tw + pad_x * (1.6 if n["shape"] == "diamond" else 1))
        n["h"] = max(80.0, th + pad_y * (1.8 if n["shape"] == "diamond" else 1))
        if n["shape"] == "diamond":
            n["w"], n["h"] = n["w"] * 1.15, n["h"] * 1.25
    # One size for all plain boxes: rows and columns line up (a diagram, not a word cloud).
    rects = [n for n in nodes if n["shape"] == "rect"]
    if rects:
        W, H = max(n["w"] for n in rects), max(n["h"] for n in rects)
        for n in rects:
            n["w"], n["h"] = W, H
    layers: list[list[dict]] = [[] for _ in range(n_layers)]
    for n in nodes:
        layers[layer[n["id"]]].append(n)
    # Order inside a layer by the average slot of the parents (fewer crossings).
    slot: dict[str, float] = {}
    for L in layers:
        L.sort(key=lambda n: (sum(slot.get(p, 0) for p in parents[n["id"]]) / len(parents[n["id"]])
                              if parents[n["id"]] else order[n["id"]], order[n["id"]]))
        for k, n in enumerate(L):
            slot[n["id"]] = k
    GAP_MAIN, GAP_CROSS, GAP_LINE = 110.0, 50.0, 120.0
    # Room for the arrow's label between two columns (12-18: 'Offloads Layers' covered its whole
    # arrow, so no arrow was visible). Horizontal gaps fit the label's width, vertical ones a line.
    lab_w = lambda e: len(e["label"]) * 0.62 * EDGE_FONT + 70
    lab_h = 1.25 * EDGE_FONT + 90
    gaps = [GAP_MAIN] * max(0, n_layers - 1)
    for e in edges:
        la, lb = layer[e["from"]], layer[e["to"]]
        if e["label"] and lb == la + 1:
            gaps[la] = max(gaps[la], lab_w(e) if direction == "right" else lab_h)
    main_size = [max((n["w"] if direction == "right" else n["h"]) for n in L) for L in layers]
    cross_total = [sum((n["h"] if direction == "right" else n["w"]) for n in L) + GAP_CROSS * (len(L) - 1)
                   for L in layers]
    # Long chains wrap into lines that snake back and forth (12-18: eight boxes in one strip
    # across the whole canvas). The arrow from the end of a line drops straight to the next one.
    cap = 4 if direction == "right" else 5
    n_lines = -(-n_layers // cap)
    per = -(-n_layers // n_lines)
    where = []                                        # layer -> (line, slot)
    for i in range(n_layers):
        ln, k = divmod(i, per)
        where.append((ln, k if ln % 2 == 0 else per - 1 - k))
    slot_size = [0.0] * per
    for i, (ln, j) in enumerate(where):
        slot_size[j] = max(slot_size[j], main_size[i])
    slot_gap = [GAP_MAIN] * max(0, per - 1)
    for i in range(n_layers - 1):
        (l1, j1), (l2, j2) = where[i], where[i + 1]
        if l1 == l2:
            slot_gap[min(j1, j2)] = max(slot_gap[min(j1, j2)], gaps[i])
    line_size = [0.0] * n_lines
    for i, (ln, _) in enumerate(where):
        line_size[ln] = max(line_size[ln], cross_total[i])
    line_gap = GAP_LINE
    for e in edges:
        if e["label"] and where[layer[e["from"]]][0] != where[layer[e["to"]]][0]:
            line_gap = max(line_gap, lab_h if direction == "right" else lab_w(e))
    title = str(args.get("title") or "").strip()
    top = 80.0 if title else 0.0
    slot_start, acc = [], 0.0
    for j in range(per):
        slot_start.append(acc)
        acc += slot_size[j] + (slot_gap[j] if j < per - 1 else 0)
    line_start, acc = [], 0.0
    for ln in range(n_lines):
        line_start.append(acc)
        acc += line_size[ln] + line_gap
    for i, L in enumerate(layers):
        ln, j = where[i]
        m0, size = slot_start[j], slot_size[j]
        c = line_start[ln] + (line_size[ln] - cross_total[i]) / 2
        for n in L:
            if direction == "right":
                n["x"], n["y"] = m0 + (size - n["w"]) / 2, top + c
                c += n["h"] + GAP_CROSS
            else:
                n["x"], n["y"] = c, top + m0 + (size - n["h"]) / 2
                c += n["w"] + GAP_CROSS
    width = max(n["x"] + n["w"] for n in nodes)
    height = max(n["y"] + n["h"] for n in nodes)
    _colors(nodes)
    by_id = {n["id"]: n for n in nodes}
    for e in edges:
        a, b = by_id[e["from"]], by_id[e["to"]]
        e["p"], e["q"] = _edge_points(a, b)
    return {"nodes": nodes, "edges": edges, "title": title, "direction": direction,
            "width": width, "height": height}


def _border(n: dict, toward: tuple[float, float]) -> tuple[float, float]:
    """Point on n's outline on the way from its centre to `toward`."""
    cx, cy = n["x"] + n["w"] / 2, n["y"] + n["h"] / 2
    dx, dy = toward[0] - cx, toward[1] - cy
    if dx == 0 and dy == 0:
        return cx, cy
    hw, hh = n["w"] / 2, n["h"] / 2
    if n["shape"] == "diamond":
        t = 1.0 / (abs(dx) / hw + abs(dy) / hh)
    elif n["shape"] == "ellipse":
        t = 1.0 / ((dx / hw) ** 2 + (dy / hh) ** 2) ** 0.5
    else:
        t = min(hw / abs(dx) if dx else 1e9, hh / abs(dy) if dy else 1e9)
    return cx + dx * t, cy + dy * t


def _edge_points(a: dict, b: dict) -> tuple[tuple[float, float], tuple[float, float]]:
    ca = (a["x"] + a["w"] / 2, a["y"] + a["h"] / 2)
    cb = (b["x"] + b["w"] / 2, b["y"] + b["h"] / 2)
    p, q = _border(a, cb), _border(b, ca)
    # Leave a small gap at both ends so the arrowhead is visible.
    dx, dy = q[0] - p[0], q[1] - p[1]
    d = max(1.0, (dx * dx + dy * dy) ** 0.5)
    g = 6.0
    return (p[0] + dx / d * g, p[1] + dy / d * g), (q[0] - dx / d * g, q[1] - dy / d * g)


# ------------------------------------------------------------------ Excalidraw
# Excalidraw's own palette: (stroke, fill). Boxes share a colour per group (or per kind).
COLORS = [("#1971c2", "#a5d8ff"), ("#2f9e44", "#b2f2bb"), ("#6741d9", "#d0bfff"), ("#e8590c", "#ffd8a8"),
          ("#0c8599", "#99e9f2"), ("#c2255c", "#fcc2d7"), ("#f08c00", "#ffec99")]


def _colors(nodes: list[dict]) -> None:
    groups: dict[str, int] = {}
    for n in nodes:
        g = n.get("group") or ""
        if g:
            n["color"] = COLORS[groups.setdefault(g.casefold(), len(groups)) % len(COLORS)]
        elif n["shape"] == "diamond":
            n["color"] = ("#f08c00", "#ffec99")
        elif n["shape"] == "ellipse":
            n["color"] = ("#2f9e44", "#b2f2bb")
        else:
            n["color"] = COLORS[0]


def _rid() -> str:
    return "".join(random.choice("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")
                   for _ in range(20))


def _base(kind: str, x: float, y: float, w: float, h: float, **kw: Any) -> dict[str, Any]:
    el = {"id": _rid(), "type": kind, "x": round(x, 2), "y": round(y, 2), "width": round(w, 2),
          "height": round(h, 2), "angle": 0, "strokeColor": "#1e1e1e", "backgroundColor": "transparent",
          "fillStyle": "solid", "strokeWidth": 2, "strokeStyle": "solid", "roughness": 1, "opacity": 100,
          "groupIds": [], "frameId": None, "roundness": None, "seed": random.randint(1, 2**31 - 1),
          "version": 1, "versionNonce": random.randint(1, 2**31 - 1), "isDeleted": False,
          "boundElements": [], "updated": int(time.time() * 1000), "link": None, "locked": False}
    el.update(kw)
    return el


def _text_el(text: str, cx: float, cy: float, size: int = FONT, container: str | None = None) -> dict[str, Any]:
    lines = text.split("\n")
    w = max(len(l) for l in lines) * 0.62 * size
    h = len(lines) * 1.25 * size
    return _base("text", cx - w / 2, cy - h / 2, w, h, text=text, originalText=text, fontSize=size,
                 fontFamily=5, textAlign="center", verticalAlign="middle", containerId=container,
                 lineHeight=1.25, autoResize=True, baseline=round(h * 0.8))


def to_excalidraw(lay: dict[str, Any]) -> str:
    els: list[dict] = []
    box_el: dict[str, dict] = {}
    if lay["title"]:
        els.append(_text_el(lay["title"], lay["width"] / 2, 24, size=32))
    for n in lay["nodes"]:
        kind = {"rect": "rectangle", "ellipse": "ellipse", "diamond": "diamond"}[n["shape"]]
        box = _base(kind, n["x"], n["y"], n["w"], n["h"],
                    roundness={"type": 3} if kind == "rectangle" else {"type": 2},
                    strokeColor=n["color"][0], backgroundColor=n["color"][1], fillStyle="solid")
        txt = _text_el("\n".join(n["lines"]), n["x"] + n["w"] / 2, n["y"] + n["h"] / 2, container=box["id"])
        box["boundElements"].append({"type": "text", "id": txt["id"]})
        box_el[n["id"]] = box
        els += [box, txt]
    for e in lay["edges"]:
        (px, py), (qx, qy) = e["p"], e["q"]
        a, b = box_el[e["from"]], box_el[e["to"]]
        arrow = _base("arrow", px, py, abs(qx - px), abs(qy - py), roundness={"type": 2},
                      points=[[0, 0], [round(qx - px, 2), round(qy - py, 2)]], lastCommittedPoint=None,
                      startBinding={"elementId": a["id"], "focus": 0, "gap": 6},
                      endBinding={"elementId": b["id"], "focus": 0, "gap": 6},
                      startArrowhead=None, endArrowhead="arrow", elbowed=False, strokeColor="#495057")
        a["boundElements"].append({"type": "arrow", "id": arrow["id"]})
        b["boundElements"].append({"type": "arrow", "id": arrow["id"]})
        els.append(arrow)
        if e["label"]:
            lt = _text_el(e["label"], (px + qx) / 2, (py + qy) / 2, size=EDGE_FONT, container=arrow["id"])
            arrow["boundElements"].append({"type": "text", "id": lt["id"]})
            els.append(lt)
    return json.dumps({"type": "excalidraw/clipboard", "elements": els, "files": {}})


# ------------------------------------------------------------------ draw.io
def to_drawio(lay: dict[str, Any]) -> str:
    from xml.sax.saxutils import quoteattr
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    style = {"rect": "rounded=1;whiteSpace=wrap;html=1;",
             "ellipse": "ellipse;whiteSpace=wrap;html=1;",
             "diamond": "rhombus;whiteSpace=wrap;html=1;"}
    if lay["title"]:
        cells.append(f'<mxCell id="title" value={quoteattr(lay["title"])} style="text;html=1;align=center;'
                     f'fontSize=22;fontStyle=1;" vertex="1" parent="1"><mxGeometry x="0" y="0" '
                     f'width="{lay["width"]:.0f}" height="40" as="geometry"/></mxCell>')
    for k, n in enumerate(lay["nodes"]):
        n["_dio"] = f"n{k}"
        cells.append(f'<mxCell id="n{k}" value={quoteattr(n["label"])} style="{style[n["shape"]]}fontSize=16;" '
                     f'vertex="1" parent="1"><mxGeometry x="{n["x"]:.0f}" y="{n["y"]:.0f}" '
                     f'width="{n["w"]:.0f}" height="{n["h"]:.0f}" as="geometry"/></mxCell>')
    ids = {n["id"]: n["_dio"] for n in lay["nodes"]}
    for k, e in enumerate(lay["edges"]):
        cells.append(f'<mxCell id="e{k}" value={quoteattr(e["label"])} style="endArrow=classic;html=1;rounded=1;" '
                     f'edge="1" parent="1" source="{ids[e["from"]]}" target="{ids[e["to"]]}">'
                     f'<mxGeometry relative="1" as="geometry"/></mxCell>')
    return "<mxGraphModel><root>" + "".join(cells) + "</root></mxGraphModel>"


# ------------------------------------------------------------------ pictures
def _font(size: int, bold: bool = False):
    from PIL import ImageFont
    for name in (("seguisb.ttf", "segoeuib.ttf") if bold else ("segoeui.ttf",)):
        try:
            return ImageFont.truetype(os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", name), size)
        except Exception:
            continue
    return ImageFont.load_default()


def _arrowhead(d, p, q, color, s):
    import math
    ang = math.atan2(q[1] - p[1], q[0] - p[0])
    L = 14 * s
    pts = [q, (q[0] - L * math.cos(ang - 0.45), q[1] - L * math.sin(ang - 0.45)),
           (q[0] - L * math.cos(ang + 0.45), q[1] - L * math.sin(ang + 0.45))]
    d.polygon(pts, fill=color)


def diagram_png(lay: dict[str, Any], scale: float = 2.0) -> bytes:
    from PIL import Image, ImageDraw
    s, m = scale, 30.0
    W, H = int((lay["width"] + 2 * m) * s), int((lay["height"] + 2 * m) * s)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    ink, fill = (30, 30, 30), (240, 244, 250)
    f = _font(int(17 * s))
    X = lambda v: (v + m) * s
    if lay["title"]:
        ft = _font(int(24 * s), bold=True)
        tw = d.textlength(lay["title"], font=ft)
        d.text(((W - tw) / 2, X(0) - 6 * s), lay["title"], font=ft, fill=ink)
    for e in lay["edges"]:
        p, q = (X(e["p"][0]), X(e["p"][1])), (X(e["q"][0]), X(e["q"][1]))
        d.line([p, q], fill=ink, width=int(2 * s))
        _arrowhead(d, p, q, ink, s)
        if e["label"]:
            fl = _font(int(14 * s))
            tw = d.textlength(e["label"], font=fl)
            cx, cy = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
            d.rectangle([cx - tw / 2 - 4 * s, cy - 10 * s, cx + tw / 2 + 4 * s, cy + 10 * s], fill="white")
            d.text((cx - tw / 2, cy - 9 * s), e["label"], font=fl, fill=ink)
    hexrgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
    for n in lay["nodes"]:
        x0, y0, x1, y1 = X(n["x"]), X(n["y"]), X(n["x"] + n["w"]), X(n["y"] + n["h"])
        ink, fill = hexrgb(n["color"][0]), hexrgb(n["color"][1])
        fill = tuple(int(c + (255 - c) * 0.45) for c in fill)
        if n["shape"] == "ellipse":
            d.ellipse([x0, y0, x1, y1], fill=fill, outline=ink, width=int(2 * s))
        elif n["shape"] == "diamond":
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            d.polygon([(cx, y0), (x1, cy), (cx, y1), (x0, cy)], fill=fill, outline=ink, width=int(2 * s))
        else:
            d.rounded_rectangle([x0, y0, x1, y1], radius=12 * s, fill=fill, outline=ink, width=int(2 * s))
        lh = 22 * s
        y = (y0 + y1) / 2 - lh * len(n["lines"]) / 2
        for line in n["lines"]:
            tw = d.textlength(line, font=f)
            d.text(((x0 + x1 - tw) / 2, y), line, font=f, fill=(30, 30, 30))
            y += lh
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


PALETTE = [(37, 99, 235), (234, 88, 12), (22, 163, 74), (147, 51, 234), (220, 38, 38), (8, 145, 178)]


def chart_png(chart: dict[str, Any], title: str = "", scale: float = 2.0) -> bytes:
    import math
    from PIL import Image, ImageDraw
    kind = str(chart.get("type") or "bar").lower()
    labels = [str(l) for l in (chart.get("labels") or [])]
    series = [sr for sr in (chart.get("series") or []) if isinstance(sr, dict) and sr.get("values")]
    if not series:
        raise ValueError("chart has no values")
    for sr in series:
        sr["values"] = [float(v) if isinstance(v, (int, float)) or re.match(r"^-?[\d.]+$", str(v)) else 0.0
                        for v in sr["values"]]
    n = max(len(sr["values"]) for sr in series)
    labels = (labels + [""] * n)[:n]
    s = scale
    W, H = int(900 * s), int(520 * s)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    ink, grid = (30, 30, 30), (226, 230, 236)
    f, fs = _font(int(14 * s)), _font(int(12 * s))
    top = 60 * s if title else 30 * s
    if title:
        ft = _font(int(22 * s), bold=True)
        d.text(((W - d.textlength(title, font=ft)) / 2, 16 * s), title, font=ft, fill=ink)
    if kind == "pie":
        vals = [max(0.0, v) for v in series[0]["values"]]
        tot = sum(vals) or 1.0
        r = min(W * 0.28, (H - top) * 0.42)
        cx, cy = W * 0.36, top + (H - top) / 2
        a = -90.0
        for k, v in enumerate(vals):
            sweep = 360 * v / tot
            d.pieslice([cx - r, cy - r, cx + r, cy + r], a, a + sweep, fill=PALETTE[k % len(PALETTE)],
                       outline="white", width=int(2 * s))
            a += sweep
        y = cy - len(vals) * 13 * s
        for k, (lab, v) in enumerate(zip(labels, vals)):
            d.rectangle([W * 0.68, y, W * 0.68 + 16 * s, y + 16 * s], fill=PALETTE[k % len(PALETTE)])
            d.text((W * 0.68 + 24 * s, y - 2 * s), f"{lab}  {100 * v / tot:.0f}%", font=f, fill=ink)
            y += 26 * s
    else:
        all_v = [v for sr in series for v in sr["values"]]
        lo, hi = min(0.0, min(all_v)), max(all_v) or 1.0
        span = hi - lo or 1.0
        step = 10 ** math.floor(math.log10(span / 5)) if span > 0 else 1
        for mult in (1, 2, 2.5, 5, 10):
            if span / (step * mult) <= 6:
                step *= mult
                break
        hi = math.ceil(hi / step) * step
        lo = math.floor(lo / step) * step
        x0, x1, y0, y1 = 70 * s, W - 30 * s, top, H - 60 * s
        Y = lambda v: y1 - (v - lo) / ((hi - lo) or 1) * (y1 - y0)
        v = lo
        while v <= hi + 1e-9:
            d.line([x0, Y(v), x1, Y(v)], fill=grid, width=int(1 * s))
            lab = f"{v:g}"
            d.text((x0 - 8 * s - d.textlength(lab, font=fs), Y(v) - 8 * s), lab, font=fs, fill=ink)
            v += step
        slot = (x1 - x0) / n
        for k, lab in enumerate(labels):
            lab = lab if d.textlength(lab, font=fs) < slot * 0.95 else lab[: max(3, int(len(lab) * slot * 0.9 / d.textlength(lab, font=fs)))] + "…"
            d.text((x0 + slot * (k + 0.5) - d.textlength(lab, font=fs) / 2, y1 + 8 * s), lab, font=fs, fill=ink)
        if kind == "line":
            for j, sr in enumerate(series):
                pts = [(x0 + slot * (k + 0.5), Y(vv)) for k, vv in enumerate(sr["values"])]
                d.line(pts, fill=PALETTE[j % len(PALETTE)], width=int(3 * s), joint="curve")
                for pt in pts:
                    d.ellipse([pt[0] - 4 * s, pt[1] - 4 * s, pt[0] + 4 * s, pt[1] + 4 * s], fill=PALETTE[j % len(PALETTE)])
        else:
            bw = slot * 0.7 / len(series)
            for j, sr in enumerate(series):
                for k, vv in enumerate(sr["values"]):
                    bx = x0 + slot * k + slot * 0.15 + bw * j
                    d.rectangle([bx, min(Y(vv), Y(0)), bx + bw - 2 * s, max(Y(vv), Y(0))], fill=PALETTE[j % len(PALETTE)])
        d.line([x0, Y(lo), x1, Y(lo)], fill=ink, width=int(1 * s))
        if len(series) > 1 or series[0].get("name"):
            lx = x0
            for j, sr in enumerate(series):
                name = str(sr.get("name") or f"Series {j + 1}")
                d.rectangle([lx, H - 26 * s, lx + 14 * s, H - 12 * s], fill=PALETTE[j % len(PALETTE)])
                d.text((lx + 20 * s, H - 30 * s), name, font=fs, fill=ink)
                lx += d.textlength(name, font=fs) + 50 * s
        if chart.get("y_label"):
            d.text((8 * s, top - 26 * s), str(chart["y_label"]), font=fs, fill=ink)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


# ------------------------------------------------------------------ clipboard
def _set_clipboard(text: str | None = None, png: bytes | None = None) -> None:
    import win32clipboard
    from PIL import Image
    for _ in range(10):
        try:
            win32clipboard.OpenClipboard()
            break
        except Exception:
            time.sleep(0.05)
    else:
        raise RuntimeError("clipboard busy")
    try:
        win32clipboard.EmptyClipboard()
        if text is not None:
            win32clipboard.SetClipboardData(win32clipboard.CF_UNICODETEXT, text)
        if png is not None:
            win32clipboard.SetClipboardData(win32clipboard.RegisterClipboardFormat("PNG"), png)
            bmp = io.BytesIO()
            Image.open(io.BytesIO(png)).convert("RGB").save(bmp, "BMP")
            win32clipboard.SetClipboardData(win32clipboard.CF_DIB, bmp.getvalue()[14:])
    finally:
        win32clipboard.CloseClipboard()


def target_format(title: str) -> str:
    t = (title or "").casefold()
    if "excalidraw" in t:
        return "excalidraw"
    if "draw.io" in t or "diagrams.net" in t:
        return "drawio"
    return "image"


def prepare(args: dict[str, Any], window_title: str) -> dict[str, Any]:
    """Build the diagram or chart and put it on the clipboard. Returns what was made."""
    fmt = str(args.get("format") or "auto").lower()
    if fmt not in ("excalidraw", "drawio", "image"):
        fmt = target_format(window_title)
    title = str(args.get("title") or "").strip()
    chart = args.get("chart")
    if isinstance(chart, dict) and chart.get("series"):
        _set_clipboard(png=chart_png(chart, title))
        return {"kind": "chart", "format": "image", "what": f"{chart.get('type') or 'bar'} chart"}
    lay = layout(args)
    what = f"{len(lay['nodes'])} boxes and {len(lay['edges'])} arrows, {lay['direction']}"
    if fmt == "excalidraw":
        _set_clipboard(text=to_excalidraw(lay))
    elif fmt == "drawio":
        _set_clipboard(text=to_drawio(lay))
    else:
        _set_clipboard(png=diagram_png(lay))
    return {"kind": "diagram", "format": fmt, "what": what}
