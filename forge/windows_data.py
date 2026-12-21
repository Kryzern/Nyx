"""Local-only preparation of a bounded, pinned OS-Atlas Windows sample."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import re
import struct
import zlib

from PIL import Image
import requests


ATLAS = "e3a4c90c5f6129c25efdaa0671b08a11f7cb8f3f"
BASE = f"https://huggingface.co/datasets/OS-Copilot/OS-Atlas-data/resolve/{ATLAS}/desktop_domain/"


def prefix(filename, size):
    with requests.get(BASE + filename, headers={"Range": f"bytes=0-{size-1}"},
                      stream=True, timeout=(10, 90)) as r:
        if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes 0-{size-1}/"):
            raise RuntimeError("Expected a bounded range response, not the entire archive")
        data = r.raw.read(size)
        if len(data) != size:
            raise IOError("Incomplete range")
        return data


def atlas_labels(raw):
    text = raw.decode("utf-8", errors="ignore").lstrip()
    if not text.startswith("["):
        raise ValueError("Expected OS-Atlas JSON array")
    decoder, index = json.JSONDecoder(), 1
    while index < len(text):
        while index < len(text) and text[index] in " \r\n\t,":
            index += 1
        try:
            row, index = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            break  # the last record in a byte range can be incomplete
        yield row["img_filename"], row["elements"]


def stored_images(data):
    """The pinned Windows ZIP stores PNGs without compression or data descriptors."""
    header = struct.Struct("<4s5H3I2H")
    at = 0
    while at + header.size <= len(data):
        sig, _, flags, method, _, _, crc, packed, size, name_len, extra = header.unpack_from(data, at)
        if sig != b"PK\x03\x04" or flags & 9 or method or packed != size:
            raise ValueError("Unexpected ZIP layout; do not infer sizes or extract paths")
        at += header.size
        name = data[at:at + name_len].decode("utf8")
        at += name_len + extra
        if at + size > len(data):
            break
        payload = data[at:at + size]
        at += size
        if zlib.crc32(payload) != crc:
            raise ValueError("Image CRC mismatch")
        if name.lower().endswith(".png"):
            yield name, payload


def box(values, size=(1, 1)):
    x, y, r, b = map(float, values)
    w, h = size
    if not all(map(math.isfinite, (x, y, r, b, w, h))) or not (0 <= x < r <= w and 0 <= y < b <= h):
        raise ValueError("Invalid XYXY coordinates")
    return [x / w, y / h, r / w, b / h]


def wave_desktop(row, allowed_sources):
    """For separately reviewed WaveUI sources only. Desktop is not necessarily Windows."""
    if row["source"] not in allowed_sources or row["platform"] not in ("desktop", "windows"):
        raise ValueError("Source not approved or not desktop")
    if tuple(row["resolution"]) != row["image"].size:
        raise ValueError("Resolution does not match image")
    return row["instruction"].strip(), box(row["bbox"], row["resolution"])


def uia_nodes(candidates, bounds):
    """Nyx ControlCandidate screen pixels -> crop-normalized boxes, preserving negative origins."""
    left, top, right, bottom = bounds
    nodes = []
    for c in candidates:
        if not c.enabled or c.source != "uia":
            continue
        x, y, r, b = c.bounds
        if left <= x < r <= right and top <= y < b <= bottom:
            nodes.append(dict(label=c.label, role=c.control_type, bbox=box(
                (x-left, y-top, r-left, b-top), (right-left, bottom-top))))
    return nodes


def prepare(out, mib):
    labels = dict(atlas_labels(prefix("windows_splited.json", 4 << 20)))
    raw = prefix("windows_image_aa", mib << 20)
    out.mkdir(parents=True, exist_ok=True)
    rows, seen, groups = [], set(), set()
    for name, data in stored_images(raw):
        if name not in labels:
            continue
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            w, h = im.size
            digest = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
        if digest in seen:
            continue
        # Keep all crops and before/after frames from the same event together.
        group = re.split(r"_(?:before|after|sub\d+)", name, maxsplit=1)[0]
        split = "dev" if int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 5 == 0 else "train"
        items = {}
        for item in labels[name]:
            label = " ".join(item["instruction"].split())
            if not label or len(label) > 256 or "<|" in label:
                continue
            try:
                target = box(item["bbox"])
            except (TypeError, ValueError):
                continue
            items.setdefault(label.casefold(), set()).add(tuple(target))
        example = [dict(source="OS-Copilot/OS-Atlas-data", revision=ATLAS, group=group,
                        image=digest + ".png", size=[w, h], instruction=label, bbox=next(iter(boxes)),
                        uia=[], split=split) for label, boxes in items.items() if len(boxes) == 1]
        if example:
            seen.add(digest)
            groups.add(group)
            (out / (digest + ".png")).write_bytes(data)
            rows.extend(example)
    counts = {s: sum(row["split"] == s for row in rows) for s in ("train", "dev")}
    if not all(counts.values()):
        raise ValueError("Need more event groups for a nonempty split. Increase --mib.")
    manifest = out / "grounding.jsonl"
    tmp = manifest.with_suffix(".part")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    tmp.replace(manifest)
    print(dict(images=len(seen), groups=len(groups), **counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mib", type=int, choices=range(8, 257), default=32, metavar="8..256")
    opts = p.parse_args()
    prepare(opts.out, opts.mib)
