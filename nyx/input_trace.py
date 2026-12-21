"""Optional log of every input Nyx sends (SLIP_INPUT_TRACE=path.jsonl): kind, screen x/y, time.
Used to film runs: the video puts a smooth cursor and the camera where the input really went."""
from __future__ import annotations

import json
import os
import threading
import time

_lock = threading.Lock()


def mark(kind: str, x: int | None = None, y: int | None = None, **extra) -> None:
    path = os.environ.get("SLIP_INPUT_TRACE")
    if not path:
        return
    row = {"t": time.time(), "kind": kind, "x": x, "y": y, **extra}
    try:
        with _lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    except Exception:
        pass
