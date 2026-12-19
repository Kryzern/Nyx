"""Permission mode for live runs.

bypass: the user's own choice (bar /settings -> Permissions: Bypass, or SLIP_BYPASS=1).
Turns off the guards that refuse ordinary steps (leaving or closing the window or tab,
alt+f4, last tab, input on another window, keys while another window has focus) and
runs send/delete/submit steps without asking.

Kept on in every mode: the sandbox fences of test runs (--sandbox), the user's
takeover (own mouse or keys, double Esc, stop button).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

SETTINGS = Path(__file__).resolve().parents[1] / "results" / "settings.json"


def bypass() -> bool:
    env = os.environ.get("SLIP_BYPASS")
    if env is not None:
        return env not in ("", "0")
    try:
        return str(json.loads(SETTINGS.read_text(encoding="utf8")).get("permissions", "")).lower() == "bypass"
    except Exception:
        return False
