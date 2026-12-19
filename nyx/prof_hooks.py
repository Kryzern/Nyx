"""SLIP_PROF=1: time chosen engine calls and print '[prof] name ms' lines (they land in the run
log via its stdout tee). For finding per-step overhead; off by default, zero cost when off."""
from __future__ import annotations

import functools
import time

TARGETS = {
    "v2_stream.StreamAgent": ("_focus_kind", "_focus_name", "_type_refusal", "_caret_field", "_controls",
                              "_observation", "_viewport_text", "_spawned_foreground", "_cmb_editable"),
    "v2_runtime.DisplayDesk": ("run", "keyboard_refusal", "_window_refusal", "_virtual_pointer_op"),
    "v2_runtime": ("_focused_id", "_focus_on_list", "_edit_probe"),
    "bg_input": ("browser_key", "press", "type_text", "click", "focused_in", "move"),
    "pointer.Overlay": ("show",),
    "v2_executor.Executor": ("execute", "_await_change"),
    "os_events.SceneBus": ("check", "wait_settled", "wait_evidence"),
    "v2_agent.ClosedLoopAgent": ("_target_ok", "_verify_click_point", "_build_step"),
}


def _wrap(owner, name, label):
    fn = getattr(owner, name, None)
    if fn is None or getattr(fn, "_prof", False):
        return

    @functools.wraps(fn)
    def inner(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            ms = (time.perf_counter() - t) * 1000
            if ms >= 15:
                print(f"[prof] {label} {ms:.0f}", flush=True)
    inner._prof = True
    setattr(owner, name, inner)


def install() -> None:
    import importlib
    for path, names in TARGETS.items():
        mod_name, _, cls = path.partition(".")
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        owner = getattr(mod, cls, None) if cls else mod
        if owner is None:
            continue
        for n in names:
            _wrap(owner, n, f"{cls or mod_name}.{n}")
