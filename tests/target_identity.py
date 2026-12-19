"""Fail-closed target identity recheck for queued V2 steps.

The planner binds the control it snapped to at plan time. Immediately before
dispatch the runtime samples fresh local candidates (UIA/OCR) and/or a frame
covering the target, then calls `TargetGuard.check()`. Any doubt is a refusal:
this module never guesses the nearest match.

It does not capture pixels or query UIA/OCR. A `LiveTargetView` carries what an
adapter observed, with its own timestamp; the guard enforces that the view is
fresh. Composition with the executor is one attribute:

    guard = TargetGuard(sampler=lambda: LiveTargetView(
        timestamp_ns=perf_counter_ns(),
        candidates=uia_candidates(),
        frame_rgb=frame,
        frame_bounds=window_rect,
        root=hwnd,
    ))
    guard.bind(TargetKey(point=decision.point, label="Save",
                         bounds=candidate.bounds, root=hwnd))
    step = Step(..., target_ok=guard.check_ok)

The action should use the point the guard returns (`last_verdict.point`) when it
can, because that is the freshly re-identified center. Drifts are deliberately
tight: if the target moved more than a few pixels, replan instead of clicking a
stale location.

Two identity signals are supported, and both must pass when both are bound:
a unique enabled UIA/OCR label (+ optional control type) and a unique visual
anchor patch. Two identical labels always refuse, even if one is nearer.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]

import threading
from dataclasses import dataclass, replace
from time import perf_counter_ns
from typing import Callable, Sequence

import numpy as np

from live_perception import ControlCandidate, TargetGrounder
from v2_contract import Point, Rect


REASONS = frozenset({
    "ok",
    "not_bound",
    "no_sampler",
    "sampler_error",
    "stale_view",
    "root_changed",
    "target_missing",
    "ambiguous_identity",
    "target_moved",
    "no_frame",
    "target_not_in_view",
    "invalid_patch",
    "anchor_error",
    "anchor_outside_search",
    "anchor_moved",
    "signals_disagree",
})


def _norm_label(label: str) -> str:
    return " ".join(label.split()).casefold()


def _dist(a: Point, b: Point) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _inflate(rect: Rect, px: int) -> Rect:
    return (rect[0] - px, rect[1] - px, rect[2] + px, rect[3] + px)


def _intersects(a: Rect, b: Rect) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _contains(outer: Rect, inner: Rect) -> bool:
    return (outer[0] <= inner[0] and outer[1] <= inner[1]
            and inner[2] <= outer[2] and inner[3] <= outer[3])


def _area(rect: Rect) -> int:
    return max(0, rect[2] - rect[0]) * max(0, rect[3] - rect[1])


def _center(rect: Rect) -> Point:
    return ((rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2)


def _image_box(rect: Rect, bounds: Rect, size: tuple[int, int]) -> Rect | None:
    """Map a screen rect to a half-open pixel box in an image covering bounds.

    Same rounding as live_perception._screen_rect_to_image_box; duplicated here
    to keep this module independent of a private helper.
    """
    left = max(rect[0], bounds[0])
    top = max(rect[1], bounds[1])
    right = min(rect[2], bounds[2])
    bottom = min(rect[3], bounds[3])
    if right <= left or bottom <= top:
        return None
    bw, bh = bounds[2] - bounds[0], bounds[3] - bounds[1]
    iw, ih = size
    if bw <= 0 or bh <= 0 or iw <= 0 or ih <= 0:
        return None
    sx, sy = iw / bw, ih / bh
    il = max(0, min(iw - 1, int((left - bounds[0]) * sx)))
    it = max(0, min(ih - 1, int((top - bounds[1]) * sy)))
    ir = max(il + 1, min(iw, int(round((right - bounds[0]) * sx))))
    ib = max(it + 1, min(ih, int(round((bottom - bounds[1]) * sy))))
    return (il, it, ir, ib)


@dataclass(frozen=True, slots=True)
class LiveTargetView:
    """One fresh local observation used to recheck identity.

    `candidates` are enabled/disabled UIA/OCR controls in primary-screen pixels.
    `frame_rgb` covers exactly `frame_bounds` (half-open primary-screen LTRB).
    `root` is the top-level window the sample belongs to, when known.
    A timestamp in the future or older than the guard's age limit is refused.
    """

    timestamp_ns: int
    candidates: Sequence[ControlCandidate] = ()
    frame_rgb: np.ndarray | None = None
    frame_bounds: Rect | None = None
    root: int | None = None

    def __post_init__(self) -> None:
        if (self.frame_rgb is None) != (self.frame_bounds is None):
            raise ValueError("frame_rgb and frame_bounds must be provided together")
        if self.frame_rgb is not None:
            if self.frame_rgb.ndim != 3 or self.frame_rgb.shape[2] != 3:
                raise ValueError("frame_rgb must be an H x W x 3 RGB array")
            if self.frame_rgb.shape[0] < 2 or self.frame_rgb.shape[1] < 2:
                raise ValueError("frame_rgb is too small")
        if self.frame_bounds is not None and _area(self.frame_bounds) <= 0:
            raise ValueError("frame_bounds must have positive area")


@dataclass(frozen=True, slots=True)
class TargetKey:
    """What the planner bound. `point` is the exact pixel the action would use."""

    point: Point
    label: str | None = None
    control_type: str = ""
    bounds: Rect | None = None
    root: int | None = None
    patch: np.ndarray | None = None
    search_bounds: Rect | None = None


@dataclass(frozen=True, slots=True)
class IdentityVerdict:
    ok: bool
    point: Point | None
    reason: str
    checked_ns: int


def _refuse(reason: str, now_ns: int) -> IdentityVerdict:
    assert reason in REASONS and reason != "ok"
    return IdentityVerdict(False, None, reason, now_ns)


def _accept(point: Point, now_ns: int) -> IdentityVerdict:
    return IdentityVerdict(True, point, "ok", now_ns)


class TargetGuard:
    """Bind once at plan time; recheck against a fresh view right before input.

    `sampler` is called by `check()` when no view is passed. `check_ok` matches
    the executor's `Step.target_ok: Callable[[], bool]`.
    """

    def __init__(
        self,
        sampler: Callable[[], LiveTargetView] | None = None,
        *,
        max_label_drift_px: float = 8.0,
        max_anchor_drift_px: float = 6.0,
        max_view_age_ms: float = 250.0,
        cross_signal_px: float = 48.0,
        search_pad_px: int = 24,
        max_search_px: int = 160,
        min_anchor_score: float = 0.85,
        anchor_uniqueness_margin: float = 0.08,
        anchor_stride: int = 2,
        clock_ns: Callable[[], int] = perf_counter_ns,
    ) -> None:
        for name, value in (("max_label_drift_px", max_label_drift_px),
                            ("max_anchor_drift_px", max_anchor_drift_px),
                            ("max_view_age_ms", max_view_age_ms),
                            ("cross_signal_px", cross_signal_px)):
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if search_pad_px < 0:
            raise ValueError("search_pad_px must be non-negative")
        if max_search_px < 16:
            raise ValueError("max_search_px must be at least 16")
        self.sampler = sampler
        self.max_label_drift_px = float(max_label_drift_px)
        self.max_anchor_drift_px = float(max_anchor_drift_px)
        self.max_view_age_ns = int(max_view_age_ms * 1e6)
        self.cross_signal_px = float(cross_signal_px)
        self.search_pad_px = int(search_pad_px)
        self.max_search_px = int(max_search_px)
        self.min_anchor_score = float(min_anchor_score)
        self.anchor_uniqueness_margin = float(anchor_uniqueness_margin)
        self.anchor_stride = max(1, int(anchor_stride))
        self._clock_ns = clock_ns
        self._lock = threading.Lock()
        self._key: TargetKey | None = None
        self._last: IdentityVerdict | None = None

    # -- plan time --------------------------------------------------------
    def bind(self, key: TargetKey) -> TargetKey:
        """Freeze the identity the action was planned against.

        Raises ValueError when the key cannot be verified locally: a label-only
        key with no point is fine, but a key with neither label nor patch is not.
        The patch is copied so later mutation by the caller cannot change it.
        """
        label = _norm_label(key.label) if key.label and key.label.strip() else None
        patch = key.patch
        if patch is not None:
            patch = np.asarray(patch)
            if patch.ndim != 3 or patch.shape[2] != 3 or min(patch.shape[:2]) < 4:
                raise ValueError("patch must be an H x W x 3 RGB array, at least 4 x 4")
            if patch.dtype != np.uint8:
                raise ValueError("patch must be uint8 RGB")
            if max(patch.shape[:2]) * 2 > self.max_search_px:
                raise ValueError("patch is too large for the local identity search; "
                                 "use a smaller distinctive crop")
            patch = patch.copy()
        if label is None and patch is None:
            raise ValueError("target key needs a label or a visual patch")
        if key.bounds is not None and _area(key.bounds) <= 0:
            raise ValueError("bounds must have positive area")
        if key.search_bounds is not None and _area(key.search_bounds) <= 0:
            raise ValueError("search_bounds must have positive area")
        point = (int(key.point[0]), int(key.point[1]))
        bound = replace(key, point=point, label=label, patch=patch,
                        control_type=key.control_type.strip())
        with self._lock:
            self._key = bound
        return bound

    @property
    def last_verdict(self) -> IdentityVerdict | None:
        with self._lock:
            return self._last

    # -- input-time check -------------------------------------------------
    def check(self, view: LiveTargetView | None = None) -> IdentityVerdict:
        with self._lock:
            key = self._key
        if key is None:
            verdict = _refuse("not_bound", self._clock_ns())
        else:
            verdict = self._check_key(key, view)
        with self._lock:
            # Do not let a check racing with bind overwrite a newer binding's verdict.
            if self._key is key:
                self._last = verdict
        return verdict

    def check_ok(self) -> bool:
        """Executor predicate: True only when the fresh identity check passes."""
        return self.check().ok

    def _check_key(self, key: TargetKey, view: LiveTargetView | None) -> IdentityVerdict:
        if view is None:
            if self.sampler is None:
                return _refuse("no_sampler", self._clock_ns())
            try:
                view = self.sampler()
            except Exception:
                return _refuse("sampler_error", self._clock_ns())
        # Read the clock AFTER the sampler returns: samplers stamp their own view
        # with perf_counter_ns(), so a clock read before sampling would make a
        # fresh view look like it came from the future and refuse every step.
        now = self._clock_ns()
        if view is None:
            return _refuse("sampler_error", now)

        age = now - view.timestamp_ns
        if age < 0 or age > self.max_view_age_ns:
            return _refuse("stale_view", now)
        if key.root is not None and view.root != key.root:
            return _refuse("root_changed", now)

        signals: list[IdentityVerdict] = []
        if key.label is not None:
            verdict = self._check_label(key, view, now)
            if not verdict.ok:
                return verdict
            signals.append(verdict)
        if key.patch is not None:
            verdict = self._check_anchor(key, view, now)
            if not verdict.ok:
                return verdict
            signals.append(verdict)
        if not signals:
            return _refuse("not_bound", now)
        if len(signals) == 2:
            first, second = signals
            if _dist(first.point, second.point) > self.cross_signal_px:
                return _refuse("signals_disagree", now)
        # The view must still be fresh after matching: a slow anchor search is
        # itself a reason to re-observe rather than dispatch on old identity.
        end = self._clock_ns()
        if end < view.timestamp_ns or end - view.timestamp_ns > self.max_view_age_ns:
            return _refuse("stale_view", end)
        # The label center is the authoritative click target; the anchor is
        # corroboration unless no label was bound.
        return _accept(signals[0].point, end)

    def _check_label(self, key: TargetKey, view: LiveTargetView, now: int) -> IdentityVerdict:
        wanted_type = _norm_label(key.control_type)
        matches = [
            c for c in view.candidates
            if c.enabled
            and _norm_label(c.label) == key.label
            and (not wanted_type or _norm_label(c.control_type) == wanted_type)
        ]
        if not matches:
            return _refuse("target_missing", now)
        if len(matches) > 1:
            # Deliberately no nearest-match tie-break: two identical controls can
            # swap places, and the queue was planned against a particular one.
            return _refuse("ambiguous_identity", now)
        hit = matches[0]
        if _dist(hit.center, key.point) > self.max_label_drift_px:
            return _refuse("target_moved", now)
        return _accept(hit.center, now)

    def _check_anchor(self, key: TargetKey, view: LiveTargetView, now: int) -> IdentityVerdict:
        if key.patch is None or view.frame_rgb is None or view.frame_bounds is None:
            return _refuse("no_frame", now)
        frame = view.frame_rgb
        frame_bounds = view.frame_bounds
        probe = (key.point[0], key.point[1], key.point[0] + 1, key.point[1] + 1)
        if not _contains(frame_bounds, probe):
            return _refuse("target_not_in_view", now)

        if key.search_bounds is not None:
            search = key.search_bounds
        elif key.bounds is not None:
            search = _inflate(key.bounds, self.search_pad_px)
        else:
            search = _inflate(probe, self.search_pad_px)
        if not _contains(search, probe):
            return _refuse("anchor_outside_search", now)
        # Identity recheck is a local confirmation, not a global search. Cap the
        # neighborhood so a huge control cannot make the check slow or ambiguous.
        half = self.max_search_px // 2
        local = (key.point[0] - half, key.point[1] - half,
                 key.point[0] + half, key.point[1] + half)
        search = (max(search[0], local[0]), max(search[1], local[1]),
                  min(search[2], local[2]), min(search[3], local[3]))
        if _area(search) <= 0 or not _intersects(search, frame_bounds):
            return _refuse("target_not_in_view", now)

        region = (max(search[0], frame_bounds[0]), max(search[1], frame_bounds[1]),
                  min(search[2], frame_bounds[2]), min(search[3], frame_bounds[3]))
        box = _image_box(region, frame_bounds, (frame.shape[1], frame.shape[0]))
        if box is None:
            return _refuse("target_not_in_view", now)
        left, top, right, bottom = box
        crop = frame[top:bottom, left:right]
        if key.patch.shape[0] > crop.shape[0] or key.patch.shape[1] > crop.shape[1]:
            return _refuse("target_not_in_view", now)

        point, reason = TargetGrounder.match_visual_anchor(
            crop, key.patch, region,
            min_score=self.min_anchor_score,
            uniqueness_margin=self.anchor_uniqueness_margin,
            stride=self.anchor_stride,
        )
        if point is None:
            if reason == "ambiguous_visual_anchor":
                return _refuse("ambiguous_identity", now)
            if reason in ("invalid_patch", "flat_patch"):
                return _refuse("invalid_patch", now)
            if reason == "anchor_not_found":
                return _refuse("target_missing", now)
            return _refuse("anchor_error", now)
        if not _contains(search, (point[0], point[1], point[0] + 1, point[1] + 1)):
            return _refuse("anchor_outside_search", now)
        if _dist(point, key.point) > self.max_anchor_drift_px:
            return _refuse("anchor_moved", now)
        return _accept(point, now)
