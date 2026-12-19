"""Perception, frame packaging arms, hybrid grounding, and TPM metering for Slipstream V2.

Owns only live_perception.py (paired with test_live_perception.py).
Imports frozen records directly from v2_contract.py and makes no live API calls.
"""
from __future__ import annotations

import io
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Literal, Protocol, Sequence

import numpy as np
from PIL import Image

from v2_contract import Decision, Observation, Point, Rect, SceneEvent

DeliveryArm = Literal[
    "ordered_jpeg",
    "change_crop_overview",
    "stitched_atlas",
    "persistent_video",
]

DEFAULT_TPM_BUDGET = 65_000


@dataclass(frozen=True, slots=True)
class ControlCandidate:
    """Local UIA or OCR control candidate in primary-screen half-open LTRB pixels."""

    label: str
    bounds: Rect
    source: Literal["uia", "ocr", "anchor"] = "uia"
    control_type: str = ""
    enabled: bool = True

    @property
    def center(self) -> Point:
        left, top, right, bottom = self.bounds
        return ((left + right) // 2, (top + bottom) // 2)


@dataclass(frozen=True, slots=True)
class ModelIntent:
    """Structured model reply before local grounding and generation validation."""

    scene_id: int
    intent_id: int
    target_label: str | None = None
    coarse_point: Point | None = None
    point_space: Literal["screen", "image", "atlas"] = "screen"
    request_crop: Rect | None = None
    commit_barrier: bool = False
    expected_change_rect: Rect | None = None
    sent_ns: int | None = None
    first_output_ns: int | None = None
    tool_ns: int | None = None
    tokens: int | None = None


@dataclass(frozen=True, slots=True)
class FramePayload:
    """Packaged frame(s) sent to a LiveTransport under one of the benchmark arms."""

    arm: DeliveryArm
    scene_id: int
    intent_id: int
    bounds: Rect
    images: tuple[bytes, ...]
    image_size: tuple[int, int]
    tile_map: tuple[tuple[Rect, Rect], ...] = ()
    changed_rects: tuple[Rect, ...] = ()
    instruction: str = ""
    is_crop_refinement: bool = False


class LiveTransport(Protocol):
    """Async transport abstraction (fake/replay in tests, Gemini Live in runtime)."""

    async def infer(self, payload: FramePayload) -> ModelIntent:
        ...


CandidateProvider = Callable[[Observation], Sequence[ControlCandidate]]


class TokenBudgetMeter:
    """Rolling 60-second meter for SDK-reported tokens (never estimated from JPEG bytes)."""

    WINDOW_NS = 60_000_000_000

    def __init__(
        self,
        budget_tpm: int = DEFAULT_TPM_BUDGET,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        if budget_tpm <= 0:
            raise ValueError("budget_tpm must be positive")
        self.budget_tpm = budget_tpm
        self._clock_ns = clock_ns
        self._entries: deque[tuple[int, int]] = deque()
        self._window_sum = 0
        self.total_tokens = 0
        self.unmetered_calls = 0

    def _prune(self, now_ns: int) -> None:
        cutoff = now_ns - self.WINDOW_NS
        while self._entries and self._entries[0][0] <= cutoff:
            _, old_tokens = self._entries.popleft()
            self._window_sum -= old_tokens

    def record(self, tokens: int | None, now_ns: int | None = None) -> int:
        ts = self._clock_ns() if now_ns is None else now_ns
        self._prune(ts)
        if tokens is None:
            self.unmetered_calls += 1
        elif tokens > 0:
            self._entries.append((ts, tokens))
            self._window_sum += tokens
            self.total_tokens += tokens
        return self._window_sum

    def tpm(self, now_ns: int | None = None) -> int:
        ts = self._clock_ns() if now_ns is None else now_ns
        self._prune(ts)
        return self._window_sum

    def within_budget(self, now_ns: int | None = None) -> bool:
        return self.tpm(now_ns) < self.budget_tpm

    def remaining(self, now_ns: int | None = None) -> int:
        return max(0, self.budget_tpm - self.tpm(now_ns))


def _clamp_rect(rect: Rect, bounds: Rect) -> Rect | None:
    left = max(rect[0], bounds[0])
    top = max(rect[1], bounds[1])
    right = min(rect[2], bounds[2])
    bottom = min(rect[3], bounds[3])
    if right <= left or bottom <= top:
        return None
    return (left, top, right, bottom)


def _pad_and_clamp(rect: Rect, bounds: Rect, pad_px: int) -> Rect | None:
    padded = (rect[0] - pad_px, rect[1] - pad_px, rect[2] + pad_px, rect[3] + pad_px)
    return _clamp_rect(padded, bounds)


def _union_rects(rects: Sequence[Rect]) -> Rect | None:
    if not rects:
        return None
    return (
        min(r[0] for r in rects),
        min(r[1] for r in rects),
        max(r[2] for r in rects),
        max(r[3] for r in rects),
    )


def _rect_contained_in(inner: Rect, outer: Rect) -> bool:
    return (
        inner[0] >= outer[0]
        and inner[1] >= outer[1]
        and inner[2] <= outer[2]
        and inner[3] <= outer[3]
    )


def _rect_area(rect: Rect) -> int:
    return max(0, rect[2] - rect[0]) * max(0, rect[3] - rect[1])


def _scope_image_to_bounds(
    img: Image.Image,
    obs_bounds: Rect,
    window_scope: Rect | None,
) -> tuple[Image.Image, Rect] | None:
    if window_scope is None:
        return img, obs_bounds
    clamped = _clamp_rect(window_scope, obs_bounds)
    if clamped is None:
        return None
    box = _screen_rect_to_image_box(clamped, obs_bounds, img.size)
    if box is None:
        return None
    return img.crop(box), clamped


def _encode_jpeg(img: Image.Image, quality: int = 80) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue()


def _decode_jpeg(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as im:
        return im.convert("RGB")


def _screen_rect_to_image_box(
    rect: Rect,
    bounds: Rect,
    img_size: tuple[int, int],
) -> Rect | None:
    clamped = _clamp_rect(rect, bounds)
    if clamped is None:
        return None
    bw = bounds[2] - bounds[0]
    bh = bounds[3] - bounds[1]
    if bw <= 0 or bh <= 0:
        return None
    iw, ih = img_size
    sx = iw / bw
    sy = ih / bh
    left = max(0, min(iw - 1, int((clamped[0] - bounds[0]) * sx)))
    top = max(0, min(ih - 1, int((clamped[1] - bounds[1]) * sy)))
    right = max(left + 1, min(iw, int(round((clamped[2] - bounds[0]) * sx))))
    bottom = max(top + 1, min(ih, int(round((clamped[3] - bounds[1]) * sy))))
    return (left, top, right, bottom)


def map_image_point_to_screen(
    point: Point,
    img_size: tuple[int, int],
    bounds: Rect,
) -> Point:
    """Map an (x, y) pixel point in an image covering `bounds` to primary-screen pixels."""
    iw, ih = img_size
    bw = bounds[2] - bounds[0]
    bh = bounds[3] - bounds[1]
    if iw <= 0 or ih <= 0 or bw <= 0 or bh <= 0:
        return (bounds[0], bounds[1])
    x = bounds[0] + int(round((point[0] / iw) * bw))
    y = bounds[1] + int(round((point[1] / ih) * bh))
    x = max(bounds[0], min(bounds[2] - 1, x))
    y = max(bounds[1], min(bounds[3] - 1, y))
    return (x, y)


def map_atlas_point_to_screen(
    point: Point,
    tile_map: Sequence[tuple[Rect, Rect]],
) -> Point | None:
    """Map a point inside a stitched dirty-rect atlas back to primary-screen pixels."""
    px, py = point
    for atlas_rect, screen_rect in tile_map:
        al, at, ar, ab = atlas_rect
        if al <= px < ar and at <= py < ab:
            aw = ar - al
            ah = ab - at
            sw = screen_rect[2] - screen_rect[0]
            sh = screen_rect[3] - screen_rect[1]
            sx = screen_rect[0] + int(round(((px - al) / aw) * sw))
            sy = screen_rect[1] + int(round(((py - at) / ah) * sh))
            sx = max(screen_rect[0], min(screen_rect[2] - 1, sx))
            sy = max(screen_rect[1], min(screen_rect[3] - 1, sy))
            return (sx, sy)
    return None


class FramePackager:
    """Builds FramePayloads for each Slipstream V2 perception arm."""

    def __init__(
        self,
        overview_max_px: int = 256,
        crop_pad_px: int = 24,
        jpeg_quality: int = 80,
        max_atlas_tiles: int = 6,
        max_crop_area_ratio: float = 0.55,
    ) -> None:
        self.overview_max_px = overview_max_px
        self.crop_pad_px = crop_pad_px
        self.jpeg_quality = jpeg_quality
        self.max_atlas_tiles = max_atlas_tiles
        self.max_crop_area_ratio = max_crop_area_ratio

    def pack_ordered_jpeg(
        self,
        obs: Observation,
        window_scope: Rect | None = None,
    ) -> FramePayload | None:
        img = _decode_jpeg(obs.jpeg)
        scoped = _scope_image_to_bounds(img, obs.bounds, window_scope)
        if scoped is None:
            return None
        scoped_img, effective_bounds = scoped
        jpeg_bytes = obs.jpeg if effective_bounds == obs.bounds else _encode_jpeg(scoped_img, self.jpeg_quality)
        return FramePayload(
            arm="ordered_jpeg",
            scene_id=obs.scene_id,
            intent_id=obs.intent_id,
            bounds=effective_bounds,
            images=(jpeg_bytes,),
            image_size=scoped_img.size,
            instruction=obs.instruction,
        )

    def pack_change_crop_overview(
        self,
        obs: Observation,
        dirty_rects: Sequence[Rect],
        window_scope: Rect | None = None,
    ) -> FramePayload | None:
        img = _decode_jpeg(obs.jpeg)
        scoped = _scope_image_to_bounds(img, obs.bounds, window_scope)
        if scoped is None:
            return None
        scoped_img, effective_bounds = scoped
        overview = scoped_img.copy()
        overview.thumbnail((self.overview_max_px, self.overview_max_px), Image.Resampling.BILINEAR)
        overview_bytes = _encode_jpeg(overview, quality=self.jpeg_quality)

        clamped = tuple(
            r for r in (_pad_and_clamp(d, effective_bounds, self.crop_pad_px) for d in dirty_rects)
            if r is not None
        )
        union = _union_rects(clamped)
        if union is None:
            return FramePayload(
                arm="change_crop_overview",
                scene_id=obs.scene_id,
                intent_id=obs.intent_id,
                bounds=effective_bounds,
                images=(overview_bytes,),
                image_size=overview.size,
                changed_rects=(),
                instruction=obs.instruction,
            )

        # Avoid sending overview + nearly full-window crop (~2x tokens): send one scoped frame instead.
        scope_area = _rect_area(effective_bounds)
        if scope_area > 0 and (_rect_area(union) / scope_area) > self.max_crop_area_ratio:
            full_bytes = obs.jpeg if effective_bounds == obs.bounds else _encode_jpeg(scoped_img, self.jpeg_quality)
            return FramePayload(
                arm="change_crop_overview",
                scene_id=obs.scene_id,
                intent_id=obs.intent_id,
                bounds=effective_bounds,
                images=(full_bytes,),
                image_size=scoped_img.size,
                changed_rects=clamped,
                instruction=obs.instruction,
            )

        box = _screen_rect_to_image_box(union, effective_bounds, scoped_img.size)
        if box is None:
            return FramePayload(
                arm="change_crop_overview",
                scene_id=obs.scene_id,
                intent_id=obs.intent_id,
                bounds=effective_bounds,
                images=(overview_bytes,),
                image_size=overview.size,
                changed_rects=clamped,
                instruction=obs.instruction,
            )

        crop_bytes = _encode_jpeg(scoped_img.crop(box), quality=self.jpeg_quality)
        return FramePayload(
            arm="change_crop_overview",
            scene_id=obs.scene_id,
            intent_id=obs.intent_id,
            bounds=effective_bounds,
            images=(overview_bytes, crop_bytes),
            image_size=overview.size,
            changed_rects=clamped,
            instruction=obs.instruction,
        )

    def pack_stitched_atlas(
        self,
        obs: Observation,
        dirty_rects: Sequence[Rect],
        window_scope: Rect | None = None,
    ) -> FramePayload | None:
        img = _decode_jpeg(obs.jpeg)
        scoped = _scope_image_to_bounds(img, obs.bounds, window_scope)
        if scoped is None:
            return None
        scoped_img, effective_bounds = scoped
        clamped: list[Rect] = []
        for d in dirty_rects[: self.max_atlas_tiles]:
            r = _pad_and_clamp(d, effective_bounds, self.crop_pad_px)
            if r is not None:
                clamped.append(r)

        if not clamped:
            return self.pack_change_crop_overview(obs, (), window_scope=window_scope)

        tiles: list[tuple[Image.Image, Rect]] = []
        for rect in clamped:
            box = _screen_rect_to_image_box(rect, effective_bounds, scoped_img.size)
            if box is not None:
                tiles.append((scoped_img.crop(box), rect))

        if not tiles:
            return self.pack_change_crop_overview(obs, (), window_scope=window_scope)

        gap = 4
        atlas_w = sum(t.size[0] for t, _ in tiles) + gap * (len(tiles) - 1)
        atlas_h = max(t.size[1] for t, _ in tiles)
        atlas = Image.new("RGB", (atlas_w, atlas_h), (0, 0, 0))

        tile_map: list[tuple[Rect, Rect]] = []
        x_cursor = 0
        for tile_img, screen_rect in tiles:
            tw, th = tile_img.size
            atlas.paste(tile_img, (x_cursor, 0))
            tile_map.append(((x_cursor, 0, x_cursor + tw, th), screen_rect))
            x_cursor += tw + gap

        atlas_bytes = _encode_jpeg(atlas, quality=self.jpeg_quality)
        return FramePayload(
            arm="stitched_atlas",
            scene_id=obs.scene_id,
            intent_id=obs.intent_id,
            bounds=effective_bounds,
            images=(atlas_bytes,),
            image_size=atlas.size,
            tile_map=tuple(tile_map),
            changed_rects=tuple(clamped),
            instruction=obs.instruction,
        )

    def pack_roi_crop(self, obs: Observation, roi: Rect) -> FramePayload | None:
        img = _decode_jpeg(obs.jpeg)
        clamped = _pad_and_clamp(roi, obs.bounds, self.crop_pad_px)
        if clamped is None:
            return None
        box = _screen_rect_to_image_box(clamped, obs.bounds, img.size)
        if box is None:
            return None
        crop = img.crop(box)
        return FramePayload(
            arm="change_crop_overview",
            scene_id=obs.scene_id,
            intent_id=obs.intent_id,
            bounds=clamped,
            images=(_encode_jpeg(crop, quality=self.jpeg_quality),),
            image_size=crop.size,
            changed_rects=(clamped,),
            instruction=obs.instruction,
            is_crop_refinement=True,
        )

    def pack_persistent_video(
        self,
        obs: Observation,
        last_sent_ns: int | None,
        min_interval_ns: int = 1_000_000_000,
        window_scope: Rect | None = None,
    ) -> FramePayload | None:
        if last_sent_ns is not None and (obs.timestamp_ns - last_sent_ns) < min_interval_ns:
            return None
        img = _decode_jpeg(obs.jpeg)
        scoped = _scope_image_to_bounds(img, obs.bounds, window_scope)
        if scoped is None:
            return None
        scoped_img, effective_bounds = scoped
        jpeg_bytes = obs.jpeg if effective_bounds == obs.bounds else _encode_jpeg(scoped_img, self.jpeg_quality)
        return FramePayload(
            arm="persistent_video",
            scene_id=obs.scene_id,
            intent_id=obs.intent_id,
            bounds=effective_bounds,
            images=(jpeg_bytes,),
            image_size=scoped_img.size,
            instruction=obs.instruction,
        )


def _dist_sq(a: Point, b: Point) -> int:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def _point_in_rect(point: Point, rect: Rect) -> bool:
    return rect[0] <= point[0] < rect[2] and rect[1] <= point[1] < rect[3]


class TargetGrounder:
    """Snaps coarse Live intent to unique local UIA/OCR controls or unique visual anchors.

    Refuses (returns None) whenever multiple indistinguishable controls match.
    """

    def __init__(self, proximity_px: int = 48, unique_distance_ratio: float = 0.5) -> None:
        self.proximity_px = proximity_px
        self.unique_distance_ratio = unique_distance_ratio

    def snap_to_control(
        self,
        intent: ModelIntent,
        candidates: Sequence[ControlCandidate],
        screen_point: Point | None,
    ) -> tuple[Point | None, str]:
        enabled = [c for c in candidates if c.enabled]

        if intent.target_label:
            needle = intent.target_label.strip().lower()
            exact = [c for c in enabled if c.label.strip().lower() == needle]
            matches = exact if exact else [
                c for c in enabled if needle and needle in c.label.strip().lower()
            ]
            if len(matches) == 1:
                return (matches[0].center, "unique_label_snap")
            if len(matches) > 1:
                if screen_point is None:
                    return (None, "ambiguous_label_match")
                ranked = sorted(matches, key=lambda c: _dist_sq(c.center, screen_point))
                best_d = _dist_sq(ranked[0].center, screen_point) ** 0.5
                second_d = _dist_sq(ranked[1].center, screen_point) ** 0.5
                if best_d <= self.proximity_px and (
                    second_d == 0 or best_d <= second_d * self.unique_distance_ratio
                ):
                    return (ranked[0].center, "disambiguated_label_snap")
                return (None, "ambiguous_label_match")

        if screen_point is not None:
            containing = [c for c in enabled if _point_in_rect(screen_point, c.bounds)]
            if len(containing) == 1:
                return (containing[0].center, "unique_point_snap")
            if len(containing) > 1:
                # Prefer smallest nested control if strictly smaller than others
                areas = sorted(
                    containing,
                    key=lambda c: (c.bounds[2] - c.bounds[0]) * (c.bounds[3] - c.bounds[1]),
                )
                a0 = (areas[0].bounds[2] - areas[0].bounds[0]) * (areas[0].bounds[3] - areas[0].bounds[1])
                a1 = (areas[1].bounds[2] - areas[1].bounds[0]) * (areas[1].bounds[3] - areas[1].bounds[1])
                if a0 < a1:
                    return (areas[0].center, "innermost_point_snap")
                return (None, "ambiguous_overlapping_controls")
            return (screen_point, "direct_canvas_point")

        return (None, "no_target")

    @staticmethod
    def match_visual_anchor(
        frame_rgb: np.ndarray,
        patch_rgb: np.ndarray,
        bounds: Rect,
        min_score: float = 0.85,
        uniqueness_margin: float = 0.08,
        stride: int = 2,
    ) -> tuple[Point | None, str]:
        """Pure-NumPy normalized cross-correlation anchor check for unlabeled canvas controls.

        Refuses when two non-overlapping regions match within `uniqueness_margin`.
        """
        fh, fw = frame_rgb.shape[:2]
        ph, pw = patch_rgb.shape[:2]
        if ph <= 0 or pw <= 0 or ph > fh or pw > fw:
            return (None, "invalid_patch")

        f_gray = frame_rgb.astype(np.float32).mean(axis=2)
        p_gray = patch_rgb.astype(np.float32).mean(axis=2)
        p_zero = p_gray - p_gray.mean()
        p_norm = float(np.linalg.norm(p_zero))
        if p_norm < 1e-5:
            return (None, "flat_patch")

        ys = range(0, fh - ph + 1, max(1, stride))
        xs = range(0, fw - pw + 1, max(1, stride))
        scores: list[tuple[float, int, int]] = []
        for y in ys:
            for x in xs:
                window = f_gray[y : y + ph, x : x + pw]
                w_zero = window - window.mean()
                w_norm = float(np.linalg.norm(w_zero))
                if w_norm < 1e-5:
                    continue
                score = float(np.sum(w_zero * p_zero) / (w_norm * p_norm))
                if score >= min_score:
                    scores.append((score, x, y))

        if not scores:
            return (None, "anchor_not_found")

        scores.sort(key=lambda item: item[0], reverse=True)
        best_score, bx, by = scores[0]

        for score, x, y in scores[1:]:
            if abs(x - bx) >= pw // 2 or abs(y - by) >= ph // 2:
                if best_score - score < uniqueness_margin:
                    return (None, "ambiguous_visual_anchor")
                break

        center_img = (bx + pw // 2, by + ph // 2)
        return (map_image_point_to_screen(center_img, (fw, fh), bounds), "unique_visual_anchor")


class LivePerceptionPipeline:
    """Implements Devin's benchmark adapter (`async def decide(obs: Observation) -> Decision`).

    Enforces:
    - Scene/intent generation checks and override invalidation
    - SDK-reported 65k TPM budget gating
    - Commit-barrier refusal unless explicitly authorized
    - Optional one-step sharp ROI crop refinement for unlabeled canvas regions
    - Unique UIA/OCR snapping with refusal on ambiguity
    """

    def __init__(
        self,
        transport: LiveTransport,
        arm: DeliveryArm = "change_crop_overview",
        packager: FramePackager | None = None,
        grounder: TargetGrounder | None = None,
        meter: TokenBudgetMeter | None = None,
        candidate_provider: CandidateProvider | None = None,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
        video_interval_ns: int = 1_000_000_000,
    ) -> None:
        self.transport = transport
        self.arm: DeliveryArm = arm
        self.packager = packager or FramePackager()
        self.grounder = grounder or TargetGrounder()
        self.meter = meter or TokenBudgetMeter(clock_ns=clock_ns)
        self.candidate_provider = candidate_provider
        self._clock_ns = clock_ns
        self.video_interval_ns = video_interval_ns

        self._latest_scene_id: int | None = None
        self._latest_intent_id: int | None = None
        self._dirty_rects: list[Rect] = []
        self._window_scope: Rect | None = None
        self._ambient_masks: list[Rect] = []
        self._invalidated_intent_id: int | None = None
        self._authorized_barrier_intent_id: int | None = None
        self._last_video_sent_ns: int | None = None
        self.last_reason: str = ""
        self.last_intent: ModelIntent | None = None

    def set_window_scope(self, rect: Rect | None) -> None:
        """Scope packaged frames and dirty rects to the target window (primary-screen LTRB)."""
        self._window_scope = rect

    def add_ambient_mask(self, rect: Rect) -> None:
        """Ignore dirty rects contained inside a constantly animating ambient widget."""
        self._ambient_masks.append(rect)

    def clear_ambient_masks(self) -> None:
        self._ambient_masks.clear()

    def authorize_commit_barrier(self, intent_id: int) -> None:
        """Explicitly authorize a consequential action for the given intent_id."""
        self._authorized_barrier_intent_id = intent_id

    def apply_event(self, event: SceneEvent) -> None:
        """Ingest OS/capture events from os_events.py to track scene generation and overrides."""
        if self._latest_scene_id is None or event.scene_id >= self._latest_scene_id:
            if self._latest_scene_id is not None and event.scene_id > self._latest_scene_id:
                self._dirty_rects.clear()
            self._latest_scene_id = event.scene_id
        if self._latest_intent_id is None or event.intent_id >= self._latest_intent_id:
            self._latest_intent_id = event.intent_id

        if event.kind == "override":
            # SceneBus increments intent_id BEFORE emitting override, so event.intent_id
            # is the NEW current generation; any older intent_id (< event.intent_id) is stale.
            if self._invalidated_intent_id is None or event.intent_id > self._invalidated_intent_id:
                self._invalidated_intent_id = event.intent_id
            self._dirty_rects.clear()
        elif event.kind == "capture_lost":
            self._dirty_rects.clear()
        elif event.kind == "dirty" and event.rects:
            for rect in event.rects:
                if any(_rect_contained_in(rect, m) for m in self._ambient_masks):
                    continue
                if self._window_scope is not None:
                    clipped = _clamp_rect(rect, self._window_scope)
                    if clipped is None:
                        continue
                    self._dirty_rects.append(clipped)
                else:
                    self._dirty_rects.append(rect)
        elif event.kind in ("window", "focus"):
            # Window/focus changes invalidate local dirty-rect assumptions
            self._dirty_rects.clear()

    def _is_stale(self, scene_id: int, intent_id: int) -> bool:
        if self._invalidated_intent_id is not None and intent_id < self._invalidated_intent_id:
            return True
        if self._latest_scene_id is not None and scene_id < self._latest_scene_id:
            return True
        if self._latest_intent_id is not None and intent_id < self._latest_intent_id:
            return True
        return False

    def _build_payload(self, obs: Observation) -> FramePayload | None:
        if self.arm == "ordered_jpeg":
            return self.packager.pack_ordered_jpeg(obs, window_scope=self._window_scope)
        if self.arm == "change_crop_overview":
            return self.packager.pack_change_crop_overview(
                obs,
                self._dirty_rects,
                window_scope=self._window_scope,
            )
        if self.arm == "stitched_atlas":
            return self.packager.pack_stitched_atlas(
                obs,
                self._dirty_rects,
                window_scope=self._window_scope,
            )
        if self.arm == "persistent_video":
            payload = self.packager.pack_persistent_video(
                obs,
                last_sent_ns=self._last_video_sent_ns,
                min_interval_ns=self.video_interval_ns,
                window_scope=self._window_scope,
            )
            if payload is not None:
                self._last_video_sent_ns = obs.timestamp_ns
            return payload
        raise ValueError(f"Unsupported arm: {self.arm}")

    @staticmethod
    def _resolve_model_point(intent: ModelIntent, payload: FramePayload) -> Point | None:
        if intent.coarse_point is None:
            return None
        if intent.point_space == "screen":
            return intent.coarse_point
        if intent.point_space == "atlas":
            return map_atlas_point_to_screen(intent.coarse_point, payload.tile_map)
        return map_image_point_to_screen(intent.coarse_point, payload.image_size, payload.bounds)

    async def decide(self, obs: Observation) -> Decision:
        """Benchmark adapter: echoes observation IDs and returns absolute screen Point or None."""
        self.last_intent = None
        if self._is_stale(obs.scene_id, obs.intent_id):
            self.last_reason = "stale_observation"
            return Decision(scene_id=obs.scene_id, intent_id=obs.intent_id, point=None)

        if not self.meter.within_budget():
            self.last_reason = "tpm_budget_exceeded"
            return Decision(scene_id=obs.scene_id, intent_id=obs.intent_id, point=None)

        if self._window_scope is not None and _clamp_rect(self._window_scope, obs.bounds) is None:
            self.last_reason = "window_out_of_bounds"
            return Decision(scene_id=obs.scene_id, intent_id=obs.intent_id, point=None)

        payload = self._build_payload(obs)
        if payload is None:
            self.last_reason = "video_rate_limited" if self.arm == "persistent_video" else "window_out_of_bounds"
            return Decision(scene_id=obs.scene_id, intent_id=obs.intent_id, point=None)

        sent_ns = self._clock_ns()
        intent = await self.transport.infer(payload)
        total_tokens = intent.tokens or 0
        self.meter.record(intent.tokens)

        # Reject late/mismatched replies or mid-flight overrides
        if (
            intent.scene_id != obs.scene_id
            or intent.intent_id != obs.intent_id
            or self._is_stale(obs.scene_id, obs.intent_id)
        ):
            self.last_reason = "stale_model_reply"
            return Decision(
                scene_id=obs.scene_id,
                intent_id=obs.intent_id,
                point=None,
                sent_ns=intent.sent_ns or sent_ns,
                first_output_ns=intent.first_output_ns,
                tool_ns=intent.tool_ns,
                tokens=total_tokens or None,
            )

        active_payload = payload
        # Optional one-step sharp ROI crop refinement for unlabeled/canvas regions
        if intent.request_crop is not None and self.meter.within_budget():
            crop_payload = self.packager.pack_roi_crop(obs, intent.request_crop)
            if crop_payload is not None:
                crop_intent = await self.transport.infer(crop_payload)
                self.meter.record(crop_intent.tokens)
                total_tokens += crop_intent.tokens or 0
                if (
                    crop_intent.scene_id != obs.scene_id
                    or crop_intent.intent_id != obs.intent_id
                    or self._is_stale(obs.scene_id, obs.intent_id)
                ):
                    self.last_reason = "stale_crop_reply"
                    return Decision(
                        scene_id=obs.scene_id,
                        intent_id=obs.intent_id,
                        point=None,
                        sent_ns=intent.sent_ns or sent_ns,
                        first_output_ns=crop_intent.first_output_ns or intent.first_output_ns,
                        tool_ns=crop_intent.tool_ns or intent.tool_ns,
                        tokens=total_tokens or None,
                    )
                intent = crop_intent
                active_payload = crop_payload

        if intent.commit_barrier and self._authorized_barrier_intent_id != obs.intent_id:
            self.last_reason = "commit_barrier_unauthorized"
            return Decision(
                scene_id=obs.scene_id,
                intent_id=obs.intent_id,
                point=None,
                sent_ns=intent.sent_ns or sent_ns,
                first_output_ns=intent.first_output_ns,
                tool_ns=intent.tool_ns,
                tokens=total_tokens or None,
            )

        screen_point = self._resolve_model_point(intent, active_payload)
        candidates = self.candidate_provider(obs) if self.candidate_provider is not None else ()
        snapped_point, reason = self.grounder.snap_to_control(intent, candidates, screen_point)
        self.last_reason = reason

        # Final pre-return freshness check
        if self._is_stale(obs.scene_id, obs.intent_id):
            self.last_reason = "stale_pre_commit"
            snapped_point = None
        else:
            self.last_intent = intent

        return Decision(
            scene_id=obs.scene_id,
            intent_id=obs.intent_id,
            point=snapped_point,
            sent_ns=intent.sent_ns or sent_ns,
            first_output_ns=intent.first_output_ns,
            tool_ns=intent.tool_ns,
            tokens=total_tokens or None,
        )
