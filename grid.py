"""Regular grids on screen (chess boards, Minesweeper, Sudoku, calendars): find the lattice in
the pixels, snap a click to the centre of the cell it falls in, and say which cell that is.

Why (click gym, night 12-16): icons, tiny dots and canvas shapes were hit within 1-4 px, but
grid squares only 2/5. The misses were one whole cell off (34 px on a 29 px board): the model
aims fine but miscounts rows/columns. Snapping removes edge clicks; naming the cell ("column
6 of 8 from the left, row 2 of 8 from the top") lets it check against the board's own labels.

Pure numpy, ~5-15 ms on a window-sized frame. SLIP_GRID=0 turns it off.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


def enabled() -> bool:
    return os.environ.get("SLIP_GRID", "1") != "0"


@dataclass(frozen=True)
class Lattice:
    xs: tuple[int, ...]          # vertical line positions (cell boundaries), screen px, left->right
    ys: tuple[int, ...]          # horizontal line positions, top->bottom

    @property
    def cols(self) -> int:
        return len(self.xs) - 1

    @property
    def rows(self) -> int:
        return len(self.ys) - 1

    @property
    def rect(self) -> tuple[int, int, int, int]:
        return (self.xs[0], self.ys[0], self.xs[-1], self.ys[-1])

    def cell_of(self, pt) -> tuple[int, int] | None:
        x, y = pt
        if not (self.xs[0] <= x < self.xs[-1] and self.ys[0] <= y < self.ys[-1]):
            return None
        c = int(np.searchsorted(self.xs, x, side="right")) - 1
        r = int(np.searchsorted(self.ys, y, side="right")) - 1
        return (c, r)

    def centre(self, c: int, r: int) -> tuple[int, int]:
        return ((self.xs[c] + self.xs[c + 1]) // 2, (self.ys[r] + self.ys[r + 1]) // 2)

    def describe(self, c: int, r: int) -> str:
        return (f"cell in column {c + 1} of {self.cols} from the left, row {r + 1} of {self.rows} from the "
                f"top of the {self.cols}x{self.rows} grid")


def _runs(profile: np.ndarray, frac: float) -> list[int]:
    """Peak positions of a 1-D edge profile (local maxima above frac * max)."""
    if profile.size < 3 or profile.max() <= 0:
        return []
    thr = profile.max() * frac
    peaks = []
    for i in range(1, profile.size - 1):
        if profile[i] >= thr and profile[i] >= profile[i - 1] and profile[i] > profile[i + 1]:
            if peaks and i - peaks[-1] <= 2:
                if profile[i] > profile[peaks[-1]]:
                    peaks[-1] = i
                continue
            peaks.append(i)
    return peaks


def _all_runs(peaks: list[int], min_cell: int = 12, max_cell: int = 200) -> list[tuple[list[int], float]]:
    """Every maximal run (>= 4 lines) of equally spaced peaks (+-2 px)."""
    out, seen = [], set()
    n = len(peaks)
    for i in range(n):
        for j in range(i + 1, n):
            step = peaks[j] - peaks[i]
            if step < min_cell:
                continue
            if step > max_cell:
                break
            if (peaks[i], step) in seen:
                continue
            run = [peaks[i], peaks[j]]
            while True:
                want = run[-1] + step
                nxt = next((p for p in peaks if abs(p - want) <= 2), None)
                if nxt is None:
                    break
                run.append(nxt)
            for a in run:
                seen.add((a, step))
            if len(run) >= 5:
                out.append((run, step))
    # Biggest first; a screen has few real boards, so 40 candidates per axis is plenty.
    out.sort(key=lambda r: -len(r[0]))
    return out[:400]


def _segment(lines: list[int], cov: list[float], thr: float) -> list[int]:
    """Longest contiguous stretch of lines whose coverage is >= thr."""
    best, cur = [], []
    for ln, c in zip(lines, cov):
        if c >= thr:
            cur.append(ln)
            if len(cur) > len(best):
                best = cur[:]
        else:
            cur = []
    return best


def find(pixels: np.ndarray, origin: tuple[int, int] = (0, 0)) -> Lattice | None:
    """Detect at half resolution on big frames (night 12-16: full-res detection added up to
    ~0.4 s to acts on busy frames such as 2048's board), then map the lines back."""
    if pixels is not None and pixels.ndim >= 2 and pixels.shape[1] > 700 and os.environ.get("SLIP_GRID_HALF", "1") != "0":
        small = _find(pixels[::2, ::2], min_cell=8)
        if small is None:
            return None
        ox, oy = origin
        return Lattice(tuple(ox + (x - 1) * 2 + 2 for x in small.xs), tuple(oy + (y - 1) * 2 + 2 for y in small.ys))
    return _find(pixels, origin)


def _find(pixels: np.ndarray, origin: tuple[int, int] = (0, 0), min_cell: int = 12) -> Lattice | None:
    """Find one regular lattice (>= 4x4 square cells) in a BGR/gray image; screen coords via
    origin. Candidates: every regular run of column-edge peaks x every run of row-edge peaks
    with the same spacing; a line counts only if it is an edge along most of the board's span
    (a text box border or a column of text is not); the biggest board left wins."""
    if pixels is None or pixels.size == 0:
        return None
    g = pixels.astype(np.int16)
    if g.ndim == 3:
        g = g[:, :, :3].mean(axis=2)
    dx = np.abs(np.diff(g, axis=1)) > 18          # vertical edges
    dy = np.abs(np.diff(g, axis=0)) > 18          # horizontal edges
    colp = dx.sum(axis=0).astype(np.float32)
    rowp = dy.sum(axis=1).astype(np.float32)
    xruns = _all_runs(_runs(colp, 0.04), min_cell=min_cell)
    yruns = _all_runs(_runs(rowp, 0.04), min_cell=min_cell)
    if not xruns or not yruns:
        return None

    # Prefix sums per candidate line: coverage of any span in O(1).
    hcache: dict[int, np.ndarray] = {}
    vcache: dict[int, np.ndarray] = {}

    def hcov(y, x0, x1):
        if not (1 <= y < dy.shape[0] - 1) or x1 <= x0:
            return 0.0
        c = hcache.get(y)
        if c is None:
            c = hcache[y] = np.concatenate([[0], np.cumsum(dy[y - 1:y + 2].any(axis=0))])
        return float(c[x1] - c[x0]) / (x1 - x0)

    def vcov(x, y0, y1):
        if not (1 <= x < dx.shape[1] - 1) or y1 <= y0:
            return 0.0
        c = vcache.get(x)
        if c is None:
            c = vcache[x] = np.concatenate([[0], np.cumsum(dx[:, x - 1:x + 2].any(axis=1))])
        return float(c[y1] - c[y0]) / (y1 - y0)

    # Only runs with matching spacing can be one board (square cells); the biggest pairs first,
    # capped (text lines alone give hundreds of short runs).
    pairs = [(xl, xs, yl, ys) for xl, xs in xruns for yl, ys in yruns if abs(xs - ys) <= max(2, 0.06 * xs)]
    pairs.sort(key=lambda p: -(len(p[0]) * len(p[2])))
    best = None
    for xl, xs, yl, ys in pairs[:300]:
        if True:
            # Overlap only: the board's rows must sit beside its columns.
            for _ in range(3):
                ny = _segment(yl, [hcov(y, xl[0], xl[-1]) for y in yl], 0.6)
                nx = _segment(xl, [vcov(x, yl[0], yl[-1]) for x in xl], 0.6) if ny else []
                if len(nx) < 5 or len(ny) < 5:
                    break
                if nx == xl and ny == yl:
                    break
                xl, yl = nx, ny
            # Outer rows/columns must contain cells: a text box under a board has a full-width
            # border (a "line") but no column edges inside it (live, lichess analysis FEN box).
            for _ in range(4):
                if len(xl) < 5 or len(yl) < 5:
                    break
                inner_x, inner_y = xl[1:-1], yl[1:-1]
                changed = False
                if np.mean([vcov(x, yl[-2], yl[-1]) for x in inner_x]) < 0.6:
                    yl = yl[:-1]; changed = True
                if np.mean([vcov(x, yl[0], yl[1]) for x in inner_x]) < 0.6:
                    yl = yl[1:]; changed = True
                if np.mean([hcov(y, xl[-2], xl[-1]) for y in inner_y]) < 0.6:
                    xl = xl[:-1]; changed = True
                if np.mean([hcov(y, xl[0], xl[1]) for y in inner_y]) < 0.6:
                    xl = xl[1:]; changed = True
                if not changed:
                    break
            if len(xl) < 5 or len(yl) < 5 or len(xl) > 31 or len(yl) > 31:
                continue
            # Interior must look like cells: every inner line spans the whole board.
            if min([vcov(x, yl[0], yl[-1]) for x in xl] + [hcov(y, xl[0], xl[-1]) for y in yl]) < 0.6:
                continue
            cells = (len(xl) - 1) * (len(yl) - 1)
            if best is None or cells > best[0]:
                best = (cells, tuple(xl), tuple(yl))
    if best is None:
        return None
    _, xl, yl = best
    ox, oy = origin
    return Lattice(tuple(x + 1 + ox for x in xl), tuple(y + 1 + oy for y in yl))
