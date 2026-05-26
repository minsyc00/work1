from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .map_generation import Map2D, ObstacleRect


@dataclass(frozen=True)
class SubregionRect:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def width(self) -> float:
        return self.x_max - self.x_min

    def height(self) -> float:
        return self.y_max - self.y_min

    def area(self) -> float:
        w = self.width()
        h = self.height()
        return max(0.0, w) * max(0.0, h)

    def center(self) -> np.ndarray:
        return np.array([(self.x_min + self.x_max) * 0.5, (self.y_min + self.y_max) * 0.5])

    @property
    def ll(self) -> float:
        # long edge length
        return max(self.width(), self.height())

    @property
    def ls(self) -> float:
        # short edge length
        return min(self.width(), self.height())

    @property
    def long_axis(self) -> str:
        # "x" if width is longer, else "y"
        return "x" if self.width() >= self.height() else "y"


def _split_large_cell_snap_aligned(
    s: SubregionRect,
    m: int,
    *,
    snap: float,
) -> List[SubregionRect]:
    """Split cell into m strips along short edge; all cut lines on multiples of ``snap``."""
    if m <= 1:
        return [s]
    w = float(s.width())
    h = float(s.height())
    g = float(snap)
    out: List[SubregionRect] = []
    if w >= h:
        n = max(1, int(round(w / g + 1e-9)))
        m_use = min(int(m), n)
        if m_use <= 1:
            return [s]
        base, rem = divmod(n, m_use)
        x_cur = float(s.x_min)
        for j in range(m_use):
            nu = base + (1 if j < rem else 0)
            if j == m_use - 1:
                x_max = float(s.x_max)
            else:
                x_max = x_cur + float(nu) * g
            out.append(SubregionRect(x_min=x_cur, y_min=s.y_min, x_max=x_max, y_max=s.y_max))
            x_cur = x_max
        return out
    n = max(1, int(round(h / g + 1e-9)))
    m_use = min(int(m), n)
    if m_use <= 1:
        return [s]
    base, rem = divmod(n, m_use)
    y_cur = float(s.y_min)
    for j in range(m_use):
        nu = base + (1 if j < rem else 0)
        if j == m_use - 1:
            y_max = float(s.y_max)
        else:
            y_max = y_cur + float(nu) * g
        out.append(SubregionRect(x_min=s.x_min, y_min=y_cur, x_max=s.x_max, y_max=y_max))
        y_cur = y_max
    return out


def decompose_region(
    *,
    map2d: Map2D,
    r: float,
    k_uav: int,
    area_split_factor: float = 2.0,
    eps: float = 1e-9,
    boundary_snap_step: Optional[float] = None,
) -> List[SubregionRect]:
    """Decompose free space into non-overlapping convex trapezoidal cells (orthogonal case).

    Paper II.A uses sweep line to produce convex trapezoidal cells. For the
    orthogonal (axis-aligned rectangle) obstacles used in this project, these
    trapezoidal cells are equivalent to maximal rectangles whose boundaries
    align with obstacle edges (i.e., rectangles are a special case of convex trapezoids).

    Implementation steps:
    1) Sweep the outer region along x using obstacle x-boundaries => x-slabs.
    2) For each slab, compute free y-intervals (complement of obstacle y-intervals).
    3) Merge adjacent rectangles across consecutive slabs when they share the same
       free y-interval => produces maximal rectangles.
    4) Apply paper’s large-cell split rule:
       - if area > 2 * avg_area: compute Ls as the short edge of the (rectangle) cell,
         m = min(floor(Ls/(2r)), k_uav), then split perpendicular to Ls.

    Returns a list of subregions (rectangles). Adjacency is built later
    by `build_adjacency`.
    """
    L = map2d.region_size
    obstacles = map2d.obstacles

    # Collect x boundaries from obstacles and outer bounds (deterministic ordering).
    x_coords = {0.0, L}
    for o in obstacles:
        x_coords.add(o.x_min)
        x_coords.add(o.x_max)
    xs = sorted(x_coords)

    # Step 1-3: generate maximal rectangles via sweep + merge.
    raw_rects: List[SubregionRect] = []
    for i in range(len(xs) - 1):
        x0, x1 = float(xs[i]), float(xs[i + 1])
        if x1 - x0 <= eps:
            continue

        # Use a representative x to decide obstacle blocking.
        x_mid = 0.5 * (x0 + x1)

        blocked_intervals: List[Tuple[float, float]] = []
        for o in obstacles:
            # If obstacle intersects the open slab interval.
            if (o.x_min < x_mid < o.x_max) or np.isclose(o.x_min, x_mid) or np.isclose(o.x_max, x_mid):
                blocked_intervals.append((o.y_min, o.y_max))

        blocked_intervals = _merge_intervals(blocked_intervals, eps=eps)

        # Free y intervals are complement of blocked intervals.
        y_curr = 0.0
        for y0, y1 in blocked_intervals:
            if y0 - y_curr > eps:
                raw_rects.append(SubregionRect(x_min=x0, y_min=y_curr, x_max=x1, y_max=y0))
            y_curr = max(y_curr, y1)
        if L - y_curr > eps:
            raw_rects.append(SubregionRect(x_min=x0, y_min=y_curr, x_max=x1, y_max=L))

    # Remove any zero area cells (safety).
    raw_rects = [s for s in raw_rects if s.area() > eps]
    if not raw_rects:
        return []

    # Merge adjacent rectangles across x-slabs with identical y-interval.
    # This produces maximal cells (rectangles), which correspond to convex trapezoids
    # in the orthogonal setting.
    merged: List[SubregionRect] = []

    # Bucket by (y_min, y_max) with rounding for stability.
    buckets: Dict[Tuple[float, float], List[SubregionRect]] = {}
    for s in raw_rects:
        key = (round(float(s.y_min), 6), round(float(s.y_max), 6))
        buckets.setdefault(key, []).append(s)

    for (_ymin, _ymax), rects in buckets.items():
        rects_sorted = sorted(rects, key=lambda rr: (rr.x_min, rr.x_max))
        cur = rects_sorted[0]
        for nxt in rects_sorted[1:]:
            # merge if contiguous in x.
            if abs(cur.x_max - nxt.x_min) <= eps:
                cur = SubregionRect(x_min=cur.x_min, y_min=cur.y_min, x_max=nxt.x_max, y_max=cur.y_max)
            else:
                merged.append(cur)
                cur = nxt
        merged.append(cur)

    subregions = merged

    # Step 4: Large-cell splitting according to paper rule.
    areas = [s.area() for s in subregions]
    avg_area = float(np.mean(areas))
    threshold = float(area_split_factor) * avg_area  # paper uses 2 * avg.

    split_subregions: List[SubregionRect] = []
    for s in subregions:
        if s.area() <= threshold:
            split_subregions.append(s)
            continue

        ls = float(s.ls)  # short edge of the cell's min-area enclosing rectangle.

        # Paper: m = min{ floor(Ls/(2r)), k }.
        m_raw = int(np.floor(ls / (2.0 * r))) if r > 0 else 0
        # Enforce m>=1 for feasibility.
        m = max(1, min(m_raw, int(k_uav)))
        if m <= 1:
            split_subregions.append(s)
            continue

        # Split perpendicular to the shorter edge (Ls).
        g = float(boundary_snap_step) if boundary_snap_step is not None and boundary_snap_step > 0 else None
        if g is not None:
            split_subregions.extend(_split_large_cell_snap_aligned(s, m, snap=g))
        else:
            w = float(s.width())
            h = float(s.height())
            if w >= h:
                step = w / m
                for j in range(m):
                    x_min = s.x_min + j * step
                    x_max = s.x_min + (j + 1) * step
                    split_subregions.append(
                        SubregionRect(x_min=x_min, y_min=s.y_min, x_max=x_max, y_max=s.y_max)
                    )
            else:
                step = h / m
                for j in range(m):
                    y_min = s.y_min + j * step
                    y_max = s.y_min + (j + 1) * step
                    split_subregions.append(
                        SubregionRect(x_min=s.x_min, y_min=y_min, x_max=s.x_max, y_max=y_max)
                    )

    return split_subregions


def build_adjacency(subregions: List[SubregionRect], eps: float = 1e-6) -> List[Tuple[int, int]]:
    """Build adjacency edges between rectangles that share a boundary segment."""
    n = len(subregions)
    edges: List[Tuple[int, int]] = []

    def overlap_1d(a0: float, a1: float, b0: float, b1: float) -> float:
        return max(0.0, min(a1, b1) - max(a0, b0))

    for i in range(n):
        for j in range(i + 1, n):
            A = subregions[i]
            B = subregions[j]

            # Vertical adjacency (A right touches B left).
            if abs(A.x_max - B.x_min) <= eps or abs(B.x_max - A.x_min) <= eps:
                if overlap_1d(A.y_min, A.y_max, B.y_min, B.y_max) > eps:
                    edges.append((i, j))
                    continue

            # Horizontal adjacency (A top touches B bottom).
            if abs(A.y_max - B.y_min) <= eps or abs(B.y_max - A.y_min) <= eps:
                if overlap_1d(A.x_min, A.x_max, B.x_min, B.x_max) > eps:
                    edges.append((i, j))
                    continue

    return edges


def _merge_intervals(intervals: List[Tuple[float, float]], eps: float) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda t: t[0])
    merged: List[Tuple[float, float]] = []
    cur0, cur1 = intervals[0]
    for a, b in intervals[1:]:
        if a <= cur1 + eps:
            cur1 = max(cur1, b)
        else:
            merged.append((cur0, cur1))
            cur0, cur1 = a, b
    merged.append((cur0, cur1))
    return merged

