from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .cell_decomposition import SubregionRect
from .map_generation import Map2D, obstacle_vertices
from .polygon_cells import ConvexCell, normalize, polygon_area


@dataclass(frozen=True)
class ConvexDecompositionResult:
    """Output container for orthogonal convex decomposition."""

    cells: List[ConvexCell]
    source_mode: str
    used_fallback: bool


def rect_to_convex_cell(cell_id: int, rect: SubregionRect) -> ConvexCell:
    pts = np.array(
        [
            [rect.x_min, rect.y_min],
            [rect.x_max, rect.y_min],
            [rect.x_max, rect.y_max],
            [rect.x_min, rect.y_max],
        ],
        dtype=float,
    )
    return ConvexCell.from_vertices(cell_id, pts, source_tag="paper2_reflex_rect")


def _rects_to_grid(rects: Sequence[SubregionRect]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = sorted({float(r.x_min) for r in rects} | {float(r.x_max) for r in rects})
    ys = sorted({float(r.y_min) for r in rects} | {float(r.y_max) for r in rects})
    x_to_i = {x: i for i, x in enumerate(xs)}
    y_to_j = {y: j for j, y in enumerate(ys)}
    occ = np.zeros((len(xs) - 1, len(ys) - 1), dtype=bool)
    for r in rects:
        ix0 = x_to_i[float(r.x_min)]
        ix1 = x_to_i[float(r.x_max)]
        iy0 = y_to_j[float(r.y_min)]
        iy1 = y_to_j[float(r.y_max)]
        occ[ix0:ix1, iy0:iy1] = True
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), occ


def _components(mask: np.ndarray) -> List[np.ndarray]:
    occ = np.asarray(mask, dtype=bool)
    nx, ny = occ.shape
    seen = np.zeros_like(occ, dtype=bool)
    out: List[np.ndarray] = []
    for ix in range(nx):
        for iy in range(ny):
            if not occ[ix, iy] or seen[ix, iy]:
                continue
            comp = np.zeros_like(occ, dtype=bool)
            stack = [(ix, iy)]
            seen[ix, iy] = True
            comp[ix, iy] = True
            while stack:
                cx, cy = stack.pop()
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx2 = cx + dx
                    ny2 = cy + dy
                    if 0 <= nx2 < nx and 0 <= ny2 < ny and occ[nx2, ny2] and not seen[nx2, ny2]:
                        seen[nx2, ny2] = True
                        comp[nx2, ny2] = True
                        stack.append((nx2, ny2))
            out.append(comp)
    return out


def _bbox_index(mask: np.ndarray) -> tuple[int, int, int, int]:
    idx = np.argwhere(mask)
    if idx.size == 0:
        return 0, 0, 0, 0
    ix0 = int(np.min(idx[:, 0]))
    ix1 = int(np.max(idx[:, 0])) + 1
    iy0 = int(np.min(idx[:, 1]))
    iy1 = int(np.max(idx[:, 1])) + 1
    return ix0, ix1, iy0, iy1


def _is_rectangular(mask: np.ndarray) -> bool:
    if not np.any(mask):
        return False
    ix0, ix1, iy0, iy1 = _bbox_index(mask)
    box = np.zeros_like(mask, dtype=bool)
    box[ix0:ix1, iy0:iy1] = True
    return bool(np.array_equal(box, mask))


def _mask_to_rect(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> SubregionRect:
    ix0, ix1, iy0, iy1 = _bbox_index(mask)
    return SubregionRect(
        x_min=float(xs[ix0]),
        x_max=float(xs[ix1]),
        y_min=float(ys[iy0]),
        y_max=float(ys[iy1]),
    )


def _reflex_vertices(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> List[Tuple[str, int]]:
    occ = np.asarray(mask, dtype=bool)
    nx, ny = occ.shape
    cand: set[Tuple[str, int]] = set()
    for i in range(1, nx):
        for j in range(1, ny):
            q = [
                bool(occ[i - 1, j - 1]),
                bool(occ[i, j - 1]),
                bool(occ[i - 1, j]),
                bool(occ[i, j]),
            ]
            if sum(q) == 3:
                cand.add(("x", i))
                cand.add(("y", j))
    return sorted(cand)


def _mask_connected(mask: np.ndarray) -> bool:
    comps = _components(mask)
    return len(comps) == 1


def _span_of_mask(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> float:
    ix0, ix1, iy0, iy1 = _bbox_index(mask)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    w = float(xs[ix1] - xs[ix0])
    h = float(ys[iy1] - ys[iy0])
    return min(w, h)


def _split_mask(mask: np.ndarray, axis: str, cut_idx: int) -> tuple[np.ndarray, np.ndarray]:
    occ = np.asarray(mask, dtype=bool)
    left = np.zeros_like(occ, dtype=bool)
    right = np.zeros_like(occ, dtype=bool)
    if axis == "x":
        left[:cut_idx, :] = occ[:cut_idx, :]
        right[cut_idx:, :] = occ[cut_idx:, :]
    else:
        left[:, :cut_idx] = occ[:, :cut_idx]
        right[:, cut_idx:] = occ[:, cut_idx:]
    return left, right


def _best_reflex_split(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> Optional[tuple[str, int]]:
    best: Optional[tuple[str, int]] = None
    best_obj: Optional[tuple[float, float]] = None
    for axis, cut_idx in _reflex_vertices(mask, xs, ys):
        a, b = _split_mask(mask, axis, cut_idx)
        if not np.any(a) or not np.any(b):
            continue
        parts = _components(a) + _components(b)
        if len(parts) < 2:
            continue
        span_sum = float(sum(_span_of_mask(part, xs, ys) for part in parts))
        balance = float(np.std([np.sum(part) for part in parts]))
        obj = (span_sum, balance)
        if best_obj is None or obj < best_obj:
            best_obj = obj
            best = (axis, cut_idx)
    return best


def _decompose_mask_recursive(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> List[np.ndarray]:
    if not np.any(mask):
        return []
    comps = _components(mask)
    if len(comps) > 1:
        out: List[np.ndarray] = []
        for comp in comps:
            out.extend(_decompose_mask_recursive(comp, xs, ys))
        return out
    if _is_rectangular(mask):
        return [mask]
    split = _best_reflex_split(mask, xs, ys)
    if split is None:
        # Safety fallback: preserve exact free-space occupancy via atomic cells.
        return _atomic_cell_masks(mask)
    a, b = _split_mask(mask, split[0], split[1])
    return _decompose_mask_recursive(a, xs, ys) + _decompose_mask_recursive(b, xs, ys)


def _atomic_cell_masks(mask: np.ndarray) -> List[np.ndarray]:
    idx = np.argwhere(mask)
    out: List[np.ndarray] = []
    for ix, iy in idx:
        one = np.zeros_like(mask, dtype=bool)
        one[int(ix), int(iy)] = True
        out.append(one)
    return out


def _dedupe_rects(rects: Sequence[SubregionRect]) -> List[SubregionRect]:
    seen: set[tuple[float, float, float, float]] = set()
    out: List[SubregionRect] = []
    for r in rects:
        key = (float(r.x_min), float(r.x_max), float(r.y_min), float(r.y_max))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def _free_space_to_grid(map2d: Map2D, *, eps: float = 1e-9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the exact axis-aligned arrangement induced by ROI and obstacle edges."""
    L = float(map2d.region_size)
    xs = {0.0, L}
    ys = {0.0, L}
    for obs in map2d.obstacles:
        verts = obstacle_vertices(obs)
        for vx, vy in np.asarray(verts, dtype=float).reshape(-1, 2):
            xs.add(float(vx))
            ys.add(float(vy))
    x_arr = np.asarray(sorted(xs), dtype=float)
    y_arr = np.asarray(sorted(ys), dtype=float)
    occ = np.zeros((max(0, len(x_arr) - 1), max(0, len(y_arr) - 1)), dtype=bool)
    obstacle_polys = [obstacle_vertices(obs) for obs in map2d.obstacles]
    for ix in range(occ.shape[0]):
        x0, x1 = float(x_arr[ix]), float(x_arr[ix + 1])
        if x1 - x0 <= eps:
            continue
        xm = 0.5 * (x0 + x1)
        for iy in range(occ.shape[1]):
            y0, y1 = float(y_arr[iy]), float(y_arr[iy + 1])
            if y1 - y0 <= eps:
                continue
            ym = 0.5 * (y0 + y1)
            blocked = any(
                _point_in_polygon(np.array([xm, ym], dtype=float), poly, eps=eps)
                for poly in obstacle_polys
            )
            occ[ix, iy] = not blocked
    return x_arr, y_arr, occ


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _clean_polygon(vertices: Sequence[Sequence[float]] | np.ndarray, *, eps: float = 1e-9) -> np.ndarray:
    pts = np.asarray(vertices, dtype=float).reshape(-1, 2)
    if pts.shape[0] == 0:
        return pts
    out: List[np.ndarray] = []
    for p in pts:
        if not out or float(np.linalg.norm(p - out[-1])) > eps:
            out.append(np.asarray(p, dtype=float))
    if len(out) > 1 and float(np.linalg.norm(out[0] - out[-1])) <= eps:
        out.pop()
    changed = True
    while changed and len(out) >= 3:
        changed = False
        keep: List[np.ndarray] = []
        n = len(out)
        for i in range(n):
            a = out[(i - 1) % n]
            b = out[i]
            c = out[(i + 1) % n]
            if abs(_cross2(b - a, c - b)) <= eps and float(np.dot(b - a, c - b)) >= -eps:
                changed = True
                continue
            keep.append(b)
        out = keep
    return np.vstack(out) if out else np.zeros((0, 2), dtype=float)


def _ensure_ccw(vertices: np.ndarray) -> np.ndarray:
    pts = _clean_polygon(vertices)
    if pts.shape[0] < 3:
        return pts
    signed = 0.5 * float(
        np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    )
    return pts if signed >= 0.0 else pts[::-1].copy()


def _is_reflex_vertex_polygon(vertices: np.ndarray, idx: int, *, eps: float = 1e-9) -> bool:
    pts = _ensure_ccw(vertices)
    n = pts.shape[0]
    if n < 3:
        return False
    a = pts[(idx - 1) % n]
    b = pts[idx]
    c = pts[(idx + 1) % n]
    return _cross2(b - a, c - b) < -eps


def _is_convex_polygon(vertices: np.ndarray, *, eps: float = 1e-9) -> bool:
    pts = _ensure_ccw(vertices)
    n = pts.shape[0]
    if n < 3:
        return False
    for i in range(n):
        if _is_reflex_vertex_polygon(pts, i, eps=eps):
            return False
    return True


def _polygon_span(vertices: np.ndarray, *, eps: float = 1e-9) -> float:
    pts = _clean_polygon(vertices, eps=eps)
    if pts.shape[0] < 3:
        return 0.0
    best = float("inf")
    for i in range(pts.shape[0]):
        edge = pts[(i + 1) % pts.shape[0]] - pts[i]
        axis = normalize(edge)
        if float(np.linalg.norm(axis)) <= eps:
            continue
        normal = np.array([-axis[1], axis[0]], dtype=float)
        proj = pts @ normal
        best = min(best, float(np.max(proj) - np.min(proj)))
    return 0.0 if not np.isfinite(best) else float(best)


def _point_in_polygon(point: np.ndarray, vertices: np.ndarray, *, eps: float = 1e-9) -> bool:
    p = np.asarray(point, dtype=float).reshape(2)
    pts = _clean_polygon(vertices)
    inside = False
    n = pts.shape[0]
    if n < 3:
        return False
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        ab = b - a
        ap = p - a
        if abs(_cross2(ab, ap)) <= eps and -eps <= float(np.dot(ap, ab)) <= float(np.dot(ab, ab)) + eps:
            return True
        if (a[1] > p[1]) != (b[1] > p[1]):
            denom = float(b[1] - a[1])
            if abs(denom) <= eps:
                continue
            x = float(a[0] + (p[1] - a[1]) * (b[0] - a[0]) / denom)
            if x > p[0]:
                inside = not inside
    return inside


def _ray_segment_intersection(
    origin: np.ndarray,
    direction: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    *,
    eps: float = 1e-9,
) -> tuple[float, float, np.ndarray] | None:
    d = normalize(direction)
    s = b - a
    denom = _cross2(d, s)
    if abs(denom) <= eps:
        return None
    q = a - origin
    t = _cross2(q, s) / denom
    u = _cross2(q, d) / denom
    if t <= eps or u < -eps or u > 1.0 + eps:
        return None
    p = origin + t * d
    return t, min(max(u, 0.0), 1.0), p


def _split_polygon_by_chord(
    vertices: np.ndarray,
    reflex_idx: int,
    edge_idx: int,
    point: np.ndarray,
    *,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray] | None:
    pts = _ensure_ccw(vertices)
    n = pts.shape[0]
    p = np.asarray(point, dtype=float).reshape(2)
    vi = pts[reflex_idx]
    edge_next = (edge_idx + 1) % n
    if float(np.linalg.norm(p - pts[edge_idx])) <= eps:
        target_idx = edge_idx
        poly1 = [pts[k % n] for k in range(reflex_idx, target_idx + 1 if target_idx >= reflex_idx else target_idx + 1 + n)]
        poly2 = [pts[k % n] for k in range(target_idx, reflex_idx + 1 if reflex_idx >= target_idx else reflex_idx + 1 + n)]
    elif float(np.linalg.norm(p - pts[edge_next])) <= eps:
        target_idx = edge_next
        poly1 = [pts[k % n] for k in range(reflex_idx, target_idx + 1 if target_idx >= reflex_idx else target_idx + 1 + n)]
        poly2 = [pts[k % n] for k in range(target_idx, reflex_idx + 1 if reflex_idx >= target_idx else reflex_idx + 1 + n)]
    else:
        if edge_idx >= reflex_idx:
            poly1 = [pts[k] for k in range(reflex_idx, edge_idx + 1)] + [p]
            poly2 = [p] + [pts[k % n] for k in range(edge_next, reflex_idx + 1 + n)]
        else:
            poly1 = [pts[k % n] for k in range(reflex_idx, edge_idx + 1 + n)] + [p]
            poly2 = [p] + [pts[k] for k in range(edge_next, reflex_idx + 1)]
    a = _ensure_ccw(_clean_polygon(poly1))
    b = _ensure_ccw(_clean_polygon(poly2))
    if a.shape[0] < 3 or b.shape[0] < 3:
        return None
    if polygon_area(a) <= eps or polygon_area(b) <= eps:
        return None
    if float(np.linalg.norm(vi - p)) <= eps:
        return None
    return a, b


def _polygon_split_candidates(
    vertices: np.ndarray,
    reflex_idx: int,
    edge_dir: np.ndarray,
    *,
    eps: float = 1e-8,
) -> List[tuple[np.ndarray, np.ndarray]]:
    pts = _ensure_ccw(vertices)
    origin = pts[reflex_idx]
    candidates: List[tuple[np.ndarray, np.ndarray]] = []
    for direction in (edge_dir, -edge_dir):
        hits: List[tuple[float, int, np.ndarray]] = []
        for edge_idx in range(pts.shape[0]):
            if edge_idx == reflex_idx or (edge_idx + 1) % pts.shape[0] == reflex_idx:
                continue
            hit = _ray_segment_intersection(origin, direction, pts[edge_idx], pts[(edge_idx + 1) % pts.shape[0]], eps=eps)
            if hit is None:
                continue
            t, _u, p = hit
            hits.append((float(t), int(edge_idx), p))
        hits.sort(key=lambda x: x[0])
        for _t, edge_idx, p in hits:
            mid = 0.5 * (origin + p)
            if not _point_in_polygon(mid, pts, eps=eps):
                continue
            split = _split_polygon_by_chord(pts, reflex_idx, edge_idx, p, eps=eps)
            if split is None:
                continue
            candidates.append(split)
            break
    return candidates


def _best_vertex_edge_decomposition(vertices: np.ndarray, *, triangle_penalty: float = 1e-6) -> tuple[np.ndarray, np.ndarray] | None:
    pts = _ensure_ccw(vertices)
    best_pair: tuple[np.ndarray, np.ndarray] | None = None
    best_score: float | None = None
    for i in range(pts.shape[0]):
        if not _is_reflex_vertex_polygon(pts, i):
            continue
        for j in range(pts.shape[0]):
            edge = pts[(j + 1) % pts.shape[0]] - pts[j]
            direction = normalize(edge)
            if float(np.linalg.norm(direction)) <= 1e-9:
                continue
            for a, b in _polygon_split_candidates(pts, i, direction):
                score = _polygon_span(a) + _polygon_span(b)
                if a.shape[0] == 3 or b.shape[0] == 3:
                    score += float(triangle_penalty)
                if best_score is None or score < best_score:
                    best_score = float(score)
                    best_pair = (a, b)
    return best_pair


def decompose_polygon_vertex_edge(
    vertices: Sequence[Sequence[float]] | np.ndarray,
    *,
    start_cell_id: int = 0,
    source_tag: str = "paper2_vertex_edge",
) -> List[ConvexCell]:
    """Paper2 Algorithm 1/2 vertex-edge bisection for a simple polygon.

    The routine enumerates every reflex vertex and every edge-parallel splitting
    direction, then recursively keeps the candidate with minimum sum of child
    spans. It is used directly for simple ROIs and mirrors the same objective
    used by the orthogonal free-space variant below.
    """
    root = _ensure_ccw(vertices)
    out: List[np.ndarray] = []

    def rec(poly: np.ndarray) -> None:
        p = _ensure_ccw(poly)
        if p.shape[0] < 3:
            return
        if _is_convex_polygon(p):
            out.append(p)
            return
        split = _best_vertex_edge_decomposition(p)
        if split is None:
            out.append(p)
            return
        rec(split[0])
        rec(split[1])

    rec(root)
    return [
        ConvexCell.from_vertices(start_cell_id + idx, poly, source_tag=source_tag)
        for idx, poly in enumerate(out)
    ]


def decompose_region_convex_bisect(
    *,
    map2d: Map2D,
    r: float,
    k_uav: int,
    boundary_snap_step: Optional[float] = None,
) -> ConvexDecompositionResult:
    """Paper2 bisection-based convex decomposition for the current ROI map.

    The experiment maps are axis-aligned polygonal free-space sets with obstacle
    holes. Instead of reusing paper1's maximal-rectangle decomposition, we build
    the exact edge arrangement induced by the ROI and obstacle boundaries, then
    apply paper2's vertex-edge bisection objective on that arrangement:

    1. enumerate every reflex vertex of the free-space cell complex;
    2. split with edge-parallel lines through the reflex vertex;
    3. select the cut minimizing the sum of spans of the resulting polygons;
    4. recurse until every component is convex. In this orthogonal map family,
       the convex terminal cells are rectangles.
    """
    _ = r
    _ = k_uav
    _ = boundary_snap_step
    xs, ys, occ = _free_space_to_grid(map2d)
    if not np.any(occ):
        return ConvexDecompositionResult(cells=[], source_mode="paper2_vertex_edge_bisect", used_fallback=False)
    masks = _decompose_mask_recursive(occ, xs, ys)
    out_rects = _dedupe_rects([_mask_to_rect(m, xs, ys) for m in masks if np.any(m)])
    cells = [
        ConvexCell.from_vertices(
            i,
            np.array(
                [
                    [rct.x_min, rct.y_min],
                    [rct.x_max, rct.y_min],
                    [rct.x_max, rct.y_max],
                    [rct.x_min, rct.y_max],
                ],
                dtype=float,
            ),
            source_tag="paper2_vertex_edge_rect",
        )
        for i, rct in enumerate(out_rects)
    ]
    return ConvexDecompositionResult(
        cells=cells,
        source_mode="paper2_vertex_edge_bisect",
        used_fallback=False,
    )
