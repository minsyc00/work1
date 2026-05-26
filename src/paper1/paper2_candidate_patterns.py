from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

from .dubins_smoothing import build_curvature_limited_connector
from .fusion_config import USVSurveyConfig
from .polygon_cells import ConvexCell, normalize


@dataclass(frozen=True)
class CandidatePattern:
    """Single-cell candidate coverage pattern for the paper2-style optimizer."""

    cell_id: int
    pattern_id: int
    scan_heading: float
    entry_point: np.ndarray
    exit_point: np.ndarray
    entry_heading: float
    exit_heading: float
    coverage_path: np.ndarray
    coverage_cost: float
    turn_count: int
    base_pattern_id: int = 0
    family_id: int = 0
    variant_kind: str = "base"
    family: str = "back_and_forth"
    entry_handoff_states: tuple["HandoffState", ...] = field(default_factory=tuple)
    exit_handoff_states: tuple["HandoffState", ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class HandoffState:
    path_index: int
    point: np.ndarray
    heading: float
    trim_distance_m: float


@dataclass(frozen=True)
class _SweepStrip:
    lower_offset: float
    upper_offset: float
    center_offset: float
    raw_segment: np.ndarray
    path_segment: np.ndarray
    raw_length: float
    turn_inset: float


def _ordered_oriented_segments(
    strips: List[_SweepStrip],
    *,
    reverse_order: bool,
    start_forward: bool,
) -> List[tuple[np.ndarray, _SweepStrip]]:
    ordered = list(reversed(strips)) if reverse_order else list(strips)
    out: List[tuple[np.ndarray, _SweepStrip]] = []
    for idx, strip in enumerate(ordered):
        seg = np.asarray(strip.path_segment, dtype=float).reshape(2, 2)
        p0 = np.asarray(seg[0], dtype=float)
        p1 = np.asarray(seg[1], dtype=float)
        if ((idx % 2) == 1) == bool(start_forward):
            p0, p1 = p1, p0
        out.append((np.vstack([p0, p1]), strip))
    return out


def _line_polygon_intersections(
    vertices: np.ndarray,
    axis_long: np.ndarray,
    axis_cross: np.ndarray,
    offset: float,
    *,
    eps: float = 1e-9,
) -> np.ndarray:
    """Intersect a convex polygon with the line {x | x·axis_cross = offset}.

    Returns the segment endpoints ordered along ``axis_long``. Empty array if there is no segment.
    """
    pts = np.asarray(vertices, dtype=float).reshape(-1, 2)
    hits: List[np.ndarray] = []
    for i in range(pts.shape[0]):
        p0 = pts[i]
        p1 = pts[(i + 1) % pts.shape[0]]
        d0 = float(np.dot(p0, axis_cross) - offset)
        d1 = float(np.dot(p1, axis_cross) - offset)

        if abs(d0) <= eps and abs(d1) <= eps:
            hits.append(p0.copy())
            hits.append(p1.copy())
            continue
        if abs(d0) <= eps:
            hits.append(p0.copy())
        if d0 * d1 < -eps * eps:
            t = d0 / (d0 - d1)
            hits.append(p0 + t * (p1 - p0))
        elif abs(d1) <= eps:
            hits.append(p1.copy())

    if not hits:
        return np.zeros((0, 2), dtype=float)

    deduped: List[np.ndarray] = []
    for h in hits:
        if not any(float(np.linalg.norm(h - q)) <= 1e-7 for q in deduped):
            deduped.append(h)

    if len(deduped) < 2:
        return np.zeros((0, 2), dtype=float)

    deduped.sort(key=lambda p: float(np.dot(p, axis_long)))
    return np.vstack([deduped[0], deduped[-1]])


def _point_in_convex_polygon(point: np.ndarray, vertices: np.ndarray, *, tol: float = 1e-9) -> bool:
    p = np.asarray(point, dtype=float).reshape(2)
    pts = np.asarray(vertices, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 3:
        return False
    signs = []
    for i in range(pts.shape[0]):
        a = pts[i]
        b = pts[(i + 1) % pts.shape[0]]
        cross = float((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))
        if abs(cross) <= tol:
            continue
        signs.append(np.sign(cross))
    if not signs:
        return True
    return bool(all(s >= 0.0 for s in signs) or all(s <= 0.0 for s in signs))


def _path_inside_convex_polygon(path: np.ndarray, vertices: np.ndarray, *, tol: float = 1e-9) -> bool:
    pts = np.asarray(path, dtype=float).reshape(-1, 2)
    return all(_point_in_convex_polygon(p, vertices, tol=tol) for p in pts)


def _paper_strip_boundaries_eq28_eq29(
    lo: float,
    hi: float,
    swath_b: float,
    *,
    eps: float = 1e-9,
) -> np.ndarray:
    """Return strip boundaries for paper Eq. (28)-(29).

    Let ``B = hi - lo`` be the span between the LOS pair and ``b`` the sonar footprint width.
    When ``B > b``, the paper divides the region into ``n = ceil(B / b)`` strips such that:

    - the two outside strip widths are ``(b + delta) / 2``
    - the inside strip widths are ``delta = (B - b) / (n - 1)``

    This guarantees every strip width is no greater than ``b`` and therefore each strip can be
    fully covered by one survey segment.
    """
    span = float(max(0.0, hi - lo))
    b = float(max(swath_b, 0.0))
    if span <= eps:
        return np.array([lo, hi], dtype=float)
    if b <= eps or span <= b + eps:
        return np.array([lo, hi], dtype=float)

    n = int(np.ceil(span / b))
    if n <= 1:
        return np.array([lo, hi], dtype=float)

    delta = float((span - b) / max(n - 1, 1))
    outer = 0.5 * (b + delta)
    bounds = [float(lo), float(lo + outer)]
    for _ in range(n - 2):
        bounds.append(float(bounds[-1] + delta))
    bounds.append(float(hi))
    arr = np.asarray(bounds, dtype=float)
    arr[0] = float(lo)
    arr[-1] = float(hi)
    return arr


def _segment_with_turn_inset(
    seg: np.ndarray,
    axis_long: np.ndarray,
    *,
    window_length_l: float,
    eps: float = 1e-9,
) -> tuple[np.ndarray, float, float]:
    """Inset a survey segment by ``min(l/2, L/2)`` from both ends.

    This is the paper's boundary-inset turning rule: the USV starts turning before reaching the
    polygon boundary, while the rectangular sensing window still covers the boundary band.
    """
    raw = np.asarray(seg, dtype=float).reshape(2, 2)
    axis = normalize(axis_long)
    if float(np.linalg.norm(axis)) <= eps:
        axis = np.array([1.0, 0.0], dtype=float)
    length = float(np.linalg.norm(raw[1] - raw[0]))
    if length <= eps:
        mid = 0.5 * (raw[0] + raw[1])
        return np.vstack([mid, mid]), 0.0, length

    inset = min(max(0.0, float(window_length_l)) * 0.5, 0.5 * length)
    p0 = raw[0] + inset * axis
    p1 = raw[1] - inset * axis
    if float(np.dot(p1 - p0, axis)) < 0.0:
        mid = 0.5 * (raw[0] + raw[1])
        return np.vstack([mid, mid]), 0.5 * length, length
    return np.vstack([p0, p1]), float(inset), length


def _coverage_polyline_from_strips(
    strips: List[_SweepStrip],
    *,
    reverse_order: bool,
    start_forward: bool,
) -> np.ndarray:
    oriented = _ordered_oriented_segments(
        strips,
        reverse_order=reverse_order,
        start_forward=start_forward,
    )
    return _coverage_polyline_from_oriented_segments(oriented)


def _coverage_polyline_from_oriented_segments(
    oriented: List[tuple[np.ndarray, _SweepStrip]],
) -> np.ndarray:
    if not oriented:
        return np.zeros((0, 2), dtype=float)

    chain: List[np.ndarray] = []
    for seg, _strip in oriented:
        p0 = np.asarray(seg[0], dtype=float)
        p1 = np.asarray(seg[1], dtype=float)
        if not chain:
            chain.append(p0)
            chain.append(p1)
            continue
        if float(np.linalg.norm(chain[-1] - p0)) > 1e-9:
            chain.append(p0)
        if float(np.linalg.norm(chain[-1] - p1)) > 1e-9:
            chain.append(p1)
    return np.vstack(chain)


def _densify_polyline_max_step(path: np.ndarray, max_step: float) -> np.ndarray:
    pts = np.asarray(path, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return pts.copy()
    step = float(max(max_step, 1e-6))
    out: List[np.ndarray] = [np.asarray(pts[0], dtype=float)]
    for idx in range(pts.shape[0] - 1):
        p0 = np.asarray(pts[idx], dtype=float)
        p1 = np.asarray(pts[idx + 1], dtype=float)
        seg = p1 - p0
        seg_len = float(np.linalg.norm(seg))
        if seg_len <= 1e-9:
            continue
        n_sub = max(1, int(np.ceil(seg_len / step)))
        for k in range(1, n_sub + 1):
            frac = float(k) / float(n_sub)
            point = p0 + frac * seg
            if float(np.linalg.norm(point - out[-1])) > 1e-9:
                out.append(point)
    return np.vstack(out)


def _apply_endpoint_relaxed_variant(
    path: np.ndarray,
    oriented_segments: List[tuple[np.ndarray, _SweepStrip]],
    *,
    flip_first: bool,
    flip_last: bool,
) -> List[np.ndarray]:
    pts = np.asarray(path, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2 or not oriented_segments:
        return [pts]

    first_seg = np.asarray(oriented_segments[0][0], dtype=float).reshape(2, 2)
    last_seg = np.asarray(oriented_segments[-1][0], dtype=float).reshape(2, 2)
    first_raw = np.asarray(oriented_segments[0][1].raw_segment, dtype=float).reshape(2, 2)
    last_raw = np.asarray(oriented_segments[-1][1].raw_segment, dtype=float).reshape(2, 2)
    first_start = pts[0]
    last_end = pts[-1]
    endpoint_pool = [
        first_raw[0],
        first_raw[1],
        last_raw[0],
        last_raw[1],
    ]

    def _dedupe_points(points: List[np.ndarray]) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for point in points:
            p = np.asarray(point, dtype=float).reshape(2)
            if any(float(np.linalg.norm(p - q)) <= 1e-9 for q in out):
                continue
            out.append(p)
        return out

    start_options = [None]
    end_options = [None]
    if flip_first:
        start_options = [
            p for p in _dedupe_points(endpoint_pool)
            if float(np.linalg.norm(np.asarray(p, dtype=float) - first_start)) > 1e-9
        ]
    if flip_last:
        end_options = [
            p for p in _dedupe_points(endpoint_pool)
            if float(np.linalg.norm(np.asarray(p, dtype=float) - last_end)) > 1e-9
        ]

    out_paths: List[np.ndarray] = []
    for start_option in start_options:
        for end_option in end_options:
            chain: List[np.ndarray] = []
            if start_option is not None:
                chain.append(np.asarray(start_option, dtype=float).copy())
            for p in pts:
                if not chain or float(np.linalg.norm(p - chain[-1])) > 1e-9:
                    chain.append(np.asarray(p, dtype=float).copy())
            if end_option is not None:
                p = np.asarray(end_option, dtype=float).copy()
                if float(np.linalg.norm(p - chain[-1])) > 1e-9:
                    chain.append(p)
            out_paths.append(np.vstack(chain))
    return out_paths


def _canonical_polyline_signature(path: np.ndarray, *, scale: float = 1e6) -> tuple[int, ...]:
    pts = np.asarray(path, dtype=float).reshape(-1, 2)
    fwd = tuple(int(round(float(v) * scale)) for v in pts.reshape(-1))
    rev = tuple(int(round(float(v) * scale)) for v in pts[::-1].reshape(-1))
    return fwd if fwd <= rev else rev


def _endpoint_signature(
    entry: np.ndarray,
    entry_heading: float,
    exit_: np.ndarray,
    exit_heading: float,
    *,
    scale: float = 1e6,
) -> tuple[int, ...]:
    vals = (
        float(entry[0]),
        float(entry[1]),
        float(entry_heading),
        float(exit_[0]),
        float(exit_[1]),
        float(exit_heading),
    )
    return tuple(int(round(v * scale)) for v in vals)


def _path_length(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _path_cumulative_lengths(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return np.zeros((pts.shape[0],), dtype=float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg, dtype=float)])


def _path_heading_at_index(path: np.ndarray, idx: int) -> float:
    pts = np.asarray(path, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0
    ii = max(0, min(int(idx), pts.shape[0] - 1))
    if ii <= 0:
        delta = np.asarray(pts[1] - pts[0], dtype=float)
    elif ii >= pts.shape[0] - 1:
        delta = np.asarray(pts[-1] - pts[-2], dtype=float)
    else:
        delta = np.asarray(pts[ii + 1] - pts[ii - 1], dtype=float)
    if float(np.linalg.norm(delta)) <= 1e-12:
        return 0.0
    return float(np.arctan2(delta[1], delta[0]))


def _nearest_path_index_for_arclen(cumulative: np.ndarray, target_s: float) -> int:
    cum = np.asarray(cumulative, dtype=float).reshape(-1)
    if cum.size == 0:
        return 0
    idx = int(np.argmin(np.abs(cum - float(target_s))))
    return max(0, min(idx, cum.size - 1))


def _usable_straight_run_length(path: np.ndarray, *, from_start: bool, heading_tol_rad: float = np.deg2rad(10.0)) -> float:
    pts = np.asarray(path, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0

    segment_indices = range(pts.shape[0] - 1) if from_start else range(pts.shape[0] - 2, -1, -1)
    first_heading: float | None = None
    run_len = 0.0
    started = False
    for idx in segment_indices:
        p0 = np.asarray(pts[idx], dtype=float)
        p1 = np.asarray(pts[idx + 1], dtype=float)
        if not from_start:
            p0, p1 = p1, p0
        delta = p1 - p0
        seg_len = float(np.linalg.norm(delta))
        if seg_len <= 1e-9:
            continue
        heading = float(np.arctan2(delta[1], delta[0]))
        if first_heading is None:
            first_heading = heading
            started = True
            run_len += seg_len
            continue
        if abs(float(np.arctan2(np.sin(heading - first_heading), np.cos(heading - first_heading)))) > float(heading_tol_rad):
            break
        started = True
        run_len += seg_len
    return float(run_len if started else 0.0)


def _trimmed_handoff_state_lists(
    path: np.ndarray,
    *,
    resolved_turn_radius: float,
    first_strip_len: float,
    last_strip_len: float,
    samples_per_side: int,
    trim_radius_scale: float,
) -> tuple[tuple[HandoffState, ...], tuple[HandoffState, ...]]:
    pts = np.asarray(path, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        empty: tuple[HandoffState, ...] = tuple()
        return empty, empty

    cum = _path_cumulative_lengths(pts)
    total_len = float(cum[-1]) if cum.size else 0.0
    if total_len <= 1e-9:
        head = _path_heading_at_index(pts, 0)
        state = HandoffState(path_index=0, point=np.asarray(pts[0], dtype=float), heading=head, trim_distance_m=0.0)
        return (state,), (state,)

    n_side = max(1, int(samples_per_side))
    radius_cap = max(float(trim_radius_scale), 0.0) * float(resolved_turn_radius)
    usable_entry_len = float(first_strip_len)
    usable_exit_len = float(last_strip_len)
    if usable_entry_len <= 1e-9:
        usable_entry_len = _usable_straight_run_length(pts, from_start=True)
    if usable_exit_len <= 1e-9:
        usable_exit_len = _usable_straight_run_length(pts, from_start=False)
    entry_dmax = min(max(radius_cap, 0.0), max(0.0, 0.9 * usable_entry_len), max(0.0, 0.25 * total_len))
    exit_dmax = min(max(radius_cap, 0.0), max(0.0, 0.9 * usable_exit_len), max(0.0, 0.25 * total_len))

    def _target_distances(dmax: float) -> List[float]:
        if n_side <= 1 or dmax <= 1e-9:
            return [0.0]
        out = [0.0]
        for k in range(1, n_side):
            frac = float(k) / float(n_side - 1)
            out.append(float(frac * dmax))
        return out

    entry_specs = [(dist, _nearest_path_index_for_arclen(cum, dist)) for dist in _target_distances(entry_dmax)]
    exit_specs = [(dist, _nearest_path_index_for_arclen(cum, total_len - dist)) for dist in _target_distances(exit_dmax)]

    while entry_specs and exit_specs and max(idx for _, idx in entry_specs) >= min(idx for _, idx in exit_specs):
        entry_trim = max(dist for dist, _ in entry_specs)
        exit_trim = max(dist for dist, _ in exit_specs)
        if len(entry_specs) > 1 and (entry_trim >= exit_trim or len(exit_specs) == 1):
            entry_specs = [item for item in entry_specs if item[0] < entry_trim - 1e-9]
            if not entry_specs:
                entry_specs = [(0.0, 0)]
        elif len(exit_specs) > 1:
            exit_specs = [item for item in exit_specs if item[0] < exit_trim - 1e-9]
            if not exit_specs:
                exit_specs = [(0.0, pts.shape[0] - 1)]
        else:
            break

    def _materialize(specs: List[tuple[float, int]]) -> tuple[HandoffState, ...]:
        out: List[HandoffState] = []
        seen: set[int] = set()
        for trim_dist, idx in sorted(specs, key=lambda item: (float(item[0]), int(item[1]))):
            ii = max(0, min(int(idx), pts.shape[0] - 1))
            if ii in seen:
                continue
            seen.add(ii)
            out.append(
                HandoffState(
                    path_index=ii,
                    point=np.asarray(pts[ii], dtype=float),
                    heading=_path_heading_at_index(pts, ii),
                    trim_distance_m=float(trim_dist),
                )
            )
        return tuple(out)

    return _materialize(entry_specs), _materialize(exit_specs)


def _endpoint_heading(path: np.ndarray, *, at_start: bool) -> float:
    pts = np.asarray(path, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0
    if at_start:
        delta = pts[1] - pts[0]
    else:
        delta = pts[-1] - pts[-2]
    if float(np.linalg.norm(delta)) <= 1e-9:
        return 0.0
    return float(np.arctan2(delta[1], delta[0]))


def _coverage_turn_radius_limit(
    oriented_segments: List[tuple[np.ndarray, _SweepStrip]],
    eps: float = 1e-9,
) -> float:
    """Return a conservative feasible radius for intracell curved switchbacks."""
    if len(oriented_segments) < 2:
        return 0.0

    limit = float("inf")
    for i in range(len(oriented_segments) - 1):
        cur_seg, cur_strip = oriented_segments[i]
        nxt_seg, nxt_strip = oriented_segments[i + 1]
        bridge = float(np.linalg.norm(nxt_seg[0] - cur_seg[1]))
        local_limit = min(
            float(cur_strip.turn_inset),
            float(nxt_strip.turn_inset),
            0.5 * bridge,
        )
        limit = min(limit, local_limit)
    if not np.isfinite(limit) or limit <= eps:
        return 0.0
    return float(limit)


def _sample_circular_arc(
    start: np.ndarray,
    goal: np.ndarray,
    center: np.ndarray,
    *,
    turn_sign: float,
    sample_ds: float,
) -> np.ndarray:
    s = np.asarray(start, dtype=float).reshape(2)
    g = np.asarray(goal, dtype=float).reshape(2)
    c = np.asarray(center, dtype=float).reshape(2)
    r = float(np.linalg.norm(s - c))
    if r <= 1e-9:
        return np.vstack([s, g])

    a0 = float(np.arctan2(s[1] - c[1], s[0] - c[0]))
    a1 = float(np.arctan2(g[1] - c[1], g[0] - c[0]))
    if turn_sign > 0.0:
        if a1 <= a0:
            a1 += 2.0 * np.pi
    else:
        if a1 >= a0:
            a1 -= 2.0 * np.pi
    delta = float(a1 - a0)
    arc_len = abs(delta) * r
    m = max(2, int(np.ceil(arc_len / max(sample_ds, 1e-3))))
    pts: List[np.ndarray] = []
    for k in range(m + 1):
        a = a0 + delta * (k / m)
        pts.append(np.array([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], dtype=float))
    pts[0] = s.copy()
    pts[-1] = g.copy()
    return np.vstack(pts)


def _try_build_exact_semicircle_connector(
    cur_seg: np.ndarray,
    cur_strip: _SweepStrip,
    nxt_seg: np.ndarray,
    nxt_strip: _SweepStrip,
    *,
    requested_r: float,
    sample_ds: float,
    eps: float = 1e-9,
) -> np.ndarray | None:
    p0 = np.asarray(cur_seg[1], dtype=float).reshape(2)
    p1 = np.asarray(nxt_seg[0], dtype=float).reshape(2)
    u0 = normalize(np.asarray(cur_seg[1] - cur_seg[0], dtype=float).reshape(2))
    u1 = normalize(np.asarray(nxt_seg[1] - nxt_seg[0], dtype=float).reshape(2))
    if float(np.linalg.norm(u0)) <= eps or float(np.linalg.norm(u1)) <= eps:
        return None
    if float(np.linalg.norm(u0 + u1)) > 1e-6:
        return None

    d = p1 - p0
    dist = float(np.linalg.norm(d))
    if dist <= eps:
        return np.vstack([p0, p1])

    along = abs(float(np.dot(d, u0)))
    if along > max(1e-6, 0.02 * dist):
        return None

    r_sem = 0.5 * dist
    if r_sem > float(cur_strip.turn_inset) + eps or r_sem > float(nxt_strip.turn_inset) + eps:
        return None

    turn_sign = float(np.sign(u0[0] * d[1] - u0[1] * d[0]))
    if abs(turn_sign) <= eps:
        return None
    center = 0.5 * (p0 + p1)
    sample_ds_use = max(0.02, min(float(sample_ds), 0.1 * r_sem))
    return _sample_circular_arc(
        p0,
        p1,
        center,
        turn_sign=turn_sign,
        sample_ds=sample_ds_use,
    )


def _try_build_standard_uturn_connector(
    cur_seg: np.ndarray,
    cur_strip: _SweepStrip,
    nxt_seg: np.ndarray,
    nxt_strip: _SweepStrip,
    *,
    requested_r: float,
    sample_ds: float,
    eps: float = 1e-9,
) -> np.ndarray | None:
    p0 = np.asarray(cur_seg[1], dtype=float).reshape(2)
    p1 = np.asarray(nxt_seg[0], dtype=float).reshape(2)
    u0 = normalize(np.asarray(cur_seg[1] - cur_seg[0], dtype=float).reshape(2))
    u1 = normalize(np.asarray(nxt_seg[1] - nxt_seg[0], dtype=float).reshape(2))
    if float(np.linalg.norm(u0)) <= eps or float(np.linalg.norm(u1)) <= eps:
        return None
    if float(np.linalg.norm(u0 + u1)) > 1e-6:
        return None

    d = p1 - p0
    bridge = float(np.linalg.norm(d))
    if bridge <= eps:
        return np.vstack([p0, p1])

    along = abs(float(np.dot(d, u0)))
    if along > max(1e-6, 0.02 * bridge):
        return None

    local_limit = min(
        float(cur_strip.turn_inset),
        float(nxt_strip.turn_inset),
        0.5 * bridge,
    )
    if local_limit <= eps:
        return None

    cross = float(u0[0] * d[1] - u0[1] * d[0])
    turn_sign = float(np.sign(cross))
    if abs(turn_sign) <= eps:
        return None
    n = turn_sign * np.array([-u0[1], u0[0]], dtype=float)
    across = float(np.dot(d, n))
    if across <= eps:
        return None

    r_use = min(float(requested_r), float(local_limit))
    if r_use <= eps:
        return None
    center1 = p0 + r_use * n
    center2 = p1 - r_use * n
    q1 = center1 + r_use * u0
    q2 = center2 + r_use * u0
    sample_ds_use = max(0.02, min(float(sample_ds), 0.1 * r_use))

    parts: List[np.ndarray] = []
    arc1 = _sample_circular_arc(
        p0,
        q1,
        center1,
        turn_sign=turn_sign,
        sample_ds=sample_ds_use,
    )
    parts.append(arc1)
    if float(np.linalg.norm(q2 - q1)) > eps:
        parts.append(np.vstack([q1, q2]))
    arc2 = _sample_circular_arc(
        q2,
        p1,
        center2,
        turn_sign=turn_sign,
        sample_ds=sample_ds_use,
    )
    parts.append(arc2)

    chain: List[np.ndarray] = []
    for part in parts:
        for p in np.asarray(part, dtype=float).reshape(-1, 2):
            if not chain or float(np.linalg.norm(p - chain[-1])) > eps:
                chain.append(p.copy())
    return np.vstack(chain)


def _build_intracell_connector(
    cur_seg: np.ndarray,
    cur_strip: _SweepStrip,
    nxt_seg: np.ndarray,
    nxt_strip: _SweepStrip,
    *,
    survey_cfg: USVSurveyConfig,
    sample_ds: float,
    strict_intracell_turns: bool = False,
    prefer_semicircle_first: bool = False,
    eps: float = 1e-9,
) -> np.ndarray:
    requested = survey_cfg.resolved_turn_radius()
    p0 = np.asarray(cur_seg[1], dtype=float).reshape(2)
    p1 = np.asarray(nxt_seg[0], dtype=float).reshape(2)
    if float(np.linalg.norm(p1 - p0)) <= eps:
        return np.vstack([p0, p1])
    if not np.isfinite(float(requested)) or float(requested) <= eps:
        return np.vstack([p0, p1])

    requested_r = float(requested)
    bridge = float(np.linalg.norm(p1 - p0))
    local_limit = min(
        float(cur_strip.turn_inset),
        float(nxt_strip.turn_inset),
        0.5 * bridge,
    )
    if local_limit <= eps:
        return np.zeros((0, 2), dtype=float) if strict_intracell_turns else np.vstack([p0, p1])

    r_use = min(requested_r, float(local_limit))
    attempts = []
    if prefer_semicircle_first:
        attempts = [
            _try_build_exact_semicircle_connector,
            _try_build_standard_uturn_connector,
        ]
    else:
        attempts = [
            _try_build_standard_uturn_connector,
            _try_build_exact_semicircle_connector,
        ]

    for builder in attempts:
        conn = builder(
            cur_seg,
            cur_strip,
            nxt_seg,
            nxt_strip,
            requested_r=r_use,
            sample_ds=sample_ds,
            eps=eps,
        )
        if conn is not None and np.asarray(conn, dtype=float).reshape(-1, 2).shape[0] >= 2:
            return np.asarray(conn, dtype=float)

    sample_ds_use = max(0.02, min(float(sample_ds), 0.1 * r_use))
    h0 = float(np.arctan2(cur_seg[1, 1] - cur_seg[0, 1], cur_seg[1, 0] - cur_seg[0, 0]))
    h1 = float(np.arctan2(nxt_seg[1, 1] - nxt_seg[0, 1], nxt_seg[1, 0] - nxt_seg[0, 0]))
    curved = build_curvature_limited_connector(
        p0,
        p1,
        r_min=r_use,
        sample_ds=sample_ds_use,
        start_heading=h0,
        goal_heading=h1,
    )
    curved = np.asarray(curved, dtype=float).reshape(-1, 2)
    if curved.shape[0] >= 2:
        return curved
    return np.zeros((0, 2), dtype=float) if strict_intracell_turns else np.vstack([p0, p1])


def _maybe_smooth_coverage_path(
    path: np.ndarray,
    *,
    oriented_segments: List[tuple[np.ndarray, _SweepStrip]],
    cell_vertices: np.ndarray | None = None,
    survey_cfg: USVSurveyConfig,
    sample_ds: float,
    strict_intracell_turns: bool = False,
    eps: float = 1e-9,
) -> np.ndarray:
    """Build intracell coverage with exact semicircle U-turns when geometry allows."""
    requested_r = float(survey_cfg.resolved_turn_radius())
    if not np.isfinite(requested_r) or requested_r <= eps:
        return np.asarray(path, dtype=float)
    if not oriented_segments:
        return np.asarray(path, dtype=float)

    chain: List[np.ndarray] = []
    first_seg = np.asarray(oriented_segments[0][0], dtype=float).reshape(2, 2)
    chain.append(first_seg[0].copy())
    chain.append(first_seg[1].copy())

    for i in range(len(oriented_segments) - 1):
        cur_seg, cur_strip = oriented_segments[i]
        nxt_seg, nxt_strip = oriented_segments[i + 1]
        conn = _build_intracell_connector(
            np.asarray(cur_seg, dtype=float).reshape(2, 2),
            cur_strip,
            np.asarray(nxt_seg, dtype=float).reshape(2, 2),
            nxt_strip,
            survey_cfg=survey_cfg,
            sample_ds=sample_ds,
            strict_intracell_turns=strict_intracell_turns,
            prefer_semicircle_first=(len(oriented_segments) == 2),
            eps=eps,
        )
        if conn.shape[0] < 2 and strict_intracell_turns:
            return np.zeros((0, 2), dtype=float)
        for p in np.asarray(conn, dtype=float).reshape(-1, 2):
            if float(np.linalg.norm(p - chain[-1])) > eps:
                chain.append(p.copy())
        if float(np.linalg.norm(nxt_seg[0] - chain[-1])) > eps:
            chain.append(np.asarray(nxt_seg[0], dtype=float).copy())
        if float(np.linalg.norm(nxt_seg[1] - chain[-1])) > eps:
            chain.append(np.asarray(nxt_seg[1], dtype=float).copy())

    out = np.vstack(chain)
    if out.shape[0] < 2 or not np.all(np.isfinite(out)):
        return np.zeros((0, 2), dtype=float) if strict_intracell_turns else np.asarray(path, dtype=float)
    if cell_vertices is not None and not _path_inside_convex_polygon(out, cell_vertices, tol=max(eps, 1e-7)):
        return np.zeros((0, 2), dtype=float) if strict_intracell_turns else np.asarray(path, dtype=float)
    return out


def _generate_paper_segments(
    cell: ConvexCell,
    axis: np.ndarray,
    eff_b: float,
    window_length_l: float,
) -> List[_SweepStrip]:
    """Generate paper-style strips and boundary-inset survey segments for one LOS pair."""
    a = normalize(axis)
    if float(np.linalg.norm(a)) <= 1e-12:
        return []
    b = np.array([-a[1], a[0]], dtype=float)
    pts = np.asarray(cell.vertices, dtype=float).reshape(-1, 2)
    cross_proj = pts @ b
    lo = float(np.min(cross_proj))
    hi = float(np.max(cross_proj))
    bounds = _paper_strip_boundaries_eq28_eq29(lo, hi, eff_b)

    strips: List[_SweepStrip] = []
    for i in range(bounds.shape[0] - 1):
        lower = float(bounds[i])
        upper = float(bounds[i + 1])
        if upper - lower <= 1e-9:
            continue
        off = 0.5 * (lower + upper)
        raw = _line_polygon_intersections(pts, a, b, off)
        if raw.size == 0:
            continue
        path_seg, turn_inset, raw_length = _segment_with_turn_inset(
            raw,
            a,
            window_length_l=window_length_l,
        )
        strips.append(
            _SweepStrip(
                lower_offset=lower,
                upper_offset=upper,
                center_offset=float(off),
                raw_segment=np.asarray(raw, dtype=float),
                path_segment=np.asarray(path_seg, dtype=float),
                raw_length=float(raw_length),
                turn_inset=float(turn_inset),
            )
        )
    return strips


def generate_candidate_patterns_mvp(
    cell: ConvexCell,
    survey_cfg: USVSurveyConfig,
    *,
    strict_intracell_turns: bool = False,
    endpoint_relaxed_patterns: bool = False,
    base_pattern_budget_per_family: int = 1,
    relaxed_pattern_budget_per_family: int = 3,
    handoff_window_enabled: bool = True,
    handoff_samples_per_side: int = 3,
    handoff_max_trim_radius_scale: float = 1.0,
) -> List[CandidatePattern]:
    """Generate paper-style candidate patterns for one convex cell.

    This implements the core geometry from the USV paper:
    - one LOS-pair family per unique edge direction of the convex polygon
    - strip placement by Eq. (28)-(29)
    - boundary-inset turning by ``min(l/2, L/2)``
    - four entry/exit variants for each LOS pair
    """
    eff_b = max(float(survey_cfg.effective_swath_width()), 1e-9)
    alpha_v = max(float(survey_cfg.alpha_v), 1e-9)
    alpha_w = max(float(survey_cfg.alpha_w), 1e-9)
    window_l = max(float(survey_cfg.window_length_l), 0.0)
    sample_ds = max(0.25 * eff_b, 0.1)
    if np.isfinite(float(survey_cfg.resolved_turn_radius())):
        handoff_resample_ds = max(0.25, min(float(eff_b), 0.5 * float(survey_cfg.resolved_turn_radius())))
    else:
        handoff_resample_ds = max(0.25, float(eff_b))
    directions = [np.asarray(d, dtype=float) for d in cell.support_directions]
    if not directions:
        directions = [np.asarray(cell.obb_axes[0], dtype=float), np.asarray(cell.obb_axes[1], dtype=float)]

    out: List[CandidatePattern] = []
    seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    next_pattern_id = 0
    max_candidates_per_base = (
        max(1, int(base_pattern_budget_per_family))
        if not endpoint_relaxed_patterns
        else max(1, int(relaxed_pattern_budget_per_family))
    )
    for fam_idx, axis in enumerate(directions):
        strips = _generate_paper_segments(cell, axis, eff_b, window_l)
        if not strips:
            continue
        lanes = len(strips)
        heading = float(np.arctan2(axis[1], axis[0]))
        for local_id, (reverse_order, start_forward) in enumerate(
            (
                (False, True),
                (False, False),
                (True, True),
                (True, False),
            )
        ):
            base_pattern_id = int(4 * fam_idx + local_id)
            base_oriented_segments = _ordered_oriented_segments(
                strips,
                reverse_order=reverse_order,
                start_forward=start_forward,
            )
            if not base_oriented_segments:
                continue
            variant_specs = [("base", False, False)]
            if endpoint_relaxed_patterns:
                variant_specs.extend(
                    [
                        ("flip_first", True, False),
                        ("flip_last", False, True),
                        ("flip_both", True, True),
                    ]
                )
            base_path = _coverage_polyline_from_oriented_segments(base_oriented_segments)
            if base_path.size == 0:
                continue
            base_path = _maybe_smooth_coverage_path(
                base_path,
                oriented_segments=base_oriented_segments,
                cell_vertices=cell.vertices,
                survey_cfg=survey_cfg,
                sample_ds=sample_ds,
                strict_intracell_turns=strict_intracell_turns,
            )
            base_path = np.asarray(base_path, dtype=float).reshape(-1, 2)
            if base_path.shape[0] < 2 or not np.all(np.isfinite(base_path)):
                continue
            base_path_length = _path_length(base_path)
            base_entry = np.asarray(base_path[0], dtype=float)
            base_exit = np.asarray(base_path[-1], dtype=float)
            first_strip_len = float(np.linalg.norm(np.asarray(base_oriented_segments[0][0][1] - base_oriented_segments[0][0][0], dtype=float)))
            last_strip_len = float(np.linalg.norm(np.asarray(base_oriented_segments[-1][0][1] - base_oriented_segments[-1][0][0], dtype=float)))
            local_candidates: List[tuple[tuple[float, float, float, int], tuple[tuple[int, ...], tuple[int, ...]], np.ndarray, np.ndarray, float, float, np.ndarray, str]] = []
            local_seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
            for variant_kind, flip_first, flip_last in variant_specs:
                variant_paths = _apply_endpoint_relaxed_variant(
                    base_path,
                    base_oriented_segments,
                    flip_first=flip_first,
                    flip_last=flip_last,
                )
                for path in variant_paths:
                    if path.size == 0:
                        continue
                    path = np.asarray(path, dtype=float).reshape(-1, 2)
                    if path.shape[0] < 2 or not np.all(np.isfinite(path)):
                        continue
                    if handoff_window_enabled:
                        path = _densify_polyline_max_step(path, handoff_resample_ds)
                    entry = np.asarray(path[0], dtype=float)
                    exit_ = np.asarray(path[-1], dtype=float)
                    entry_heading = _endpoint_heading(path, at_start=True)
                    exit_heading = _endpoint_heading(path, at_start=False)
                    sig = (
                        _canonical_polyline_signature(path),
                        _endpoint_signature(entry, entry_heading, exit_, exit_heading),
                    )
                    if sig in local_seen:
                        continue
                    local_seen.add(sig)
                    path_len = _path_length(path)
                    endpoint_shift = float(np.linalg.norm(entry - base_entry) + np.linalg.norm(exit_ - base_exit))
                    kind_priority = {
                        "base": 0,
                        "flip_first": 1,
                        "flip_last": 2,
                        "flip_both": 3,
                    }.get(variant_kind, 9)
                    local_candidates.append(
                        (
                            (float(path_len - base_path_length), endpoint_shift, path_len, kind_priority),
                            sig,
                            entry,
                            exit_,
                            entry_heading,
                            exit_heading,
                            path,
                            variant_kind,
                        )
                    )
            local_candidates.sort(key=lambda item: item[0])
            for _sort_key, sig, entry, exit_, entry_heading, exit_heading, path, variant_kind in local_candidates[:max_candidates_per_base]:
                if sig in seen:
                    continue
                seen.add(sig)
                entry_handoffs: tuple[HandoffState, ...] = tuple()
                exit_handoffs: tuple[HandoffState, ...] = tuple()
                if handoff_window_enabled:
                    entry_handoffs, exit_handoffs = _trimmed_handoff_state_lists(
                        path,
                        resolved_turn_radius=float(survey_cfg.resolved_turn_radius()),
                        first_strip_len=first_strip_len,
                        last_strip_len=last_strip_len,
                        samples_per_side=max(1, int(handoff_samples_per_side)),
                        trim_radius_scale=float(handoff_max_trim_radius_scale),
                    )
                out.append(
                    CandidatePattern(
                        cell_id=int(cell.id),
                        pattern_id=int(next_pattern_id),
                        base_pattern_id=base_pattern_id,
                        family_id=int(fam_idx),
                        variant_kind=variant_kind,
                        scan_heading=heading,
                        entry_point=entry,
                        exit_point=exit_,
                        entry_heading=entry_heading,
                        exit_heading=exit_heading,
                        coverage_path=path,
                        coverage_cost=_path_length(path) / alpha_v,
                        turn_count=2 * max(0, lanes - 1),
                        family="paper2_los_pair",
                        entry_handoff_states=entry_handoffs,
                        exit_handoff_states=exit_handoffs,
                    )
                )
                next_pattern_id += 1
    return out
