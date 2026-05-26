from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass(frozen=True)
class DubinsSmoothingConfig:
    r_min: float
    sample_ds: float = 0.5


def _norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))


def _unit(v: np.ndarray) -> np.ndarray:
    n = _norm(v)
    if n <= 1e-12:
        return np.zeros(2, dtype=float)
    return v / n


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _wrap_to_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def _polyline_length(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _endpoint_heading(points: np.ndarray, *, at_start: bool) -> float | None:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return None
    delta = pts[1] - pts[0] if at_start else pts[-1] - pts[-2]
    if _norm(delta) <= 1e-9:
        return None
    return float(np.arctan2(delta[1], delta[0]))


def _dedupe_consecutive_points(points: list[np.ndarray], tol: float = 1e-9) -> np.ndarray:
    if not points:
        return np.zeros((0, 2), dtype=float)
    out: List[np.ndarray] = [np.asarray(points[0], dtype=float).reshape(2)]
    for p in points[1:]:
        q = np.asarray(p, dtype=float).reshape(2)
        if _norm(q - out[-1]) > tol:
            out.append(q)
    return np.vstack(out)


def _line_intersection(p: np.ndarray, d: np.ndarray, q: np.ndarray, e: np.ndarray) -> np.ndarray | None:
    """Intersection of p + t d and q + s e."""
    den = _cross2(d, e)
    if abs(den) <= 1e-12:
        return None
    t = _cross2(q - p, e) / den
    return p + t * d


def _smooth_polyline_core(
    points: np.ndarray,
    cfg: DubinsSmoothingConfig,
    *,
    closed: bool,
) -> np.ndarray:
    """Corner-rounding with circular arcs constrained by r_min."""
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] < (4 if closed else 3):
        return pts.copy()
    if closed and _norm(pts[-1] - pts[0]) > 1e-9:
        pts = np.vstack([pts, pts[0].reshape(1, 2)])

    n = pts.shape[0] - 1 if closed else pts.shape[0]
    out: List[np.ndarray] = []
    ds = max(1e-3, float(cfg.sample_ds))
    r = max(1e-3, float(cfg.r_min))

    if not closed:
        out.append(pts[0].copy())

    i_lo = 0 if closed else 1
    i_hi = n if closed else n - 1
    for i in range(i_lo, i_hi):
        p_prev = pts[(i - 1) % n] if closed else pts[i - 1]
        p = pts[i]
        p_next = pts[(i + 1) % n] if closed else pts[i + 1]
        v_in = p - p_prev
        v_out = p_next - p
        l_in = _norm(v_in)
        l_out = _norm(v_out)
        if l_in <= 1e-9 or l_out <= 1e-9:
            continue
        u_in = _unit(v_in)      # from prev -> p
        u_out = _unit(v_out)    # from p -> next

        # turn angle between incoming direction (-u_in as heading into p) and outgoing u_out
        dotv = float(np.clip(np.dot(-u_in, u_out), -1.0, 1.0))
        phi = float(np.arccos(dotv))  # (0, pi]
        if phi <= 1e-3 or phi >= np.pi - 1e-3:
            # straight or U-turn degenerate
            if not out or _norm(out[-1] - p) > 1e-9:
                out.append(p.copy())
            continue

        d = r * np.tan(phi / 2.0)
        d = min(d, 0.5 * l_in, 0.5 * l_out)
        if d <= 1e-6:
            if not out or _norm(out[-1] - p) > 1e-9:
                out.append(p.copy())
            continue

        t1 = p - u_in * d
        t2 = p + u_out * d
        turn_sign = np.sign(_cross2(-u_in, u_out))
        if abs(turn_sign) <= 1e-9:
            if not out or _norm(out[-1] - p) > 1e-9:
                out.append(p.copy())
            continue
        # left normal for incoming heading into corner is rot90(-u_in)
        h_in = -u_in
        h_out = u_out
        n_in = np.array([-h_in[1], h_in[0]], dtype=float) * turn_sign
        n_out = np.array([-h_out[1], h_out[0]], dtype=float) * turn_sign
        c = _line_intersection(t1, n_in, t2, n_out)
        if c is None:
            if not out or _norm(out[-1] - p) > 1e-9:
                out.append(p.copy())
            continue

        if not out or _norm(out[-1] - t1) > 1e-9:
            out.append(t1.copy())

        a1 = float(np.arctan2(t1[1] - c[1], t1[0] - c[0]))
        a2 = float(np.arctan2(t2[1] - c[1], t2[0] - c[0]))
        if turn_sign > 0:
            if a2 <= a1:
                a2 += 2 * np.pi
            arc_len = r * (a2 - a1)
            m = max(1, int(np.ceil(arc_len / ds)))
            for k in range(1, m):
                a = a1 + (a2 - a1) * (k / m)
                out.append(np.array([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], dtype=float))
        else:
            if a2 >= a1:
                a2 -= 2 * np.pi
            arc_len = r * (a1 - a2)
            m = max(1, int(np.ceil(arc_len / ds)))
            for k in range(1, m):
                a = a1 + (a2 - a1) * (k / m)
                out.append(np.array([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], dtype=float))
        out.append(t2.copy())

    if not out:
        return pts.copy()
    arr = np.array(out, dtype=float)
    if not closed and _norm(arr[-1] - pts[-1]) > 1e-9:
        arr = np.vstack([arr, pts[-1].reshape(1, 2)])
    if closed and _norm(arr[-1] - arr[0]) > 1e-6:
        arr = np.vstack([arr, arr[0].reshape(1, 2)])
    return arr


def smooth_closed_polyline_dubins(points: np.ndarray, cfg: DubinsSmoothingConfig) -> np.ndarray:
    return _smooth_polyline_core(points, cfg, closed=True)


def smooth_open_polyline_dubins(points: np.ndarray, cfg: DubinsSmoothingConfig) -> np.ndarray:
    return _smooth_polyline_core(points, cfg, closed=False)


def build_curvature_limited_connector(
    start: np.ndarray,
    goal: np.ndarray,
    *,
    r_min: float,
    sample_ds: float = 0.5,
    start_heading: Optional[float] = None,
    goal_heading: Optional[float] = None,
) -> np.ndarray:
    """Build an open connector that approximately respects heading and turn-radius limits.

    This is an MVP Dubins-like connector: it inserts heading-aligned lead-in/lead-out
    points and rounds the resulting broken line with the same radius-constrained corner
    smoothing used elsewhere in the stack.
    """
    p0 = np.asarray(start, dtype=float).reshape(2)
    p1 = np.asarray(goal, dtype=float).reshape(2)
    d = float(np.linalg.norm(p1 - p0))
    if d <= 1e-9:
        return np.vstack([p0, p1])

    r = max(float(r_min), 1e-3)
    hs = None if start_heading is None else np.array([np.cos(float(start_heading)), np.sin(float(start_heading))], dtype=float)
    hg = None if goal_heading is None else np.array([np.cos(float(goal_heading)), np.sin(float(goal_heading))], dtype=float)
    direct_heading = float(np.arctan2((p1 - p0)[1], (p1 - p0)[0]))
    heading_tol = float(np.deg2rad(8.0))

    def _direct_mismatch(heading: Optional[float]) -> float:
        if heading is None:
            return 0.0
        return abs(_wrap_to_pi(direct_heading - float(heading)))

    straight_allowed = (
        (hs is None and hg is None)
        or (_direct_mismatch(start_heading) <= heading_tol and _direct_mismatch(goal_heading) <= heading_tol)
    )
    lead = min(max(2.0 * r, r), 0.25 * d)

    def _finalize(raw_pts: list[np.ndarray]) -> np.ndarray:
        raw = _dedupe_consecutive_points(raw_pts)
        if raw.shape[0] < 3:
            return raw
        return smooth_open_polyline_dubins(raw, DubinsSmoothingConfig(r_min=r, sample_ds=sample_ds))

    candidates: List[tuple[str, np.ndarray]] = []
    if straight_allowed:
        candidates.append(("straight", np.vstack([p0, p1])))
    if hs is not None and hg is not None:
        candidates.append(("both", _finalize([p0, p0 + lead * hs, p1 - lead * hg, p1])))
    if hs is not None:
        candidates.append(("start_only", _finalize([p0, p0 + lead * hs, p1])))
    if hg is not None:
        candidates.append(("goal_only", _finalize([p0, p1 - lead * hg, p1])))
    if not candidates:
        candidates.append(("straight", np.vstack([p0, p1])))

    max_length = max(1.75 * d, d + 6.0 * r)
    best_score = float("inf")
    best_path: Optional[np.ndarray] = None
    fallback_score = float("inf")
    fallback_path: Optional[np.ndarray] = None
    for name, pts in candidates:
        pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        if pts.shape[0] < 2 or not np.all(np.isfinite(pts)):
            continue
        length = _polyline_length(pts)

        score = float(length)
        h0 = _endpoint_heading(pts, at_start=True)
        h1 = _endpoint_heading(pts, at_start=False)
        if start_heading is not None and h0 is not None:
            score += d * abs(_wrap_to_pi(h0 - float(start_heading))) / np.pi
        if goal_heading is not None and h1 is not None:
            score += d * abs(_wrap_to_pi(h1 - float(goal_heading))) / np.pi
        if name == "both":
            score -= 0.02 * d

        if score < fallback_score:
            fallback_score = score
            fallback_path = pts
        if length <= max_length and score < best_score:
            best_score = score
            best_path = pts

    if best_path is not None:
        return best_path
    if fallback_path is not None:
        return fallback_path
    return np.vstack([p0, p1])

