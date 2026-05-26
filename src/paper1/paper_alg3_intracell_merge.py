"""Intracellular scanning-branch connection (Paper Sec. IV, Algorithm 3).

When ``cell`` is provided, branches are treated as an **undirected path graph** on
parallel strips: two branches are *spatially adjacent* iff their strip coordinates
(orthogonal to sweep) differ by one coverage pitch ``grid_step_factor * r`` within
``math.isclose`` (paper-style tolerance instead of raw ``==``). The visit order is
the geometric sort of strips; the polyline is built by walking that path **forward
or backward**, choosing per-branch orientation to minimise connector turns—
analogous to preferring ``x(e_{next})`` / ``y(e_{next})`` alignment with the current
endpoint before general Manhattan bridges.

If ``cell`` is omitted, behaviour falls back to legacy **enumeration index** order
(compatible with older callers).
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .trajectory_generation import _append_sweep_segment, _manhattan_bridge


def _manhattan_len(a: np.ndarray, b: np.ndarray) -> float:
    return abs(float(a[0] - b[0])) + abs(float(a[1] - b[1]))


def _axis_collinear(p: np.ndarray, q: np.ndarray, *, abs_tol: float) -> bool:
    """Paper-style same horizontal or vertical line (tolerant)."""
    return math.isclose(float(p[0]), float(q[0]), abs_tol=abs_tol) or math.isclose(
        float(p[1]), float(q[1]), abs_tol=abs_tol
    )


def _bridge_metrics_paper(
    cur: np.ndarray,
    nxt: np.ndarray,
    *,
    tol: float,
    axis_tol: float,
) -> Tuple[int, float]:
    """Prefer single-axis connector when endpoints share x or y within ``axis_tol``."""
    cur = np.asarray(cur, dtype=float).reshape(2)
    nxt = np.asarray(nxt, dtype=float).reshape(2)
    if _axis_collinear(cur, nxt, abs_tol=axis_tol):
        return 0, float(_manhattan_len(cur, nxt))
    _, extra = _manhattan_bridge(cur, nxt, tol=tol)
    return int(extra), float(_manhattan_len(cur, nxt))


def _strip_line_coordinate(br: object) -> float:
    """Scalar coordinate constant along each parallel branch (sort key)."""
    horizontal = bool(getattr(br, "horizontal"))
    a = np.asarray(getattr(br, "a"), dtype=float).reshape(2)
    if horizontal:
        return float(a[1])
    return float(a[0])


def _expected_step(*, r: float, grid_step_factor: float) -> float:
    return float(grid_step_factor) * float(r)


def _spatial_visit_order(
    branches: Sequence[object],
    *,
    cell: "SubregionRect",
    r: float,
    grid_step_factor: float,
    coord_tol: float,
    step_rel_tol: float = 1e-5,
) -> List[int]:
    """Sort branch indices by strip line; verify consecutive strip spacing ≈ step."""
    n = len(branches)
    if n <= 1:
        return list(range(n))
    step = _expected_step(r=r, grid_step_factor=grid_step_factor)
    axis_tol = max(coord_tol, 1e-6 * max(float(cell.width()), float(cell.height()), 1.0))
    order = sorted(range(n), key=lambda i: (_strip_line_coordinate(branches[i]), i))
    coords = [_strip_line_coordinate(branches[i]) for i in order]
    for a, b in zip(coords, coords[1:]):
        gap = abs(b - a)
        if not math.isclose(gap, step, rel_tol=step_rel_tol, abs_tol=axis_tol):
            # Non-uniform spacing (partial strip / numerical drift): keep builder order.
            return list(range(n))
    return order


def _orientations(br: object) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Two directed traversals of one undirected branch segment."""
    a = np.asarray(getattr(br, "a"), dtype=float).reshape(2)
    b = np.asarray(getattr(br, "b"), dtype=float).reshape(2)
    return [(a, b), (b, a)]


def _polyline_chain_greedy_orientations(
    branches_seq: Sequence[object],
    *,
    tol: float,
    axis_tol: float,
    turn_counter: Optional[List[int]],
) -> np.ndarray:
    """Greedy orientation along a fixed branch sequence (length >= 1)."""
    if not branches_seq:
        return np.zeros((0, 2), dtype=float)
    points: List[np.ndarray] = []
    n = len(branches_seq)
    if n == 1:
        br0 = branches_seq[0]
        best: Optional[Tuple[Tuple[float, float], Tuple[np.ndarray, np.ndarray]]] = None
        for e, x in _orientations(br0):
            key = (float(e[0]), float(e[1]))
            if best is None or key < best[0]:
                best = (key, (e, x))
        assert best is not None
        _e, _x = best[1]
        _append_sweep_segment(points, np.array([_e, _x], dtype=float), tol=tol, turn_counter=turn_counter)
        return np.array(points, dtype=float)

    br0, br1 = branches_seq[0], branches_seq[1]
    best_key: Optional[Tuple[int, float, float, float, float, float]] = None
    best_e0x0: Optional[Tuple[np.ndarray, np.ndarray]] = None
    for e0, x0 in _orientations(br0):
        for e1, _x1 in _orientations(br1):
            ex, ln = _bridge_metrics_paper(np.asarray(x0, dtype=float), np.asarray(e1, dtype=float), tol=tol, axis_tol=axis_tol)
            key = (ex, ln, float(e0[0]), float(e0[1]), float(e1[0]), float(e1[1]))
            if best_key is None or key < best_key:
                best_key = key
                best_e0x0 = (e0, x0)

    assert best_e0x0 is not None
    e0, x0 = best_e0x0
    _append_sweep_segment(points, np.array([e0, x0], dtype=float), tol=tol, turn_counter=turn_counter)
    prev_exit = np.asarray(x0, dtype=float).reshape(2)

    for i in range(1, n):
        br = branches_seq[i]
        best_o: Optional[Tuple[Tuple[int, float, float, float], Tuple[np.ndarray, np.ndarray]]] = None
        for e, x in _orientations(br):
            ex, ln = _bridge_metrics_paper(prev_exit, np.asarray(e, dtype=float).reshape(2), tol=tol, axis_tol=axis_tol)
            tkey = (ex, ln, float(e[0]), float(e[1]))
            if best_o is None or tkey < best_o[0]:
                best_o = (tkey, (e, x))
        assert best_o is not None
        e, x = best_o[1]
        _append_sweep_segment(points, np.array([e, x], dtype=float), tol=tol, turn_counter=turn_counter)
        prev_exit = np.asarray(x, dtype=float).reshape(2)

    return np.array(points, dtype=float)


def polyline_from_scan_branches_algorithm3(
    branches: Sequence[object],
    *,
    tol: float = 1e-7,
    turn_counter: Optional[List[int]] = None,
    cell: Optional["SubregionRect"] = None,
    r: float = 1.0,
    grid_step_factor: float = 2.0,
) -> np.ndarray:
    """Algorithm 3 intracellular merge: spatial strip graph + tolerant collinear bridges.

    With ``cell`` set, branch adjacency follows equispaced parallel strips in the
    rectangle; visit order is the geometric sort of strip lines (``math.isclose``
    pitch check). The walk direction is the better of forward / reverse along that
    chain by greedy turn count. Without ``cell``, uses legacy enumeration index
    order (single forward pass only).
    """
    if not branches:
        return np.zeros((0, 2), dtype=float)

    axis_tol = max(tol, 1e-5)

    if cell is None:
        seq = list(branches)
        return _polyline_chain_greedy_orientations(
            seq, tol=tol, axis_tol=axis_tol, turn_counter=turn_counter
        )

    order = _spatial_visit_order(
        branches,
        cell=cell,
        r=r,
        grid_step_factor=grid_step_factor,
        coord_tol=max(tol, 1e-6),
    )
    seq_fwd = [branches[i] for i in order]
    seq_rev = list(reversed(seq_fwd))

    tc0: List[int] = [0]
    tc1: List[int] = [0]
    poly0 = _polyline_chain_greedy_orientations(seq_fwd, tol=tol, axis_tol=axis_tol, turn_counter=tc0)
    poly1 = _polyline_chain_greedy_orientations(seq_rev, tol=tol, axis_tol=axis_tol, turn_counter=tc1)

    key0 = (int(tc0[0]), float(poly0.shape[0]))
    key1 = (int(tc1[0]), float(poly1.shape[0]))
    if key1 < key0:
        chosen, t_add = poly1, int(tc1[0])
    else:
        chosen, t_add = poly0, int(tc0[0])

    if turn_counter is not None:
        turn_counter[0] += t_add

    return chosen
