"""Paper 1 Section IV / Algorithm 3 helpers: tree/path checks on scan polylines.

The PDF has no full pseudocode; we document deterministic choices in module comments.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

from .trajectory_generation import _dedupe_consecutive


def _round_key(p: np.ndarray, *, scale: float = 1e6) -> Tuple[int, int]:
    return (int(round(float(p[0]) * scale)), int(round(float(p[1]) * scale)))


def intracell_polyline_tree_stats(
    points: np.ndarray,
    *,
    tol: float = 1e-4,
) -> Tuple[int, int, bool]:
    """Return (n_vertices, n_edges, is_tree_path) for an **open** polyline after vertex dedup.

    For a **simple path** graph: connected, |E| = |V| - 1, max degree 2 (two leaves).
    """
    pts = _dedupe_consecutive([np.asarray(p, dtype=float).reshape(2) for p in points], tol)
    if len(pts) < 2:
        return len(pts), 0, len(pts) <= 1

    key_to_vid: Dict[Tuple[int, int], int] = {}
    vid_seq: List[int] = []
    for p in pts:
        k = _round_key(p)
        if k not in key_to_vid:
            key_to_vid[k] = len(key_to_vid)
        vid_seq.append(key_to_vid[k])

    n_v = len(key_to_vid)
    edges_set: Set[Tuple[int, int]] = set()
    for i in range(len(vid_seq) - 1):
        a, b = vid_seq[i], vid_seq[i + 1]
        if a == b:
            continue
        edges_set.add((min(a, b), max(a, b)))
    n_e = len(edges_set)

    deg = [0] * n_v
    for a, b in edges_set:
        deg[a] += 1
        deg[b] += 1

    # Union-find connectivity
    parent = list(range(n_v))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a, b in edges_set:
        union(a, b)
    roots = {find(i) for i in range(n_v)}
    connected = len(roots) == 1

    is_path_tree = (
        connected
        and n_e == n_v - 1
        and n_v >= 1
        and max(deg, default=0) <= 2
        and sum(1 for d in deg if d == 1) <= 2
    )
    return n_v, n_e, bool(is_path_tree)


def build_intracell_branch_edges_for_serpentine(branches: Sequence[object]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Undirected coverage segments — one per branch object with ``.a`` / ``.b`` endpoints."""
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for br in branches:
        a = np.asarray(getattr(br, "a"), dtype=float).reshape(2)
        b = np.asarray(getattr(br, "b"), dtype=float).reshape(2)
        out.append((a, b))
    return out
