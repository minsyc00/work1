from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Sequence

import numpy as np


def _polygon_signed_area(vertices: np.ndarray) -> float:
    pts = np.asarray(vertices, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def polygon_area(vertices: np.ndarray) -> float:
    return abs(_polygon_signed_area(vertices))


def polygon_centroid(vertices: np.ndarray) -> np.ndarray:
    pts = np.asarray(vertices, dtype=float).reshape(-1, 2)
    if pts.shape[0] == 0:
        return np.zeros(2, dtype=float)
    if pts.shape[0] < 3:
        return np.mean(pts, axis=0)
    a = _polygon_signed_area(pts)
    if abs(a) <= 1e-12:
        return np.mean(pts, axis=0)
    x = pts[:, 0]
    y = pts[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    cx = float(np.sum((x + np.roll(x, -1)) * cross) / (6.0 * a))
    cy = float(np.sum((y + np.roll(y, -1)) * cross) / (6.0 * a))
    return np.array([cx, cy], dtype=float)


def normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    vec = np.asarray(v, dtype=float).reshape(-1)
    n = float(np.linalg.norm(vec))
    if n <= eps:
        return np.zeros_like(vec)
    return vec / n


def compute_support_directions(vertices: np.ndarray, *, dedupe_tol: float = 1e-6) -> List[np.ndarray]:
    pts = np.asarray(vertices, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return [np.array([1.0, 0.0], dtype=float)]
    out: List[np.ndarray] = []
    for i in range(pts.shape[0]):
        edge = pts[(i + 1) % pts.shape[0]] - pts[i]
        d = normalize(edge)
        if float(np.linalg.norm(d)) <= dedupe_tol:
            continue
        # Directions +/-d are equivalent for scan orientation; enforce canonical sign.
        if d[0] < -dedupe_tol or (abs(float(d[0])) <= dedupe_tol and d[1] < 0.0):
            d = -d
        if not any(float(np.linalg.norm(d - e)) <= dedupe_tol for e in out):
            out.append(d)
    if not out:
        out.append(np.array([1.0, 0.0], dtype=float))
    return out


def oriented_bounding_box(vertices: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Approximate OBB aligned with ``direction`` and its orthogonal axis."""
    pts = np.asarray(vertices, dtype=float).reshape(-1, 2)
    e1 = normalize(direction)
    if float(np.linalg.norm(e1)) <= 1e-12:
        e1 = np.array([1.0, 0.0], dtype=float)
    e2 = np.array([-e1[1], e1[0]], dtype=float)
    proj1 = pts @ e1
    proj2 = pts @ e2
    min1, max1 = float(np.min(proj1)), float(np.max(proj1))
    min2, max2 = float(np.min(proj2)), float(np.max(proj2))
    c = 0.5 * (min1 + max1) * e1 + 0.5 * (min2 + max2) * e2
    return c, np.stack([e1, e2], axis=0), max1 - min1, max2 - min2


@dataclass(frozen=True)
class ConvexCell:
    """Convex polygon task unit for the fused paper1/paper2 pipeline."""

    id: int
    vertices: np.ndarray
    centroid: np.ndarray
    area: float
    obb_center: np.ndarray
    obb_axes: np.ndarray  # (2,2) rows: long-axis candidate, orthogonal axis
    obb_long: float
    obb_short: float
    support_directions: tuple[np.ndarray, ...] = field(default_factory=tuple)
    source_tag: str = "paper2_convex_bisect"

    @staticmethod
    def from_vertices(
        cell_id: int,
        vertices: Sequence[Sequence[float]] | np.ndarray,
        *,
        source_tag: str = "paper2_convex_bisect",
    ) -> "ConvexCell":
        pts = np.asarray(vertices, dtype=float).reshape(-1, 2)
        ctr = polygon_centroid(pts)
        area = polygon_area(pts)
        dirs = compute_support_directions(pts)
        best_center = ctr.copy()
        best_axes = np.eye(2, dtype=float)
        best_long = 0.0
        best_short = 0.0
        best_area = float("inf")
        for d in dirs:
            c, axes, l1, l2 = oriented_bounding_box(pts, d)
            area_box = l1 * l2
            if area_box < best_area:
                best_area = area_box
                best_center = c
                if l1 >= l2:
                    best_axes = axes
                    best_long, best_short = l1, l2
                else:
                    best_axes = np.stack([axes[1], axes[0]], axis=0)
                    best_long, best_short = l2, l1
        return ConvexCell(
            id=int(cell_id),
            vertices=pts,
            centroid=ctr,
            area=float(area),
            obb_center=best_center,
            obb_axes=best_axes,
            obb_long=float(best_long),
            obb_short=float(best_short),
            support_directions=tuple(np.asarray(d, dtype=float) for d in dirs),
            source_tag=source_tag,
        )

    def span(self) -> float:
        return float(self.obb_long)

    def shape_fill_ratio(self) -> float:
        box_area = float(self.obb_long * self.obb_short)
        if box_area <= 1e-12:
            return 0.0
        return float(self.area) / box_area


@dataclass(frozen=True)
class SharedBoundary:
    """Geometric adjacency descriptor between two convex cells."""

    cell_i: int
    cell_j: int
    segment: np.ndarray  # (2,2)
    length: float
    normal_ij: np.ndarray


@dataclass(frozen=True)
class TaskGraphNode:
    """Task-layer node that binds geometry and workload metadata."""

    cell_id: int
    weight: float
    best_scan_heading: float
    weight_mode: str


def build_shared_boundaries(cells: Iterable[ConvexCell], *, eps: float = 1e-6) -> List[SharedBoundary]:
    """MVP placeholder for cell adjacency extraction.

    The full paper2 pipeline should compute exact polygon-edge overlap. For the initial scaffold,
    this function intentionally returns an empty list and lets graph construction fall back to
    simpler adjacency schemes until polygon-aware adjacency is wired in.
    """
    _ = list(cells)
    _ = eps
    return []
