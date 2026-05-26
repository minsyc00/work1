from __future__ import annotations

import unittest

import numpy as np

from paper1.algorithm3_global_tree import (
    _edges_from_polyline_points,
    compute_global_tree_portal_trajectory,
    compute_global_tree_portal_trajectory_debug,
)
from paper1.cell_decomposition import SubregionRect
from paper1.paper1_alg3 import build_scan_branches_for_cell
from paper1.graph_builder import GraphData
from paper1.partitioning import PartitionResult


def _nondegenerate_polyline_edges(points: np.ndarray, *, tol: float) -> int:
    p = np.asarray(points, dtype=float)
    n = 0
    for i in range(p.shape[0] - 1):
        if float(np.linalg.norm(p[i + 1] - p[i])) > tol:
            n += 1
    return n


def _geom_edge_count_and_length(edges: list, *, tol: float) -> tuple[int, float]:
    n = 0
    length = 0.0
    for a, b in edges:
        aa = np.asarray(a, dtype=float).reshape(2)
        bb = np.asarray(b, dtype=float).reshape(2)
        d = float(np.linalg.norm(bb - aa))
        if d > tol:
            n += 1
            length += d
    return n, length


def _axis_aligned_segments(pts: np.ndarray, *, tol: float = 1e-2) -> bool:
    p = np.asarray(pts, dtype=float)
    if p.shape[0] < 2:
        return True
    for i in range(p.shape[0] - 1):
        dx = abs(float(p[i + 1, 0] - p[i, 0]))
        dy = abs(float(p[i + 1, 1] - p[i, 1]))
        if dx > tol and dy > tol:
            return False
    return True


class TestAlgorithm3GlobalTree(unittest.TestCase):
    def test_single_cell_closed_axis_aligned(self) -> None:
        subs = [SubregionRect(0.0, 0.0, 12.0, 8.0)]
        centers = np.stack([s.center() for s in subs], axis=0)
        graph = GraphData(
            subregions=subs,
            centers=centers,
            edges=[],
            edge_weights=np.zeros(0, dtype=float),
            node_weights=np.array([1.0]),
            scan_strategy=["horizontal"],
        )
        partition = PartitionResult(
            phi=np.array([0], dtype=int),
            tree_edges=[[]],
            node_sets=[{0}],
            subgraph_weights=np.array([1.0]),
        )
        pts, _, portals = compute_global_tree_portal_trajectory(
            graph, partition, 0, r=1.0, obstacles=None
        )
        self.assertGreaterEqual(pts.shape[0], 2)
        self.assertLess(np.linalg.norm(pts[-1] - pts[0]), 1e-3)
        self.assertTrue(_axis_aligned_segments(pts))
        self.assertEqual(portals, [])

    def test_two_adjacent_cells_portal_and_closed(self) -> None:
        subs = [
            SubregionRect(0.0, 0.0, 10.0, 6.0),
            SubregionRect(10.0, 0.0, 20.0, 6.0),
        ]
        centers = np.stack([s.center() for s in subs], axis=0)
        graph = GraphData(
            subregions=subs,
            centers=centers,
            edges=[(0, 1)],
            edge_weights=np.array([1.0], dtype=float),
            node_weights=np.array([1.0, 1.0]),
            scan_strategy=["horizontal", "horizontal"],
        )
        partition = PartitionResult(
            phi=np.array([0, 0], dtype=int),
            tree_edges=[[(0, 1)]],
            node_sets=[{0, 1}],
            subgraph_weights=np.array([2.0]),
        )
        pts, _, portals = compute_global_tree_portal_trajectory(
            graph, partition, 0, r=1.0, obstacles=None
        )
        self.assertGreaterEqual(pts.shape[0], 2)
        self.assertLess(np.linalg.norm(pts[-1] - pts[0]), 1e-3)
        self.assertTrue(_axis_aligned_segments(pts))
        self.assertEqual(len(portals), 1)

    def test_edges_from_polyline_skips_degenerate(self) -> None:
        p = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]], dtype=float)
        e = _edges_from_polyline_points(p, tol=1e-6)
        self.assertEqual(len(e), 1)
        self.assertTrue(np.allclose(e[0][0], [0, 0]))
        self.assertTrue(np.allclose(e[0][1], [1, 0]))

    def test_fig4_global_tree_edges_match_final_polyline(self) -> None:
        """Fig.4(c) geometry must include every segment of the closed trajectory (portal + bridges)."""
        subs = [
            SubregionRect(0.0, 0.0, 10.0, 6.0),
            SubregionRect(10.0, 0.0, 20.0, 6.0),
        ]
        centers = np.stack([s.center() for s in subs], axis=0)
        graph = GraphData(
            subregions=subs,
            centers=centers,
            edges=[(0, 1)],
            edge_weights=np.array([1.0], dtype=float),
            node_weights=np.array([1.0, 1.0]),
            scan_strategy=["horizontal", "horizontal"],
        )
        partition = PartitionResult(
            phi=np.array([0, 0], dtype=int),
            tree_edges=[[(0, 1)]],
            node_sets=[{0, 1}],
            subgraph_weights=np.array([2.0]),
        )
        tol = 1e-4
        pts, _, _, dbg = compute_global_tree_portal_trajectory_debug(graph, partition, 0, r=1.0, obstacles=None, connect_tol=tol)
        self.assertGreaterEqual(pts.shape[0], 2)
        n_poly = _nondegenerate_polyline_edges(pts, tol=tol)
        n_geom, len_geom = _geom_edge_count_and_length(dbg.global_tree_edges_geom, tol=tol)
        n_poly2, len_poly = _geom_edge_count_and_length(_edges_from_polyline_points(pts, tol), tol=tol)
        self.assertEqual(n_geom, n_poly)
        self.assertEqual(n_geom, n_poly2)
        self.assertAlmostEqual(len_geom, len_poly, places=3)

    def test_debug_variant_preserves_points(self) -> None:
        subs = [
            SubregionRect(0.0, 0.0, 10.0, 6.0),
            SubregionRect(10.0, 0.0, 20.0, 6.0),
        ]
        centers = np.stack([s.center() for s in subs], axis=0)
        graph = GraphData(
            subregions=subs,
            centers=centers,
            edges=[(0, 1)],
            edge_weights=np.array([1.0], dtype=float),
            node_weights=np.array([1.0, 1.0]),
            scan_strategy=["horizontal", "horizontal"],
        )
        partition = PartitionResult(
            phi=np.array([0, 0], dtype=int),
            tree_edges=[[(0, 1)]],
            node_sets=[{0, 1}],
            subgraph_weights=np.array([2.0]),
        )
        pts0, turns0, portals0 = compute_global_tree_portal_trajectory(graph, partition, 0, r=1.0, obstacles=None)
        pts1, turns1, portals1, dbg = compute_global_tree_portal_trajectory_debug(graph, partition, 0, r=1.0, obstacles=None)
        self.assertTrue(np.allclose(pts0, pts1, atol=1e-9))
        self.assertEqual(turns0, turns1)
        self.assertEqual(portals0, portals1)
        self.assertEqual(sorted(map(tuple, portals1)), sorted((float(p[0]), float(p[1])) for p in dbg.portal_points))

    def test_parallel_strips_spaced_by_2r(self) -> None:
        # w >= h, strategy horizontal → vertical strips (constant x), spacing grid_step_factor * r = 2r.
        sub = SubregionRect(0.0, 0.0, 10.0, 6.0)
        br = build_scan_branches_for_cell(sub, 0, strategy="horizontal", r=1.0, grid_step_factor=2.0)
        self.assertGreaterEqual(len(br), 2)
        xs = sorted({float(b.a[0]) for b in br})
        for i in range(1, len(xs)):
            self.assertAlmostEqual(xs[i] - xs[i - 1], 2.0, places=4)


if __name__ == "__main__":
    unittest.main()
