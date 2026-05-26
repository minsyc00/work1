from __future__ import annotations

import unittest

import numpy as np

from paper1.cell_decomposition import SubregionRect
from paper1.graph_builder import GraphData
from paper1.map_generation import ObstacleRect
from paper1.partitioning import PartitionResult
from paper1.stc_endpoint_tree import build_endpoint_tree_T, build_stc_closed_trajectory_for_subgraph


def _axis_aligned(pts: np.ndarray, tol: float = 1e-6) -> bool:
    p = np.asarray(pts, dtype=float)
    for i in range(p.shape[0] - 1):
        dx = abs(float(p[i + 1, 0] - p[i, 0]))
        dy = abs(float(p[i + 1, 1] - p[i, 1]))
        if dx > tol and dy > tol:
            return False
    return True


def _on_global_grid(pts: np.ndarray, step: float, origin: float = 0.0, tol: float = 1e-6) -> bool:
    p = np.asarray(pts, dtype=float)
    if p.size == 0:
        return True
    x_ok = np.all(np.isclose((p[:, 0] - origin) / step, np.round((p[:, 0] - origin) / step), atol=tol))
    y_ok = np.all(np.isclose((p[:, 1] - origin) / step, np.round((p[:, 1] - origin) / step), atol=tol))
    return bool(x_ok and y_ok)


def _stc_axis_segments_quantized(pts: np.ndarray, macro_step: float, tol: float = 1e-4) -> bool:
    """STC / doubled-tree: axis-aligned segments, each of length a multiple of ``macro_step/2``."""
    h = 0.5 * float(macro_step)
    p = np.asarray(pts, dtype=float)
    for i in range(p.shape[0] - 1):
        d = p[i + 1] - p[i]
        L1 = abs(float(d[0])) + abs(float(d[1]))
        if L1 < tol:
            continue
        if abs(float(d[0])) > tol and abs(float(d[1])) > tol:
            return False
        if not np.isclose(L1 / h, np.round(L1 / h), atol=tol / max(h, 1e-9)):
            return False
    return True


class TestStcEndpointTree(unittest.TestCase):
    def test_single_cell_stc_closed_on_grid(self) -> None:
        subs = [SubregionRect(0.0, 0.0, 10.0, 6.0)]
        centers = np.stack([s.center() for s in subs], axis=0)
        graph = GraphData(
            subregions=subs,
            centers=centers,
            edges=[],
            edge_weights=np.zeros(0, dtype=float),
            node_weights=np.array([1.0]),
            scan_strategy=["horizontal"],
        )
        part = PartitionResult(
            phi=np.array([0], dtype=int),
            tree_edges=[[]],
            node_sets=[{0}],
            subgraph_weights=np.array([1.0]),
        )
        pts, dbg = build_stc_closed_trajectory_for_subgraph(
            graph,
            part,
            0,
            r=1.0,
            grid_step_factor=1.0,
            obstacles=None,
            grid_phase=0.0,
            region_size=10.0,
        )
        self.assertGreaterEqual(pts.shape[0], 4)
        self.assertLess(np.linalg.norm(pts[-1] - pts[0]), 1e-6)
        self.assertTrue(_axis_aligned(pts))
        macro = 1.0
        self.assertTrue(
            _on_global_grid(pts, step=macro, origin=0.5) or _stc_axis_segments_quantized(pts, macro),
            "trajectory on macro lattice or STC-style D/2 quantized segments",
        )
        self.assertGreaterEqual(dbg.vertices.shape[0], 2)
        self.assertGreaterEqual(len(dbg.edges_geom), 1)

    def test_two_adjacent_cells_stc_closed(self) -> None:
        subs = [SubregionRect(0.0, 0.0, 10.0, 6.0), SubregionRect(10.0, 0.0, 20.0, 6.0)]
        centers = np.stack([s.center() for s in subs], axis=0)
        graph = GraphData(
            subregions=subs,
            centers=centers,
            edges=[(0, 1)],
            edge_weights=np.array([1.0], dtype=float),
            node_weights=np.array([1.0, 1.0]),
            scan_strategy=["horizontal", "horizontal"],
        )
        part = PartitionResult(
            phi=np.array([0, 0], dtype=int),
            tree_edges=[[(0, 1)]],
            node_sets=[{0, 1}],
            subgraph_weights=np.array([2.0]),
        )
        pts, dbg = build_stc_closed_trajectory_for_subgraph(
            graph,
            part,
            0,
            r=1.0,
            grid_step_factor=1.0,
            obstacles=None,
            grid_phase=0.0,
            region_size=20.0,
        )
        self.assertGreaterEqual(pts.shape[0], 4)
        self.assertLess(np.linalg.norm(pts[-1] - pts[0]), 1e-6)
        self.assertTrue(_axis_aligned(pts))
        macro = 1.0
        self.assertTrue(
            _on_global_grid(pts, step=macro, origin=0.5) or _stc_axis_segments_quantized(pts, macro),
            "trajectory on macro lattice or STC-style D/2 quantized segments",
        )
        # Should have at least one portal point due to MST edge
        self.assertGreaterEqual(len(dbg.portal_points), 1)

    def test_two_rects_gap_mst_yields_single_spanning_tree(self) -> None:
        """4-neighbor grid is disconnected across a 1m gap; MST portal bridge + Steiner keys → one tree."""
        subs = [
            SubregionRect(0.0, 0.0, 10.0, 6.0),
            SubregionRect(11.0, 0.0, 21.0, 6.0),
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
        part = PartitionResult(
            phi=np.array([0, 0], dtype=int),
            tree_edges=[[(0, 1)]],
            node_sets=[{0, 1}],
            subgraph_weights=np.array([2.0]),
        )
        pts, dbg = build_stc_closed_trajectory_for_subgraph(
            graph,
            part,
            0,
            r=1.0,
            grid_step_factor=1.0,
            obstacles=None,
            grid_phase=0.0,
            region_size=21.0,
        )
        n = dbg.vertices.shape[0]
        self.assertGreater(n, 20)
        self.assertEqual(len(dbg.edges), n - 1)

        parent = list(range(n))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for u, v in dbg.edges:
            union(int(u), int(v))
        roots = {find(i) for i in range(n)}
        self.assertEqual(len(roots), 1)
        self.assertGreaterEqual(pts.shape[0], 4)
        self.assertLess(np.linalg.norm(pts[-1] - pts[0]), 1e-6)

    def test_thin_subregion_gets_vertex_and_single_tree(self) -> None:
        """Subregion narrower than r: strict full-cell rule places no vertex; relaxed pass adds lattice centers."""
        subs = [
            SubregionRect(0.0, 0.0, 0.8, 5.0),
            SubregionRect(0.8, 0.0, 10.8, 5.0),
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
        part = PartitionResult(
            phi=np.array([0, 0], dtype=int),
            tree_edges=[[(0, 1)]],
            node_sets=[{0, 1}],
            subgraph_weights=np.array([2.0]),
        )
        pts, dbg = build_stc_closed_trajectory_for_subgraph(
            graph,
            part,
            0,
            r=1.0,
            grid_step_factor=1.0,
            obstacles=None,
            grid_phase=0.0,
            region_size=10.8,
        )
        V = np.asarray(dbg.vertices, dtype=float)
        self.assertTrue(np.any((V[:, 0] >= 0.45) & (V[:, 0] <= 0.55)), "expected lattice point in thin strip near x=0.5")
        n = V.shape[0]
        self.assertEqual(len(dbg.edges), n - 1)
        parent = list(range(n))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for u, v in dbg.edges:
            union(int(u), int(v))
        self.assertEqual(len({find(i) for i in range(n)}), 1)
        self.assertLess(np.linalg.norm(pts[-1] - pts[0]), 1e-6)

    def test_default_faithful_stc_tree_edges_have_length_2r(self) -> None:
        """Paper Fig.4(c): grid_step_factor=2 ⇒ collinear adjacent tree nodes spaced by 2r."""
        subs = [SubregionRect(0.0, 0.0, 10.0, 6.0)]
        centers = np.stack([s.center() for s in subs], axis=0)
        graph = GraphData(
            subregions=subs,
            centers=centers,
            edges=[],
            edge_weights=np.zeros(0, dtype=float),
            node_weights=np.array([1.0]),
            scan_strategy=["horizontal"],
        )
        part = PartitionResult(
            phi=np.array([0], dtype=int),
            tree_edges=[[]],
            node_sets=[{0}],
            subgraph_weights=np.array([1.0]),
        )
        r = 1.0
        gsf = 2.0
        step = gsf * r
        pts, dbg = build_stc_closed_trajectory_for_subgraph(
            graph,
            part,
            0,
            r=r,
            grid_step_factor=gsf,
            grid_phase=0.0,
            obstacles=None,
            region_size=10.0,
        )
        self.assertGreater(len(dbg.edges_geom), 0)
        for a, b in dbg.edges_geom:
            d = float(np.linalg.norm(np.asarray(b, dtype=float) - np.asarray(a, dtype=float)))
            self.assertAlmostEqual(d, step, places=5)
        self.assertLess(np.linalg.norm(pts[-1] - pts[0]), 1e-5)

    def test_auto_grid_phase_beats_zero_for_misaligned_subregion(self) -> None:
        """x_min off default lattice: phase 0 drops a full-cell column; auto phase recovers it."""
        subs = [SubregionRect(0.05, 0.0, 9.95, 5.0)]
        centers = np.stack([s.center() for s in subs], axis=0)
        graph = GraphData(
            subregions=subs,
            centers=centers,
            edges=[],
            edge_weights=np.zeros(0, dtype=float),
            node_weights=np.array([1.0]),
            scan_strategy=["horizontal"],
        )
        part = PartitionResult(
            phi=np.array([0], dtype=int),
            tree_edges=[[]],
            node_sets=[{0}],
            subgraph_weights=np.array([1.0]),
        )
        # region_size=None: isolate grid-phase search from global map inset (see stc_endpoint_tree doc).
        dbg0, v0 = build_endpoint_tree_T(
            graph,
            part,
            0,
            r=1.0,
            grid_step_factor=1.0,
            grid_phase=0.0,
            obstacles=None,
        )
        dbga, va = build_endpoint_tree_T(
            graph,
            part,
            0,
            r=1.0,
            grid_step_factor=1.0,
            grid_phase=None,
            obstacles=None,
        )
        self.assertGreater(va.shape[0], v0.shape[0])
        self.assertGreater(dbga.vertices.shape[0], dbg0.vertices.shape[0])
        self.assertGreater(dbga.grid_phase_used, 0.0)

    def test_thin_strip_relaxed_pass_does_not_readd_obstacle_overlapping_cell(self) -> None:
        """Relaxed thin-strip pass must still reject coverage cells whose square overlaps an obstacle."""
        subs = [SubregionRect(0.0, 0.0, 4.0, 4.0)]
        centers = np.stack([s.center() for s in subs], axis=0)
        graph = GraphData(
            subregions=subs,
            centers=centers,
            edges=[],
            edge_weights=np.zeros(0, dtype=float),
            node_weights=np.array([1.0]),
            scan_strategy=["horizontal"],
        )
        part = PartitionResult(
            phi=np.array([0], dtype=int),
            tree_edges=[[]],
            node_sets=[{0}],
            subgraph_weights=np.array([1.0]),
        )
        # This obstacle does not contain center (3.5, 3.5), but the corresponding 1x1 cell
        # [3,4] x [3,4] overlaps the obstacle and must therefore remain invalid.
        obstacles = [ObstacleRect(x_min=1.2, y_min=1.1, x_max=3.8, y_max=3.3)]
        dbg, _ = build_endpoint_tree_T(
            graph,
            part,
            0,
            r=1.0,
            grid_step_factor=1.0,
            grid_phase=0.0,
            obstacles=obstacles,
            region_size=4.0,
        )
        V = np.asarray(dbg.vertices, dtype=float)
        self.assertFalse(
            np.any(np.all(np.isclose(V, np.array([3.5, 3.5]), atol=1e-9), axis=1)),
            "thin-strip relaxed pass re-added a cell whose coverage square overlaps the obstacle",
        )


if __name__ == "__main__":
    unittest.main()

