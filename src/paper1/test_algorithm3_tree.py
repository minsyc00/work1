from __future__ import annotations

import unittest

import numpy as np

from paper1.algorithm3_tree import build_intracell_branch_edges_for_serpentine, intracell_polyline_tree_stats
from paper1.cell_decomposition import SubregionRect
from paper1.graph_builder import GraphData
from paper1.paper1_alg3 import build_scan_branches_for_cell, polyline_from_scan_branches_serpentine
from paper1.trajectory_generation import _mst_edges_induced_subgraph


class TestAlgorithm3Tree(unittest.TestCase):
    def test_mst_skeleton_prefers_short_chain(self) -> None:
        """Kruskal on {0,1,2}: avoid expensive direct 0-2 when 0-1 and 1-2 are cheap."""
        subs = [
            SubregionRect(0.0, 0.0, 1.0, 1.0),
            SubregionRect(1.0, 0.0, 2.0, 1.0),
            SubregionRect(2.0, 0.0, 3.0, 1.0),
        ]
        centers = np.stack([s.center() for s in subs], axis=0)
        edges = [(0, 1), (1, 2), (0, 2)]
        ew = np.array([1.0, 1.0, 100.0], dtype=float)
        graph = GraphData(
            subregions=subs,
            centers=centers,
            edges=edges,
            edge_weights=ew,
            node_weights=np.zeros(3),
            scan_strategy=["horizontal"] * 3,
        )
        mst = _mst_edges_induced_subgraph(graph, {0, 1, 2})
        self.assertEqual(len(mst), 2)
        es = {tuple(sorted((a, b))) for a, b in mst}
        self.assertEqual(es, {(0, 1), (1, 2)})

    def test_intracell_serpentine_is_simple_path_tree(self) -> None:
        sub = SubregionRect(0.0, 0.0, 10.0, 6.0)
        br = build_scan_branches_for_cell(sub, 0, strategy="horizontal", r=1.0)
        self.assertGreaterEqual(len(br), 2)
        poly = polyline_from_scan_branches_serpentine(br)
        n_v, n_e, ok = intracell_polyline_tree_stats(poly, tol=1e-3)
        self.assertTrue(ok, f"expected path tree n_v={n_v} n_e={n_e}")
        self.assertEqual(n_e, n_v - 1)

    def test_branch_edge_count_matches_branches(self) -> None:
        sub = SubregionRect(0.0, 0.0, 8.0, 4.0)
        br = build_scan_branches_for_cell(sub, 0, strategy="vertical", r=1.0)
        edges = build_intracell_branch_edges_for_serpentine(br)
        self.assertEqual(len(edges), len(br))


if __name__ == "__main__":
    unittest.main()
