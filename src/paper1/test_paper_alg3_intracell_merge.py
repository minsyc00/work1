from __future__ import annotations

import random
import unittest

import numpy as np

from paper1.algorithm3_tree import intracell_polyline_tree_stats
from paper1.cell_decomposition import SubregionRect
from paper1.paper_alg3_intracell_merge import polyline_from_scan_branches_algorithm3
from paper1.paper1_alg3 import build_scan_branches_for_cell, polyline_from_scan_branches_serpentine


class TestPaperAlg3IntracellMerge(unittest.TestCase):
    def test_matches_serpentine_on_rectangular_cell(self) -> None:
        """Equispaced parallel strips: greedy min-turn merge equals boustrophedon."""
        sub = SubregionRect(0.0, 0.0, 6.0, 4.0)
        r = 1.0
        step_f = 2.0
        for strat in ("horizontal", "vertical"):
            with self.subTest(strategy=strat):
                br = build_scan_branches_for_cell(
                    sub, 0, strategy=strat, r=r, grid_step_factor=step_f
                )
                serp = polyline_from_scan_branches_serpentine(br)
                alg3 = polyline_from_scan_branches_algorithm3(br)
                self.assertEqual(serp.shape, alg3.shape)
                self.assertTrue(np.allclose(serp, alg3, atol=1e-9))

    def test_intracell_is_simple_path_tree(self) -> None:
        sub = SubregionRect(0.0, 0.0, 10.0, 6.0)
        br = build_scan_branches_for_cell(
            sub, 0, strategy="horizontal", r=1.0, grid_step_factor=2.0
        )
        poly = polyline_from_scan_branches_algorithm3(br)
        n_v, n_e, ok = intracell_polyline_tree_stats(poly, tol=1e-3)
        self.assertTrue(ok, msg=f"expected path-tree open polyline n_v={n_v} n_e={n_e}")

    def test_spatial_graph_recover_same_polyline_after_shuffle(self) -> None:
        """Geometric sort + step check: shuffled branch list yields same merge as sorted."""
        sub = SubregionRect(0.0, 0.0, 10.0, 6.0)
        r = 1.0
        gsf = 2.0
        br = build_scan_branches_for_cell(sub, 0, strategy="horizontal", r=r, grid_step_factor=gsf)
        rng = random.Random(42)
        idx = list(range(len(br)))
        rng.shuffle(idx)
        br_shuf = [br[i] for i in idx]
        p0 = polyline_from_scan_branches_algorithm3(
            br, tol=1e-7, cell=sub, r=r, grid_step_factor=gsf
        )
        p1 = polyline_from_scan_branches_algorithm3(
            br_shuf, tol=1e-7, cell=sub, r=r, grid_step_factor=gsf
        )
        self.assertEqual(p0.shape, p1.shape)
        self.assertTrue(np.allclose(p0, p1, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
