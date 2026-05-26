from __future__ import annotations

import math
import unittest

import numpy as np

from paper1.cell_decomposition import SubregionRect
from paper1.node_weight_paper1 import omega_and_strategy_eq3
from paper1.paper1_alg3 import (
    build_scan_branches_for_cell,
    build_scan_branches_for_cell_unified_axis,
    polyline_from_scan_branches_serpentine,
)
from paper1.trajectory_generation import subregion_lawnmower_path


class TestPaper1Eq3AndBranches(unittest.TestCase):
    def test_omega_eq3_finite(self) -> None:
        w, s = omega_and_strategy_eq3(6.0, 4.0, r=1.0, alpha_v=1.0, alpha_w=0.5)
        self.assertTrue(math.isfinite(w))
        self.assertIn(s, ("horizontal", "vertical"))

    def test_branch_polyline_matches_lawnmower(self) -> None:
        sub = SubregionRect(0.0, 0.0, 6.0, 4.0)
        r = 1.0
        step_f = 2.0
        for strat in ("horizontal", "vertical"):
            with self.subTest(strategy=strat):
                br = build_scan_branches_for_cell(
                    sub, 0, strategy=strat, r=r, grid_step_factor=step_f
                )
                self.assertGreaterEqual(len(br), 1)
                pb = polyline_from_scan_branches_serpentine(br)
                pl = subregion_lawnmower_path(
                    sub, strategy=strat, r=r, grid_step_factor=step_f
                )
                self.assertEqual(pb.shape, pl.shape)
                self.assertTrue(np.allclose(pb, pl, atol=1e-9))

    def test_strip_spacing_2r(self) -> None:
        sub = SubregionRect(0.0, 0.0, 10.0, 2.0)
        r = 1.0
        br_h = build_scan_branches_for_cell(sub, 0, strategy="horizontal", r=r)
        ys = sorted({float(b.a[1]) for b in br_h if b.horizontal})
        if len(ys) >= 2:
            diffs = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
            self.assertTrue(all(abs(d - 2.0 * r) < 1e-6 for d in diffs))

    def test_unified_axis_same_y_grid_across_stacked_cells(self) -> None:
        """Same UAV: horizontal strips share one world y-grid (paper-style equispacing)."""
        r = 1.0
        step = 2.0 * r
        low = SubregionRect(0.0, 0.0, 5.0, 4.0)
        high = SubregionRect(0.0, 4.0, 5.0, 8.0)
        b0 = build_scan_branches_for_cell_unified_axis(low, 0, horizontal_strips=True, r=r)
        b1 = build_scan_branches_for_cell_unified_axis(high, 1, horizontal_strips=True, r=r)
        y0 = sorted({float(br.a[1]) for br in b0})
        y1 = sorted({float(br.a[1]) for br in b1})
        merged = sorted(set(y0 + y1))
        if len(merged) >= 2:
            for i in range(len(merged) - 1):
                self.assertLess(abs((merged[i + 1] - merged[i]) - step), 1e-5, merged)


if __name__ == "__main__":
    unittest.main()
