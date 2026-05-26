from __future__ import annotations

import unittest

from paper1.cell_decomposition import decompose_region
from paper1.map_generation import generate_map_2d


def _on_grid(x: float, g: float, *, tol: float = 1e-5) -> bool:
    q = round(x / g)
    return abs(x - q * g) <= tol


class TestMapBoundarySnap(unittest.TestCase):
    def test_obstacles_snap_to_half_meter(self) -> None:
        g = 0.5
        m = generate_map_2d(
            region_size=10.0,
            num_obstacles=4,
            min_size=2.0,
            max_size=3.0,
            seed=7,
            boundary_snap_step=g,
        )
        self.assertEqual(m.region_size, 10.0)
        for o in m.obstacles:
            self.assertTrue(_on_grid(o.x_min, g), msg=f"x_min={o.x_min}")
            self.assertTrue(_on_grid(o.y_min, g), msg=f"y_min={o.y_min}")
            self.assertTrue(_on_grid(o.x_max, g), msg=f"x_max={o.x_max}")
            self.assertTrue(_on_grid(o.y_max, g), msg=f"y_max={o.y_max}")

    def test_subregions_snap_after_decompose(self) -> None:
        g = 0.5
        m = generate_map_2d(
            region_size=10.0,
            num_obstacles=3,
            min_size=2.0,
            max_size=3.0,
            seed=11,
            boundary_snap_step=g,
        )
        subs = decompose_region(map2d=m, r=1.0, k_uav=3, boundary_snap_step=g)
        self.assertGreater(len(subs), 0)
        for s in subs:
            self.assertTrue(_on_grid(s.x_min, g), msg=f"x_min={s.x_min}")
            self.assertTrue(_on_grid(s.y_min, g), msg=f"y_min={s.y_min}")
            self.assertTrue(_on_grid(s.x_max, g), msg=f"x_max={s.x_max}")
            self.assertTrue(_on_grid(s.y_max, g), msg=f"y_max={s.y_max}")


if __name__ == "__main__":
    unittest.main()
