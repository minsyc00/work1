from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from paper1.map_generation import Map2D, ObstaclePolygon, ObstacleRect, load_map_2d_from_json
from paper1.polygon_convex_decomposition import (
    decompose_polygon_vertex_edge,
    decompose_region_convex_bisect,
)


def _is_convex(vertices: np.ndarray, *, tol: float = 1e-9) -> bool:
    pts = np.asarray(vertices, dtype=float).reshape(-1, 2)
    signs = []
    for i in range(pts.shape[0]):
        a = pts[i]
        b = pts[(i + 1) % pts.shape[0]]
        c = pts[(i + 2) % pts.shape[0]]
        cross = float((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
        if abs(cross) > tol:
            signs.append(np.sign(cross))
    return bool(signs) and (all(s >= 0.0 for s in signs) or all(s <= 0.0 for s in signs))


class TestPolygonConvexDecomposition(unittest.TestCase):
    def test_load_map_json_accepts_polygon_obstacles(self) -> None:
        payload = {
            "region_size": 20.0,
            "obstacles": [
                {
                    "vertices": [
                        [4.0, 4.0],
                        [8.0, 4.0],
                        [8.0, 6.0],
                        [6.0, 6.0],
                        [6.0, 10.0],
                        [4.0, 10.0],
                    ]
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "poly_map.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            map2d = load_map_2d_from_json(str(path))
        self.assertEqual(map2d.region_size, 20.0)
        self.assertEqual(len(map2d.obstacles), 1)
        self.assertIsInstance(map2d.obstacles[0], ObstaclePolygon)
        self.assertEqual(np.asarray(map2d.obstacles[0].vertices, dtype=float).shape, (6, 2))

    def test_vertex_edge_decomposes_l_shape_by_min_span(self) -> None:
        l_shape = np.array(
            [
                [0.0, 0.0],
                [4.0, 0.0],
                [4.0, 1.0],
                [1.0, 1.0],
                [1.0, 4.0],
                [0.0, 4.0],
            ],
            dtype=float,
        )
        cells = decompose_polygon_vertex_edge(l_shape)
        self.assertEqual(len(cells), 2)
        self.assertAlmostEqual(sum(c.area for c in cells), 7.0, places=7)
        self.assertTrue(all(_is_convex(c.vertices) for c in cells))
        self.assertTrue(all(c.source_tag == "paper2_vertex_edge" for c in cells))

    def test_region_decomposition_uses_exact_obstacle_arrangement(self) -> None:
        map2d = Map2D(
            region_size=10.0,
            obstacles=[ObstacleRect(x_min=3.0, y_min=3.0, x_max=7.0, y_max=7.0)],
        )
        result = decompose_region_convex_bisect(map2d=map2d, r=1.0, k_uav=3)
        self.assertEqual(result.source_mode, "paper2_vertex_edge_bisect")
        self.assertEqual(len(result.cells), 4)
        self.assertAlmostEqual(sum(c.area for c in result.cells), 84.0, places=7)
        self.assertTrue(all(_is_convex(c.vertices) for c in result.cells))

        for cell in result.cells:
            ctr = cell.centroid
            in_obstacle = 3.0 < float(ctr[0]) < 7.0 and 3.0 < float(ctr[1]) < 7.0
            self.assertFalse(in_obstacle)

    def test_region_decomposition_supports_orthogonal_polygon_obstacle(self) -> None:
        obstacle = ObstaclePolygon(
            vertices=np.array(
                [
                    [3.0, 2.0],
                    [7.0, 2.0],
                    [7.0, 4.0],
                    [5.0, 4.0],
                    [5.0, 8.0],
                    [3.0, 8.0],
                ],
                dtype=float,
            )
        )
        map2d = Map2D(region_size=10.0, obstacles=[obstacle])
        result = decompose_region_convex_bisect(map2d=map2d, r=1.0, k_uav=3)
        self.assertEqual(result.source_mode, "paper2_vertex_edge_bisect")
        self.assertGreaterEqual(len(result.cells), 4)
        self.assertTrue(all(_is_convex(c.vertices) for c in result.cells))
        for cell in result.cells:
            ctr = np.asarray(cell.centroid, dtype=float)
            in_blocked = (
                3.0 < float(ctr[0]) < 5.0 and 2.0 < float(ctr[1]) < 8.0
            ) or (
                5.0 < float(ctr[0]) < 7.0 and 2.0 < float(ctr[1]) < 4.0
            )
            self.assertFalse(in_blocked)


if __name__ == "__main__":
    unittest.main()
