from __future__ import annotations

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from paper1.map_generation import ObstacleRect
from paper1.obstacle_avoidance import (
    AvoidanceConfig,
    TransferCandidatePath,
    build_obstacle_query_cache,
    astar_path_in_inflated_free_space,
    TransferSearchPolicy,
    _limit_transfer_candidates,
    _point_polygon_distance,
    _path_respects_turn_radius,
    _string_pull,
    build_obstacle_avoiding_transfer,
    build_bezier_transfer_path,
    build_transfer_candidates,
    obstacle_to_polygon,
    path_collides_inflated,
    path_clearance_report,
    point_blocked,
    segment_collides_inflated,
)


class TestObstacleAvoidance(unittest.TestCase):
    def test_limit_transfer_candidates_handles_orbit_paths_with_different_lengths(self) -> None:
        cfg = AvoidanceConfig(candidate_budget=1, orbit_candidate_limit=2)
        normal = TransferCandidatePath(
            path=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float),
            source="direct_dubins",
        )
        orbit_a = TransferCandidatePath(
            path=np.array([[0.0, 0.0], [0.5, 0.2], [1.0, 0.4]], dtype=float),
            source="orbit_se2_hybrid",
            orbit_used=True,
            orbit_direction="cw",
            orbit_sweep_rad=float(np.pi / 2.0),
        )
        orbit_b = TransferCandidatePath(
            path=np.array([[0.0, 0.0], [0.25, 0.1], [0.5, 0.2], [0.75, 0.3], [1.0, 0.4]], dtype=float),
            source="orbit_astar_raw",
            orbit_used=True,
            orbit_direction="ccw",
            orbit_sweep_rad=float(np.pi / 3.0),
        )

        limited = _limit_transfer_candidates([normal, orbit_a, orbit_b], cfg)

        self.assertEqual(len(limited), 3)
        self.assertTrue(any(cand.source == "direct_dubins" for cand in limited))
        self.assertEqual(sum(1 for cand in limited if cand.source.startswith("orbit_")), 2)

    def test_astar_transfer_avoids_inflated_rectangle(self) -> None:
        obstacle = ObstacleRect(x_min=4.0, y_min=-1.0, x_max=6.0, y_max=1.0)
        cfg = AvoidanceConfig(inflation=0.5, grid_resolution=0.5, sample_ds=0.1, bounds_padding=1.0)
        path = build_obstacle_avoiding_transfer(
            np.array([0.0, 0.0], dtype=float),
            np.array([10.0, 0.0], dtype=float),
            obstacles=[obstacle],
            bounds=(0.0, 10.0, -3.0, 3.0),
            config=cfg,
            transfer_mode="euclidean",
            turn_radius=float("inf"),
        )
        self.assertGreater(path.shape[0], 2)
        self.assertGreater(float(np.max(np.abs(path[:, 1]))), 1.0)
        self.assertFalse(
            path_collides_inflated(
                path,
                [obstacle_to_polygon(obstacle)],
                inflation=cfg.inflation,
                sample_ds=cfg.sample_ds,
            )
        )

    def test_direct_transfer_kept_when_collision_free(self) -> None:
        obstacle = ObstacleRect(x_min=4.0, y_min=2.0, x_max=6.0, y_max=3.0)
        cfg = AvoidanceConfig(inflation=0.25, grid_resolution=0.5, sample_ds=0.1, bounds_padding=1.0)
        path = build_obstacle_avoiding_transfer(
            np.array([0.0, 0.0], dtype=float),
            np.array([10.0, 0.0], dtype=float),
            obstacles=[obstacle],
            bounds=(0.0, 10.0, -3.0, 3.0),
            config=cfg,
            transfer_mode="euclidean",
            turn_radius=float("inf"),
        )
        self.assertEqual(path.shape[0], 2)
        self.assertTrue(np.allclose(path[0], [0.0, 0.0]))
        self.assertTrue(np.allclose(path[-1], [10.0, 0.0]))

    def test_bezier_corner_rounding_respects_turn_radius(self) -> None:
        path = build_bezier_transfer_path(
            np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0]], dtype=float),
            sample_ds=0.1,
            turn_radius=1.0,
        )
        self.assertGreater(path.shape[0], 3)
        self.assertTrue(_path_respects_turn_radius(path, 1.0))

    def test_smoothed_astar_transfer_stays_in_bounds_and_respects_radius(self) -> None:
        obstacle = ObstacleRect(x_min=4.0, y_min=-0.5, x_max=6.0, y_max=0.5)
        cfg = AvoidanceConfig(inflation=0.25, grid_resolution=0.5, sample_ds=0.1, bounds_padding=1.0)
        bounds = (0.0, 10.0, -3.0, 3.0)
        path = build_obstacle_avoiding_transfer(
            np.array([0.0, 0.0], dtype=float),
            np.array([10.0, 0.0], dtype=float),
            obstacles=[obstacle],
            bounds=bounds,
            config=cfg,
            transfer_mode="dubins",
            turn_radius=0.5,
        )
        self.assertGreater(path.shape[0], 2)
        self.assertFalse(
            path_collides_inflated(
                path,
                [obstacle_to_polygon(obstacle)],
                inflation=cfg.inflation,
                sample_ds=cfg.sample_ds,
            )
        )
        self.assertGreaterEqual(float(np.min(path[:, 0])), bounds[0] - 1e-6)
        self.assertLessEqual(float(np.max(path[:, 0])), bounds[1] + 1e-6)
        self.assertGreaterEqual(float(np.min(path[:, 1])), bounds[2] - 1e-6)
        self.assertLessEqual(float(np.max(path[:, 1])), bounds[3] + 1e-6)
        self.assertTrue(_path_respects_turn_radius(path, 0.5))

    def test_collision_free_dubins_transfer_prefers_bezier_over_raw_straight(self) -> None:
        obstacle = ObstacleRect(x_min=4.0, y_min=2.0, x_max=6.0, y_max=3.0)
        cfg = AvoidanceConfig(inflation=0.25, grid_resolution=0.5, sample_ds=0.1, bounds_padding=1.0)
        path = build_obstacle_avoiding_transfer(
            np.array([0.0, 0.0], dtype=float),
            np.array([10.0, 0.0], dtype=float),
            obstacles=[obstacle],
            bounds=(0.0, 10.0, -3.0, 3.0),
            config=cfg,
            transfer_mode="dubins",
            turn_radius=0.4,
            start_heading=0.5 * np.pi,
            goal_heading=0.5 * np.pi,
        )
        self.assertGreater(path.shape[0], 2)
        self.assertTrue(_path_respects_turn_radius(path, 0.4))
        self.assertFalse(
            path_collides_inflated(
                path,
                [obstacle_to_polygon(obstacle)],
                inflation=cfg.inflation,
                sample_ds=cfg.sample_ds,
            )
        )

    def test_se2_hybrid_transfer_respects_headings_and_radius(self) -> None:
        obstacle = ObstacleRect(x_min=4.0, y_min=-0.5, x_max=6.0, y_max=0.5)
        cfg = AvoidanceConfig(
            inflation=0.25,
            grid_resolution=0.5,
            sample_ds=0.1,
            bounds_padding=1.0,
            heading_bins=32,
            primitive_step_m=0.5,
            max_expansions=4000,
            candidate_budget=2,
        )
        candidates = build_transfer_candidates(
            np.array([0.0, 0.0], dtype=float),
            np.array([10.0, 0.0], dtype=float),
            obstacles=[obstacle],
            bounds=(0.0, 10.0, -3.0, 3.0),
            config=cfg,
            transfer_mode="se2_hybrid",
            turn_radius=1.0,
            start_heading=0.5 * np.pi,
            goal_heading=0.5 * np.pi,
        )
        self.assertGreaterEqual(len(candidates), 1)
        self.assertTrue(
            {"se2_hybrid", "se2_astar_bezier"} & {cand.source for cand in candidates}
        )
        path = np.asarray(candidates[-1].path, dtype=float)
        self.assertGreater(path.shape[0], 2)
        self.assertTrue(_path_respects_turn_radius(path, 1.0))
        self.assertFalse(
            path_collides_inflated(
                path,
                [obstacle_to_polygon(obstacle)],
                inflation=cfg.inflation,
                sample_ds=cfg.sample_ds,
            )
        )

    def test_orbit_reorientation_candidates_include_metadata(self) -> None:
        cfg = AvoidanceConfig(
            inflation=0.0,
            grid_resolution=0.5,
            sample_ds=0.1,
            bounds_padding=1.0,
            heading_bins=24,
            primitive_step_m=0.5,
            max_expansions=2000,
            candidate_budget=2,
            orbit_reorientation_enabled=True,
            orbit_max_sweep_rad=11.0 * np.pi / 6.0,
            orbit_sweep_step_rad=np.pi / 6.0,
            orbit_candidate_limit=2,
        )
        candidates = build_transfer_candidates(
            np.array([0.0, 0.0], dtype=float),
            np.array([1.0, 0.0], dtype=float),
            obstacles=[],
            bounds=(-3.0, 3.0, -3.0, 3.0),
            config=cfg,
            transfer_mode="screen_guide",
            turn_radius=1.0,
            start_heading=0.0,
            goal_heading=0.5 * np.pi,
        )
        orbit = [cand for cand in candidates if cand.source.startswith("orbit_")]
        self.assertTrue(orbit)
        self.assertTrue(any(cand.source == "orbit_direct_dubins" for cand in orbit))
        for cand in orbit:
            self.assertTrue(cand.orbit_used)
            self.assertIn(cand.orbit_direction, {"cw", "ccw"})
            self.assertIsNotNone(cand.orbit_center)
            self.assertGreater(cand.orbit_sweep_rad, 0.0)
            self.assertIsNotNone(cand.orbit_prefix_end_index)
            self.assertGreater(int(cand.orbit_prefix_end_index), 0)

    def test_obstacle_can_reject_orbit_reorientation_candidates(self) -> None:
        obstacle = ObstacleRect(x_min=-0.2, y_min=-1.2, x_max=1.0, y_max=1.2)
        cfg = AvoidanceConfig(
            inflation=0.0,
            grid_resolution=0.5,
            sample_ds=0.1,
            bounds_padding=1.0,
            heading_bins=24,
            primitive_step_m=0.5,
            max_expansions=2000,
            candidate_budget=2,
            orbit_reorientation_enabled=True,
            orbit_max_sweep_rad=11.0 * np.pi / 6.0,
            orbit_sweep_step_rad=np.pi / 6.0,
            orbit_candidate_limit=2,
        )
        candidates = build_transfer_candidates(
            np.array([0.0, 0.0], dtype=float),
            np.array([1.0, 0.0], dtype=float),
            obstacles=[obstacle],
            bounds=(-3.0, 3.0, -3.0, 3.0),
            config=cfg,
            transfer_mode="screen_guide",
            turn_radius=1.0,
            start_heading=0.0,
            goal_heading=0.5 * np.pi,
        )
        self.assertFalse(any(cand.source.startswith("orbit_") for cand in candidates))

    def test_portal_se2_candidate_emerges_when_direct_and_full_se2_fail(self) -> None:
        obstacle = ObstacleRect(x_min=4.0, y_min=-1.0, x_max=6.0, y_max=4.0)
        cfg = AvoidanceConfig(
            inflation=0.25,
            grid_resolution=0.5,
            sample_ds=0.1,
            bounds_padding=1.0,
            heading_bins=24,
            primitive_step_m=0.5,
            max_expansions=2000,
            candidate_budget=3,
            portal_enabled=True,
            portal_candidate_limit=1,
            portal_endpoint_margin_m=1.0,
        )

        call_count = {"n": 0}

        def _fake_se2(start, goal, **_kwargs):
            call_count["n"] += 1
            p0 = np.asarray(start, dtype=float).reshape(2)
            p1 = np.asarray(goal, dtype=float).reshape(2)
            if call_count["n"] == 1:
                return np.zeros((0, 2), dtype=float)
            if float(p1[0]) < 7.0:
                return np.vstack([p0, np.array([4.5, -1.5], dtype=float), p1])
            return np.vstack([p0, np.array([8.0, -1.0], dtype=float), p1])

        with patch("paper1.obstacle_avoidance.se2_hybrid_path_in_inflated_free_space", side_effect=_fake_se2):
            candidates = build_transfer_candidates(
                np.array([0.0, 0.0], dtype=float),
                np.array([10.0, 0.0], dtype=float),
                obstacles=[obstacle],
                bounds=(0.0, 10.0, -3.0, 6.0),
                config=cfg,
                transfer_mode="se2_hybrid",
                turn_radius=1.0,
                start_heading=0.0,
                goal_heading=0.0,
            )

        portal = [cand for cand in candidates if cand.source == "portal_se2_hybrid"]
        self.assertTrue(portal)
        self.assertTrue(np.isfinite(portal[0].portal_clearance_m))
        self.assertEqual(portal[0].guide_generation_stage, "portal_bottleneck")
        self.assertIsNotNone(portal[0].portal_point)

    def test_path_clearance_report_distinguishes_raw_and_inflated_collisions(self) -> None:
        obstacle = ObstacleRect(x_min=4.0, y_min=-1.0, x_max=6.0, y_max=1.0)
        raw_hit = path_clearance_report(
            np.array([[0.0, 0.0], [10.0, 0.0]], dtype=float),
            [obstacle],
            inflation=0.5,
            sample_ds=0.1,
        )
        self.assertTrue(raw_hit.raw_collision)
        self.assertTrue(raw_hit.inflated_collision)
        self.assertAlmostEqual(raw_hit.min_raw_clearance_m, 0.0, places=7)

        inflated_only = path_clearance_report(
            np.array([[0.0, 1.2], [10.0, 1.2]], dtype=float),
            [obstacle],
            inflation=0.5,
            sample_ds=0.1,
        )
        self.assertFalse(inflated_only.raw_collision)
        self.assertTrue(inflated_only.inflated_collision)
        self.assertGreater(inflated_only.min_raw_clearance_m, 0.0)
        self.assertLess(inflated_only.min_inflated_clearance_m, 0.0)

        clear = path_clearance_report(
            np.array([[0.0, 2.0], [10.0, 2.0]], dtype=float),
            [obstacle],
            inflation=0.5,
            sample_ds=0.1,
        )
        self.assertFalse(clear.raw_collision)
        self.assertFalse(clear.inflated_collision)
        self.assertGreater(clear.min_raw_clearance_m, 0.0)
        self.assertGreater(clear.min_inflated_clearance_m, 0.0)

    def test_transfer_family_search_stops_after_early_feasible_candidate(self) -> None:
        cfg = AvoidanceConfig(
            inflation=0.0,
            grid_resolution=0.5,
            sample_ds=0.1,
            bounds_padding=1.0,
            family_early_stop=True,
        )
        policy = TransferSearchPolicy(
            family_order=("direct", "astar", "orbit"),
            early_stop=True,
            max_candidates_per_family=1,
            allow_astar=True,
            allow_orbit=True,
        )
        with patch(
            "paper1.obstacle_avoidance.astar_path_in_inflated_free_space",
            side_effect=AssertionError("A* should not run after an early direct hit"),
        ):
            with patch(
                "paper1.obstacle_avoidance._build_orbit_reorientation_candidates",
                side_effect=AssertionError("orbit should not run after an early direct hit"),
            ):
                candidates = build_transfer_candidates(
                    np.array([0.0, 0.0], dtype=float),
                    np.array([3.0, 0.0], dtype=float),
                    obstacles=[],
                    bounds=(-1.0, 4.0, -1.0, 1.0),
                    config=cfg,
                    transfer_mode="screen_guide",
                    turn_radius=1.0,
                    start_heading=0.0,
                    goal_heading=0.0,
                    search_policy=policy,
                )

        self.assertTrue(candidates)
        self.assertEqual(candidates[0].source, "direct_dubins")

    def test_orbit_policy_fallback_only_does_not_run_on_easy_edge(self) -> None:
        cfg = AvoidanceConfig(
            inflation=0.0,
            grid_resolution=0.5,
            sample_ds=0.1,
            bounds_padding=1.0,
            family_early_stop=True,
            orbit_reorientation_enabled=True,
        )
        policy = TransferSearchPolicy(
            family_order=("direct", "orbit"),
            early_stop=False,
            max_candidates_per_family=1,
            allow_astar=False,
            allow_orbit=True,
            orbit_requires_failure=True,
        )
        with patch(
            "paper1.obstacle_avoidance._build_orbit_reorientation_candidates",
            side_effect=AssertionError("fallback-only orbit should not run when direct already succeeded"),
        ):
            candidates = build_transfer_candidates(
                np.array([0.0, 0.0], dtype=float),
                np.array([2.0, 0.0], dtype=float),
                obstacles=[],
                bounds=(-1.0, 3.0, -1.0, 1.0),
                config=cfg,
                transfer_mode="screen_guide",
                turn_radius=1.0,
                start_heading=0.0,
                goal_heading=0.0,
                search_policy=policy,
                short_turn_hint=False,
            )

        self.assertTrue(candidates)
        self.assertTrue(all(not cand.source.startswith("orbit_") for cand in candidates))

    def test_obstacle_query_cache_matches_point_blocked(self) -> None:
        obstacle = ObstacleRect(x_min=4.0, y_min=-1.0, x_max=6.0, y_max=1.0)
        cfg = AvoidanceConfig(inflation=0.5, grid_resolution=0.5, sample_ds=0.1)
        polys = [obstacle_to_polygon(obstacle)]
        cache = build_obstacle_query_cache(polys, bounds=(0.0, 10.0, -3.0, 3.0), config=cfg)
        self.assertIsNotNone(cache)
        assert cache is not None
        for point in (
            np.array([5.0, 0.0], dtype=float),
            np.array([3.5, 0.0], dtype=float),
            np.array([0.0, 2.0], dtype=float),
        ):
            expected = point_blocked(point, polys, inflation=cfg.inflation)
            actual = point_blocked(point, polys, inflation=cfg.inflation, query_cache=cache)
            self.assertEqual(actual, expected)

    def test_los_cache_matches_segment_collision(self) -> None:
        obstacle = ObstacleRect(x_min=4.0, y_min=-1.0, x_max=6.0, y_max=1.0)
        cfg = AvoidanceConfig(inflation=0.5, grid_resolution=0.5, sample_ds=0.1)
        polys = [obstacle_to_polygon(obstacle)]
        cache = build_obstacle_query_cache(polys, bounds=(0.0, 10.0, -3.0, 3.0), config=cfg)
        self.assertIsNotNone(cache)
        assert cache is not None
        segments = [
            (np.array([0.0, 0.0], dtype=float), np.array([10.0, 0.0], dtype=float)),
            (np.array([0.0, 2.0], dtype=float), np.array([10.0, 2.0], dtype=float)),
            (np.array([0.0, 1.5], dtype=float), np.array([10.0, 1.5], dtype=float)),
        ]
        for a, b in segments:
            expected = segment_collides_inflated(a, b, polys, inflation=cfg.inflation, sample_ds=cfg.sample_ds)
            actual = segment_collides_inflated(
                a,
                b,
                polys,
                inflation=cfg.inflation,
                sample_ds=cfg.sample_ds,
                query_cache=cache,
            )
            self.assertEqual(actual, expected)

    def test_astar_query_cache_reduces_point_polygon_distance_calls(self) -> None:
        obstacle = ObstacleRect(x_min=4.0, y_min=-1.0, x_max=6.0, y_max=1.0)
        cfg = AvoidanceConfig(inflation=0.5, grid_resolution=0.5, sample_ds=0.1)
        polys = [obstacle_to_polygon(obstacle)]
        bounds = (0.0, 10.0, -3.0, 3.0)
        cache = build_obstacle_query_cache(polys, bounds=bounds, config=cfg)
        self.assertIsNotNone(cache)
        assert cache is not None

        with patch("paper1.obstacle_avoidance._point_polygon_distance", wraps=_point_polygon_distance) as plain_dist:
            plain = astar_path_in_inflated_free_space(
                np.array([0.0, 0.0], dtype=float),
                np.array([10.0, 0.0], dtype=float),
                obstacles=polys,
                bounds=bounds,
                config=replace(cfg, precomputed_occupancy_enabled=False, los_cache_enabled=False),
            )
        with patch("paper1.obstacle_avoidance._point_polygon_distance", wraps=_point_polygon_distance) as cached_dist:
            cached = astar_path_in_inflated_free_space(
                np.array([0.0, 0.0], dtype=float),
                np.array([10.0, 0.0], dtype=float),
                obstacles=polys,
                bounds=bounds,
                config=cfg,
                query_cache=cache,
            )

        self.assertGreaterEqual(plain.shape[0], 2)
        self.assertGreaterEqual(cached.shape[0], 2)
        self.assertLess(cached_dist.call_count, plain_dist.call_count)

    def test_string_pull_hits_los_cache_on_repeat(self) -> None:
        obstacle = ObstacleRect(x_min=4.0, y_min=-1.0, x_max=6.0, y_max=1.0)
        cfg = AvoidanceConfig(inflation=0.5, grid_resolution=0.5, sample_ds=0.1)
        polys = [obstacle_to_polygon(obstacle)]
        cache = build_obstacle_query_cache(polys, bounds=(0.0, 10.0, -3.0, 3.0), config=cfg)
        self.assertIsNotNone(cache)
        assert cache is not None
        pts = np.array([[0.0, 2.0], [3.0, 2.0], [7.0, 2.0], [10.0, 2.0]], dtype=float)
        first = _string_pull(pts, polys, cfg, query_cache=cache)
        hits_before = int(cache.los_cache_hits)
        second = _string_pull(pts, polys, cfg, query_cache=cache)
        self.assertTrue(np.allclose(first, second))
        self.assertGreater(int(cache.los_cache_hits), hits_before)


if __name__ == "__main__":
    unittest.main()
