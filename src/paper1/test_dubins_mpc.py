from __future__ import annotations

import unittest

import numpy as np

from paper1.dubins_smoothing import (
    DubinsSmoothingConfig,
    build_curvature_limited_connector,
    smooth_closed_polyline_dubins,
)
from paper1.mpc_tracking import simulate_tracking_mpc
from paper1.tracking6dof import evaluate_open_transfer_path, simulate_tracking
from paper1.trajectory_generation import Trajectory2D


class TestDubinsMpc(unittest.TestCase):
    def test_dubins_smoothing_keeps_closed_loop(self) -> None:
        pts = np.array(
            [
                [0.0, 0.0],
                [10.0, 0.0],
                [10.0, 10.0],
                [0.0, 10.0],
                [0.0, 0.0],
            ],
            dtype=float,
        )
        sm = smooth_closed_polyline_dubins(pts, DubinsSmoothingConfig(r_min=1.0, sample_ds=0.25))
        self.assertGreater(sm.shape[0], pts.shape[0])
        self.assertLess(np.linalg.norm(sm[-1] - sm[0]), 1e-6)
        self.assertTrue(np.all(np.isfinite(sm)))

    def test_mpc_tracking_outputs_finite_states(self) -> None:
        pts = np.array(
            [
                [0.0, 0.0],
                [8.0, 0.0],
                [8.0, 6.0],
                [0.0, 6.0],
                [0.0, 0.0],
            ],
            dtype=float,
        )
        tr = Trajectory2D(points=pts, turn_count_alg3=0, traj_version="test")
        res = simulate_tracking_mpc(
            tr,
            r=1.0,
            u_des=1.0,
            yaw_rate_limit=0.5,
            dt=0.05,
            disturbance_std=0.0,
        )
        self.assertGreater(res.ts.shape[0], 10)
        self.assertTrue(np.all(np.isfinite(res.xs)))
        self.assertLessEqual(float(np.max(np.abs(res.xs[:, 11]))), 0.5 + 1e-9)

    def test_los_tracking_reaches_goal(self) -> None:
        pts = np.array(
            [
                [0.0, 0.0],
                [10.0, 0.0],
                [10.0, 8.0],
                [0.0, 8.0],
                [0.0, 0.0],
            ],
            dtype=float,
        )
        tr = Trajectory2D(points=pts, turn_count_alg3=0, traj_version="test")
        res = simulate_tracking(
            tr,
            r=1.0,
            u_des=1.0,
            yaw_rate_limit=0.5,
            dt=0.05,
            disturbance_std=0.0,
        )
        self.assertTrue(res.reached_goal)
        self.assertLessEqual(res.terminal_position_error_m, 1.0)
        self.assertLessEqual(res.terminal_heading_error_rad, np.deg2rad(25.0))

    def test_connector_avoids_large_detour_when_headings_conflict(self) -> None:
        start = np.array([25.0, 24.0], dtype=float)
        goal = np.array([26.0, 16.0], dtype=float)
        pts = build_curvature_limited_connector(
            start,
            goal,
            r_min=0.4,
            sample_ds=0.25,
            start_heading=np.pi,
            goal_heading=-0.5 * np.pi,
        )
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        length = float(np.sum(seg))
        direct = float(np.linalg.norm(goal - start))
        self.assertTrue(np.allclose(pts[0], start))
        self.assertTrue(np.allclose(pts[-1], goal))
        self.assertLessEqual(length, 1.75 * direct)
        self.assertTrue(np.all(np.isfinite(pts)))

    def test_connector_prefers_smooth_heading_respecting_path(self) -> None:
        start = np.array([0.0, 0.0], dtype=float)
        goal = np.array([10.0, 0.0], dtype=float)
        pts = build_curvature_limited_connector(
            start,
            goal,
            r_min=0.4,
            sample_ds=0.1,
            start_heading=0.5 * np.pi,
            goal_heading=0.5 * np.pi,
        )
        start_heading = float(np.arctan2(*(pts[1] - pts[0])[::-1]))
        goal_heading = float(np.arctan2(*(pts[-1] - pts[-2])[::-1]))
        self.assertGreater(pts.shape[0], 2)
        self.assertLess(abs((start_heading - 0.5 * np.pi + np.pi) % (2.0 * np.pi) - np.pi), np.deg2rad(5.0))
        self.assertLess(abs((goal_heading - 0.5 * np.pi + np.pi) % (2.0 * np.pi) - np.pi), np.deg2rad(5.0))
        self.assertTrue(np.all(np.isfinite(pts)))

    def test_open_transfer_validation_rejects_heading_flip_in_place(self) -> None:
        pts = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=float)
        res = evaluate_open_transfer_path(
            pts,
            r=1.0,
            u_des=1.0,
            yaw_rate_limit=0.5,
            start_heading=0.0,
            goal_heading=np.pi,
        )
        self.assertFalse(res.feasible)
        self.assertFalse(res.reached_goal)
        self.assertGreater(res.terminal_heading_error_rad, np.deg2rad(90.0))


if __name__ == "__main__":
    unittest.main()

