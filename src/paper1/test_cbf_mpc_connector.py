from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

import paper1.cbf_mpc_connector as cbf_mod
from paper1.cbf_mpc_connector import CBFMPCConfig, build_cbf_mpc_guided_connector, cp
from paper1.map_generation import ObstacleRect
from paper1.obstacle_avoidance import path_clearance_report


@unittest.skipIf(cp is None, "cvxpy is not available")
class TestCBFMPCConnector(unittest.TestCase):
    def test_guided_connector_avoids_inflated_rectangle(self) -> None:
        obstacle = ObstacleRect(x_min=4.0, y_min=-1.0, x_max=6.0, y_max=1.0)
        guide = np.array(
            [
                [0.0, 0.0],
                [3.0, 0.0],
                [3.0, 2.0],
                [7.0, 2.0],
                [7.0, 0.0],
                [10.0, 0.0],
            ],
            dtype=float,
        )
        result = build_cbf_mpc_guided_connector(
            np.array([0.0, 0.0], dtype=float),
            np.array([10.0, 0.0], dtype=float),
            guide_path=guide,
            guide_source="se2_hybrid",
            obstacles=[obstacle],
            bounds=(-1.0, 11.0, -3.0, 3.0),
            inflation=0.5,
            start_heading=0.0,
            goal_heading=0.0,
            config=CBFMPCConfig(
                horizon=12,
                dt=0.25,
                u_des=1.0,
                yaw_rate_limit=0.5,
                a_max=0.5,
                turn_radius_min=2.0,
                guide_resample_ds=0.4,
                max_linearization_iters=2,
            ),
        )
        self.assertTrue(result.feasible, msg=result.solver_status)
        self.assertEqual(result.final_source, "cbf_mpc_guided")
        self.assertGreater(result.path.shape[0], 4)
        report = path_clearance_report(
            result.path,
            [obstacle],
            inflation=0.5,
            sample_ds=0.1,
        )
        self.assertFalse(report.inflated_collision)
        self.assertLessEqual(float(np.linalg.norm(result.path[-1] - np.array([10.0, 0.0]))), 0.75)

    def test_short_turn_raw_guide_is_not_allowed_to_passthrough(self) -> None:
        guide = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]], dtype=float)
        fake_qp = cbf_mod._QPSolveResult(
            feasible=False,
            states=np.zeros((4, 2), dtype=float),
            controls=np.zeros((2, 1), dtype=float),
            solver_status="infeasible",
            solve_time_s=0.01,
            max_slack=float("inf"),
        )
        with patch("paper1.cbf_mpc_connector._solve_guided_mpc_step", return_value=(fake_qp, 1)):
            result = build_cbf_mpc_guided_connector(
                np.array([0.0, 0.0], dtype=float),
                np.array([1.0, 0.0], dtype=float),
                guide_path=guide,
                guide_source="astar_raw",
                obstacles=[],
                bounds=(-1.0, 2.0, -1.0, 1.0),
                inflation=0.0,
                start_heading=0.0,
                goal_heading=-np.pi / 2.0,
                config=CBFMPCConfig(
                    horizon=6,
                    dt=0.25,
                    u_des=1.0,
                    yaw_rate_limit=1.0,
                    a_max=0.5,
                    turn_radius_min=1.0,
                    guide_resample_ds=0.5,
                    max_linearization_iters=1,
                    short_turn_length_factor=2.0,
                    short_turn_heading_threshold_rad=0.75,
                ),
            )
        self.assertFalse(result.feasible)
        self.assertIn("short_turn_blocked", result.solver_status)


if __name__ == "__main__":
    unittest.main()
