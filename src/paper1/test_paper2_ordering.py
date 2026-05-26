from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from paper1.fusion_config import FusionPlanConfig, USVSurveyConfig
from paper1.map_generation import generate_map_2d
from paper1.obstacle_avoidance import AvoidanceConfig, TransferCandidatePath, build_transfer_candidates, compute_bounds_from_points
from paper1.paper2_ordering import MacroVisitOrder, build_initial_macro_order_nearest_neighbor, improve_order_two_opt_macro
from paper1.paper2_candidate_patterns import CandidatePattern, HandoffState, generate_candidate_patterns_mvp
from paper1.paper2_mvp_planner import (
    _PlannerCaches,
    _TransferSelection,
    _assemble_tour_dp,
    _avoidance_config,
    _build_transfer_plan_for_patterns,
    _corridor_trim_distance,
    _edge_transfer_for_index,
    _evaluate_edge_subset,
    _joint_local_repair,
    _local_candidate_shortlist,
    _repair_patterns_with_dynamic_validation,
    _select_pattern_transition,
    _select_transfer,
    _single_side_repair,
    _solve_pattern_dp,
    _try_dynamic_pattern_dp,
    optimize_partition_paths_mvp,
)
from paper1.partitioning import PartitionResult
from paper1.polygon_convex_decomposition import decompose_region_convex_bisect
from paper1.polygon_cells import ConvexCell
from paper1.tracking6dof import TransferValidationResult
from paper1.cbf_mpc_connector import CBFMPCConnectorResult


def _square_cell(cell_id: int, center: tuple[float, float]) -> ConvexCell:
    x, y = center
    pts = np.array(
        [
            [x - 0.25, y - 0.25],
            [x + 0.25, y - 0.25],
            [x + 0.25, y + 0.25],
            [x - 0.25, y + 0.25],
        ],
        dtype=float,
    )
    return ConvexCell.from_vertices(cell_id, pts)


def _macro_path_length(order_ids: list[int], cells: list[ConvexCell]) -> float:
    by_id = {int(c.id): np.asarray(c.centroid, dtype=float) for c in cells}
    total = 0.0
    prev = None
    for cid in order_ids:
        cur = by_id[int(cid)]
        if prev is not None:
            total += float(np.linalg.norm(cur - prev))
        prev = cur
    return total


class TestPaper2Ordering(unittest.TestCase):
    def test_nearest_neighbor_returns_permutation(self) -> None:
        cells = [
            _square_cell(10, (4.0, 0.0)),
            _square_cell(11, (0.0, 0.0)),
            _square_cell(12, (2.0, 0.0)),
            _square_cell(13, (1.0, 0.0)),
            _square_cell(14, (3.0, 0.0)),
        ]
        order = build_initial_macro_order_nearest_neighbor(cells)
        self.assertEqual(sorted(order.cell_ids), [10, 11, 12, 13, 14])
        self.assertEqual(order.seed_method, "nearest_neighbor")
        self.assertLessEqual(order.cost_estimate, 4.0 + 1e-9)

    def test_macro_two_opt_preserves_permutation(self) -> None:
        cells = [
            _square_cell(10, (0.0, 0.0)),
            _square_cell(11, (1.0, 0.0)),
            _square_cell(12, (2.0, 0.0)),
            _square_cell(13, (3.0, 0.0)),
            _square_cell(14, (4.0, 0.0)),
        ]
        order = MacroVisitOrder(cell_ids=[10, 13, 11, 14, 12], cost_estimate=0.0, seed_method="nearest_neighbor")
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=0.2, window_length_l=0.1)
        fusion_cfg = FusionPlanConfig(transfer_mode="euclidean", obstacle_avoidance=False, strict_intracell_turns=False)
        improved = improve_order_two_opt_macro(order, cells, survey_cfg=survey_cfg, fusion_cfg=fusion_cfg)
        self.assertEqual(sorted(improved.cell_ids), [10, 11, 12, 13, 14])
        self.assertEqual(improved.seed_method, "nearest_neighbor+macro2opt")

    def test_macro_two_opt_does_not_increase_cost(self) -> None:
        cells = [
            _square_cell(10, (0.0, 0.0)),
            _square_cell(11, (2.0, 0.0)),
            _square_cell(12, (4.0, 0.0)),
            _square_cell(13, (6.0, 0.0)),
            _square_cell(14, (8.0, 0.0)),
        ]
        order = MacroVisitOrder(cell_ids=[10, 14, 11, 13, 12], cost_estimate=0.0, seed_method="nearest_neighbor")
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(transfer_mode="euclidean", obstacle_avoidance=False, strict_intracell_turns=False)
        initial_cost = _macro_path_length(order.cell_ids, cells)
        improved = improve_order_two_opt_macro(order, cells, survey_cfg=survey_cfg, fusion_cfg=fusion_cfg)
        self.assertLessEqual(improved.cost_estimate, initial_cost + 1e-9)
        self.assertLessEqual(improved.cost_estimate, 12.0 + 1e-9)

    def test_macro_two_opt_reuses_obstacle_query_cache(self) -> None:
        cells = [
            _square_cell(10, (0.0, 0.0)),
            _square_cell(11, (2.0, 0.0)),
            _square_cell(12, (4.0, 0.0)),
            _square_cell(13, (6.0, 0.0)),
        ]
        order = MacroVisitOrder(cell_ids=[10, 12, 11, 13], cost_estimate=0.0, seed_method="nearest_neighbor")
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=0.5, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(transfer_mode="se2_hybrid", obstacle_avoidance=True, strict_intracell_turns=False)
        bounds = (-1.0, 7.0, -1.0, 1.0)
        cache_sentinel = object()
        seen_caches: list[object] = []

        def _fake_segment_collides(*args, **kwargs):
            seen_caches.append(kwargs.get("query_cache"))
            return False

        with patch("paper1.paper2_ordering.build_obstacle_query_cache", return_value=cache_sentinel) as cache_mock:
            with patch("paper1.paper2_ordering.segment_collides_inflated", side_effect=_fake_segment_collides):
                improved = improve_order_two_opt_macro(
                    order,
                    cells,
                    survey_cfg=survey_cfg,
                    fusion_cfg=fusion_cfg,
                    obstacles=[np.array([[1.0, -0.5], [1.5, -0.5], [1.5, 0.5], [1.0, 0.5]], dtype=float)],
                    avoidance_config=AvoidanceConfig(),
                    planning_bounds=bounds,
                )

        self.assertEqual(sorted(improved.cell_ids), [10, 11, 12, 13])
        self.assertGreaterEqual(len(seen_caches), 1)
        self.assertTrue(all(cache is cache_sentinel for cache in seen_caches))
        cache_mock.assert_called_once()

    def test_macro_two_opt_uses_surrogate_cost_without_real_transfer_search(self) -> None:
        cells = [
            _square_cell(10, (0.0, 0.0)),
            _square_cell(11, (2.0, 0.0)),
            _square_cell(12, (4.0, 0.0)),
            _square_cell(13, (6.0, 0.0)),
        ]
        order = MacroVisitOrder(cell_ids=[10, 12, 11, 13], cost_estimate=0.0, seed_method="nearest_neighbor")
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=0.5, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(transfer_mode="cbf_mpc_guided", obstacle_avoidance=False, strict_intracell_turns=False)

        with patch(
            "paper1.paper2_ordering.build_transfer_candidates",
            side_effect=AssertionError("macro ordering should not call real transfer search"),
            create=True,
        ):
            improved = improve_order_two_opt_macro(
                order,
                cells,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
            )

        self.assertEqual(sorted(improved.cell_ids), [10, 11, 12, 13])

    def test_mvp_planner_uses_lightweight_ordering(self) -> None:
        cells = [
            ConvexCell.from_vertices(10, np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]], dtype=float)),
            ConvexCell.from_vertices(11, np.array([[3.0, 0.0], [5.0, 0.0], [5.0, 2.0], [3.0, 2.0]], dtype=float)),
            ConvexCell.from_vertices(12, np.array([[6.0, 0.0], [8.0, 0.0], [8.0, 2.0], [6.0, 2.0]], dtype=float)),
        ]
        partition = PartitionResult(
            phi=np.array([0, 0, 0], dtype=int),
            tree_edges=[[(10, 11), (11, 12)]],
            node_sets=[{10, 11, 12}],
            subgraph_weights=np.array([3.0], dtype=float),
        )
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=0.5, window_length_l=0.5)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="euclidean",
            obstacle_avoidance=False,
            strict_intracell_turns=False,
            transfer_dynamic_validation=False,
        )
        plans = optimize_partition_paths_mvp(cells, partition, survey_cfg, fusion_cfg)
        self.assertEqual(len(plans), 1)
        self.assertGreater(plans[0].trajectory.points.shape[0], 0)
        self.assertEqual(plans[0].solution.metadata["planner_mode"], "paper2_mvp")
        self.assertIn(plans[0].solution.metadata["seed_method"], {"nearest_neighbor", "nearest_neighbor+macro2opt"})

    def test_pattern_dp_can_beat_local_greedy_pattern_choice(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=0.5, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(transfer_mode="se2_hybrid", obstacle_avoidance=False)
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={})

        def _pattern(cell_id: int, pattern_id: int, entry_x: float, exit_x: float, coverage_cost: float = 0.0) -> CandidatePattern:
            path = np.array([[entry_x, 0.0], [exit_x, 0.0]], dtype=float)
            return CandidatePattern(
                cell_id=cell_id,
                pattern_id=pattern_id,
                scan_heading=0.0,
                entry_point=np.array([entry_x, 0.0], dtype=float),
                exit_point=np.array([exit_x, 0.0], dtype=float),
                entry_heading=0.0,
                exit_heading=0.0,
                coverage_path=path,
                coverage_cost=coverage_cost,
                turn_count=0,
            )

        pattern_lists = [
            [_pattern(10, 0, 10.0, 10.0, 0.0), _pattern(10, 1, 11.0, 11.0, 5.0)],
            [_pattern(11, 0, 20.0, 30.0, 0.0), _pattern(11, 1, 21.0, 31.0, 0.0)],
            [_pattern(12, 0, 40.0, 40.0, 0.0), _pattern(12, 1, 41.0, 41.0, 0.0)],
        ]

        edge_costs = {
            (10, 20): 1.0,
            (10, 21): 2.0,
            (11, 20): 2.0,
            (11, 21): 1.0,
            (30, 40): 100.0,
            (30, 41): 100.0,
            (31, 40): 1.0,
            (31, 41): 1.0,
        }

        def _fake_select_transfer(prev_point, prev_heading, next_point, next_heading, **_kwargs):
            if prev_point is None:
                validation = TransferValidationResult(
                    feasible=True,
                    path_length_m=0.0,
                    completion_time_s=0.0,
                    reached_goal=True,
                    terminal_position_error_m=0.0,
                    terminal_heading_error_rad=0.0,
                )
                return _TransferSelection(
                    feasible=True,
                    path=np.zeros((0, 2), dtype=float),
                    geom_length_m=0.0,
                    validation=validation,
                    source="none",
                )
            src = int(round(float(np.asarray(prev_point, dtype=float)[0])))
            dst = int(round(float(np.asarray(next_point, dtype=float)[0])))
            cost = edge_costs[(src, dst)]
            validation = TransferValidationResult(
                feasible=True,
                path_length_m=cost,
                completion_time_s=cost,
                reached_goal=True,
                terminal_position_error_m=0.0,
                terminal_heading_error_rad=0.0,
            )
            return _TransferSelection(
                feasible=True,
                path=np.array([[float(src), 0.0], [float(dst), 0.0]], dtype=float),
                geom_length_m=cost,
                validation=validation,
                source="mock",
            )

        with patch("paper1.paper2_mvp_planner._select_transfer", side_effect=_fake_select_transfer):
            result = _solve_pattern_dp(
                pattern_lists,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=None,
                start_heading=None,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=None,
                dynamic_validation_enabled=False,
            )

        self.assertEqual([p.pattern_id for p in result.patterns], [0, 1, 0])
        self.assertLess(result.transfer_cost, 5.0)

    def test_dynamic_pattern_dp_prefers_dynamically_feasible_chain(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=0.5, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(transfer_mode="se2_hybrid", obstacle_avoidance=False, planner_speed_mode="strict_full")
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={})

        def _pattern(cell_id: int, pattern_id: int, entry_x: float, exit_x: float, coverage_cost: float = 0.0) -> CandidatePattern:
            path = np.array([[entry_x, 0.0], [exit_x, 0.0]], dtype=float)
            return CandidatePattern(
                cell_id=cell_id,
                pattern_id=pattern_id,
                scan_heading=0.0,
                entry_point=np.array([entry_x, 0.0], dtype=float),
                exit_point=np.array([exit_x, 0.0], dtype=float),
                entry_heading=0.0,
                exit_heading=0.0,
                coverage_path=path,
                coverage_cost=coverage_cost,
                turn_count=0,
            )

        pattern_lists = [
            [_pattern(10, 0, 10.0, 10.0, 0.0), _pattern(10, 1, 11.0, 11.0, 1.0)],
            [_pattern(11, 0, 20.0, 30.0, 0.0), _pattern(11, 1, 21.0, 31.0, 0.0)],
            [_pattern(12, 0, 40.0, 40.0, 0.0), _pattern(12, 1, 41.0, 41.0, 1.0)],
        ]
        reference_patterns = [patterns[0] for patterns in pattern_lists]

        geometry_costs = {
            (10, 20): 1.0,
            (10, 21): 2.0,
            (11, 20): 2.0,
            (11, 21): 1.0,
            (30, 40): 1.0,
            (30, 41): 2.0,
            (31, 40): 2.0,
            (31, 41): 1.0,
        }
        dynamic_feasible_edges = {(10, 21), (31, 40)}

        def _fake_select_transfer(prev_point, prev_heading, next_point, next_heading, **kwargs):
            if prev_point is None:
                validation = TransferValidationResult(
                    feasible=True,
                    path_length_m=0.0,
                    completion_time_s=0.0,
                    reached_goal=True,
                    terminal_position_error_m=0.0,
                    terminal_heading_error_rad=0.0,
                )
                return _TransferSelection(
                    feasible=True,
                    path=np.zeros((0, 2), dtype=float),
                    geom_length_m=0.0,
                    validation=validation,
                    source="none",
                )
            src = int(round(float(np.asarray(prev_point, dtype=float)[0])))
            dst = int(round(float(np.asarray(next_point, dtype=float)[0])))
            dynamic_enabled = bool(kwargs["dynamic_validation_enabled"])
            feasible = (src, dst) in dynamic_feasible_edges if dynamic_enabled else True
            cost = geometry_costs.get((src, dst), 50.0)
            validation = TransferValidationResult(
                feasible=feasible,
                path_length_m=cost,
                completion_time_s=cost,
                reached_goal=feasible,
                terminal_position_error_m=0.0 if feasible else float("inf"),
                terminal_heading_error_rad=0.0 if feasible else float("inf"),
            )
            return _TransferSelection(
                feasible=feasible,
                path=np.array([[float(src), 0.0], [float(dst), 0.0]], dtype=float),
                geom_length_m=cost,
                validation=validation,
                source="mock",
            )

        with patch("paper1.paper2_mvp_planner._select_transfer", side_effect=_fake_select_transfer):
            result = _try_dynamic_pattern_dp(
                pattern_lists,
                reference_patterns=reference_patterns,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=None,
                start_heading=None,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=None,
            )

        self.assertIsNotNone(result)
        self.assertEqual([p.pattern_id for p in result.patterns], [0, 1, 0])

    def test_fast_search_mode_skips_cbf_and_6dof_inside_screen_dp(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            planner_speed_mode="fast_search_strict_finalize",
            dynamic_screening_topk=2,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})

        def _pattern(cell_id: int, pattern_id: int, entry_x: float, exit_x: float) -> CandidatePattern:
            path = np.array([[entry_x, 0.0], [exit_x, 0.0]], dtype=float)
            return CandidatePattern(
                cell_id=cell_id,
                pattern_id=pattern_id,
                scan_heading=0.0,
                entry_point=np.array([entry_x, 0.0], dtype=float),
                exit_point=np.array([exit_x, 0.0], dtype=float),
                entry_heading=0.0,
                exit_heading=0.0,
                coverage_path=path,
                coverage_cost=0.0,
                turn_count=0,
            )

        pattern_lists = [
            [_pattern(10, 0, 0.0, 0.0), _pattern(10, 1, 0.2, 0.2)],
            [_pattern(11, 0, 2.0, 2.0), _pattern(11, 1, 2.2, 2.2)],
        ]
        reference_patterns = [patterns[0] for patterns in pattern_lists]
        candidate = type(
            "FakeTransferCandidate",
            (),
            {
                "path": np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float),
                "source": "se2_hybrid",
                "portal_point": None,
                "portal_clearance_m": float("inf"),
                "guide_generation_stage": "se2",
            },
        )()

        with patch("paper1.paper2_mvp_planner.build_transfer_candidates", return_value=[candidate]):
            with patch("paper1.paper2_mvp_planner.build_cbf_mpc_guided_connector", side_effect=AssertionError("cbf should not run in screen mode")):
                with patch("paper1.paper2_mvp_planner.evaluate_open_transfer_path", side_effect=AssertionError("6dof should not run in screen mode")):
                    result = _try_dynamic_pattern_dp(
                        pattern_lists,
                        reference_patterns=reference_patterns,
                        survey_cfg=survey_cfg,
                        fusion_cfg=fusion_cfg,
                        caches=caches,
                        start_point=None,
                        start_heading=None,
                        obstacles=None,
                        avoidance_config=None,
                        planning_bounds=(-1.0, 4.0, -1.0, 1.0),
                        search_mode="screen",
                    )

        self.assertIsNotNone(result)
        self.assertGreaterEqual(caches.runtime_stats.screen_edge_evals, 1)
        self.assertEqual(caches.runtime_stats.cbf_calls, 0)
        self.assertEqual(caches.runtime_stats.sixdof_calls, 0)

    def test_surrogate_select_transfer_does_not_call_build_transfer_candidates(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=0.5, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            planner_speed_mode="fast_search_strict_finalize",
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})

        with patch(
            "paper1.paper2_mvp_planner.build_transfer_candidates",
            side_effect=AssertionError("guide search should not run in surrogate mode"),
        ):
            sel = _select_transfer(
                np.array([0.0, 0.0], dtype=float),
                0.0,
                np.array([2.0, 0.0], dtype=float),
                0.0,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=(-1.0, 3.0, -1.0, 1.0),
                dynamic_validation_enabled=False,
                transfer_eval_mode="surrogate",
            )

        self.assertTrue(sel.feasible)
        self.assertEqual(sel.source, "surrogate_straight")
        self.assertEqual(sel.guide_generation_stage, "surrogate")
        self.assertEqual(caches.runtime_stats.surrogate_edge_evals, 1)

    def test_surrogate_transfer_penalizes_heading_gap_and_short_turn(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=0.5, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            planner_speed_mode="fast_search_strict_finalize",
        )

        aligned = _select_transfer(
            np.array([0.0, 0.0], dtype=float),
            0.0,
            np.array([1.0, 0.0], dtype=float),
            0.0,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            caches=_PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={}),
            obstacles=None,
            avoidance_config=None,
            planning_bounds=(-1.0, 2.0, -1.0, 1.0),
            dynamic_validation_enabled=False,
            transfer_eval_mode="surrogate",
        )
        short_turn = _select_transfer(
            np.array([0.0, 0.0], dtype=float),
            0.0,
            np.array([1.0, 0.0], dtype=float),
            np.pi,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            caches=_PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={}),
            obstacles=None,
            avoidance_config=None,
            planning_bounds=(-1.0, 2.0, -1.0, 1.0),
            dynamic_validation_enabled=False,
            transfer_eval_mode="surrogate",
        )

        self.assertTrue(aligned.feasible)
        self.assertTrue(short_turn.feasible)
        self.assertGreater(short_turn.validation.completion_time_s, aligned.validation.completion_time_s)

    def test_fast_search_uses_surrogate_for_first_dp_pass(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            planner_speed_mode="fast_search_strict_finalize",
            transfer_dynamic_validation=True,
            geometry_surrogate_only=True,
        )
        cell = ConvexCell.from_vertices(
            10,
            np.array(
                [
                    [-1.0, -1.0],
                    [1.0, -1.0],
                    [1.0, 1.0],
                    [-1.0, 1.0],
                ],
                dtype=float,
            ),
        )
        by_id = {10: cell}
        order = MacroVisitOrder(cell_ids=[10], cost_estimate=0.0, seed_method="nearest_neighbor")
        recorded_modes: list[str] = []

        class _StopAfterFirstSolve(RuntimeError):
            pass

        def _fake_solve_pattern_dp(*args, **kwargs):
            recorded_modes.append(str(kwargs["transfer_eval_mode"]))
            raise _StopAfterFirstSolve()

        with patch("paper1.paper2_mvp_planner._solve_pattern_dp", side_effect=_fake_solve_pattern_dp):
            with self.assertRaises(_StopAfterFirstSolve):
                _assemble_tour_dp(
                    order,
                    by_id,
                    survey_cfg,
                    fusion_cfg,
                    caches=_PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={}),
                    start_point=None,
                    obstacles=None,
                    avoidance_config=None,
                    planning_bounds=None,
                )

        self.assertEqual(recorded_modes, ["surrogate"])

    def test_avoidance_config_uses_screen_budget(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=0.5, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            hybrid_heading_bins=30,
            hybrid_max_expansions=4321,
            transfer_candidate_budget=4,
            screen_hybrid_heading_bins=12,
            screen_hybrid_max_expansions=345,
            screen_astar_max_expansions=234,
            screen_transfer_candidate_budget=1,
        )

        strict_cfg = _avoidance_config(survey_cfg, fusion_cfg)
        screen_cfg = _avoidance_config(survey_cfg, fusion_cfg, stage="screen")

        self.assertEqual(strict_cfg.heading_bins, 30)
        self.assertEqual(strict_cfg.max_expansions, 4321)
        self.assertEqual(strict_cfg.astar_max_expansions, 4321)
        self.assertEqual(strict_cfg.candidate_budget, 4)
        self.assertEqual(screen_cfg.heading_bins, 12)
        self.assertEqual(screen_cfg.max_expansions, 345)
        self.assertEqual(screen_cfg.astar_max_expansions, 234)
        self.assertEqual(screen_cfg.candidate_budget, 1)
        self.assertAlmostEqual(screen_cfg.inflation, strict_cfg.inflation)
        self.assertAlmostEqual(screen_cfg.grid_resolution, strict_cfg.grid_resolution)

    def test_lazy_handoff_batching_stops_at_endpoint_pair_when_feasible(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            lazy_handoff_batching=True,
            handoff_expand_policy="endpoint_then_single_side_then_full",
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})

        prev = CandidatePattern(
            cell_id=10,
            pattern_id=0,
            scan_heading=0.0,
            entry_point=np.array([-1.0, 0.0], dtype=float),
            exit_point=np.array([0.0, 0.0], dtype=float),
            entry_heading=0.0,
            exit_heading=0.0,
            coverage_path=np.array([[-1.0, 0.0], [-0.5, 0.0], [0.0, 0.0]], dtype=float),
            coverage_cost=1.0,
            turn_count=0,
            exit_handoff_states=(
                HandoffState(path_index=2, point=np.array([0.0, 0.0], dtype=float), heading=0.0, trim_distance_m=0.0),
                HandoffState(path_index=1, point=np.array([-0.4, 0.0], dtype=float), heading=0.0, trim_distance_m=0.4),
            ),
        )
        cur = CandidatePattern(
            cell_id=11,
            pattern_id=0,
            scan_heading=0.0,
            entry_point=np.array([1.0, 0.0], dtype=float),
            exit_point=np.array([2.0, 0.0], dtype=float),
            entry_heading=0.0,
            exit_heading=0.0,
            coverage_path=np.array([[1.0, 0.0], [1.5, 0.0], [2.0, 0.0]], dtype=float),
            coverage_cost=1.0,
            turn_count=0,
            entry_handoff_states=(
                HandoffState(path_index=0, point=np.array([1.0, 0.0], dtype=float), heading=0.0, trim_distance_m=0.0),
                HandoffState(path_index=1, point=np.array([0.8, 0.0], dtype=float), heading=0.0, trim_distance_m=0.2),
            ),
        )
        calls: list[tuple[float, float]] = []

        def _fake_select_transfer(prev_point, prev_heading, next_point, next_heading, **_kwargs):
            src_x = float(np.asarray(prev_point, dtype=float)[0])
            dst_x = float(np.asarray(next_point, dtype=float)[0])
            calls.append((src_x, dst_x))
            if abs(src_x - 0.0) <= 1e-9 and abs(dst_x - 1.0) <= 1e-9:
                validation = TransferValidationResult(
                    feasible=True,
                    path_length_m=1.0,
                    completion_time_s=1.0,
                    reached_goal=True,
                    terminal_position_error_m=0.0,
                    terminal_heading_error_rad=0.0,
                )
                return _TransferSelection(
                    feasible=True,
                    path=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float),
                    geom_length_m=1.0,
                    validation=validation,
                    source="mock",
                )
            raise AssertionError("trim batches should not be evaluated once endpoint pair is feasible")

        with patch("paper1.paper2_mvp_planner._select_transfer", side_effect=_fake_select_transfer):
            sel = _select_pattern_transition(
                prev,
                cur,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=None,
                dynamic_validation_enabled=False,
                transfer_eval_mode="geometry",
            )

        self.assertTrue(sel.feasible)
        self.assertEqual(calls, [(0.0, 1.0)])
        self.assertEqual(sel.source_path_index, 2)
        self.assertEqual(sel.target_path_index, 0)

    def test_lazy_handoff_batching_escalates_to_single_side_trim_after_endpoint_failure(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            lazy_handoff_batching=True,
            handoff_expand_policy="endpoint_then_single_side_then_full",
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})

        prev = CandidatePattern(
            cell_id=10,
            pattern_id=0,
            scan_heading=0.0,
            entry_point=np.array([-1.0, 0.0], dtype=float),
            exit_point=np.array([0.0, 0.0], dtype=float),
            entry_heading=0.0,
            exit_heading=0.0,
            coverage_path=np.array([[-1.0, 0.0], [-0.5, 0.0], [0.0, 0.0]], dtype=float),
            coverage_cost=1.0,
            turn_count=0,
            exit_handoff_states=(
                HandoffState(path_index=2, point=np.array([0.0, 0.0], dtype=float), heading=0.0, trim_distance_m=0.0),
                HandoffState(path_index=1, point=np.array([-0.4, 0.0], dtype=float), heading=0.0, trim_distance_m=0.4),
            ),
        )
        cur = CandidatePattern(
            cell_id=11,
            pattern_id=0,
            scan_heading=0.0,
            entry_point=np.array([1.0, 0.0], dtype=float),
            exit_point=np.array([2.0, 0.0], dtype=float),
            entry_heading=0.0,
            exit_heading=0.0,
            coverage_path=np.array([[1.0, 0.0], [1.5, 0.0], [2.0, 0.0]], dtype=float),
            coverage_cost=1.0,
            turn_count=0,
            entry_handoff_states=(
                HandoffState(path_index=0, point=np.array([1.0, 0.0], dtype=float), heading=0.0, trim_distance_m=0.0),
                HandoffState(path_index=1, point=np.array([0.8, 0.0], dtype=float), heading=0.0, trim_distance_m=0.2),
            ),
        )
        calls: list[tuple[float, float]] = []

        def _fake_select_transfer(prev_point, prev_heading, next_point, next_heading, **_kwargs):
            src_x = float(np.asarray(prev_point, dtype=float)[0])
            dst_x = float(np.asarray(next_point, dtype=float)[0])
            calls.append((src_x, dst_x))
            feasible = abs(src_x - 0.0) <= 1e-9 and abs(dst_x - 0.8) <= 1e-9
            validation = TransferValidationResult(
                feasible=feasible,
                path_length_m=0.8 if feasible else float("inf"),
                completion_time_s=0.8 if feasible else float("inf"),
                reached_goal=feasible,
                terminal_position_error_m=0.0 if feasible else float("inf"),
                terminal_heading_error_rad=0.0 if feasible else float("inf"),
            )
            return _TransferSelection(
                feasible=feasible,
                path=np.array([[src_x, 0.0], [dst_x, 0.0]], dtype=float),
                geom_length_m=0.8 if feasible else float("inf"),
                validation=validation,
                source="mock",
            )

        with patch("paper1.paper2_mvp_planner._select_transfer", side_effect=_fake_select_transfer):
            sel = _select_pattern_transition(
                prev,
                cur,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=None,
                dynamic_validation_enabled=False,
                transfer_eval_mode="geometry",
            )

        self.assertTrue(sel.feasible)
        self.assertEqual(calls, [(0.0, 1.0), (0.0, 0.8)])
        self.assertEqual(sel.source_path_index, 2)
        self.assertEqual(sel.target_path_index, 1)

    def test_easy_screen_edge_does_not_try_astar_or_orbit(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            planner_speed_mode="fast_search_strict_finalize",
            screen_family_early_stop=True,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})
        captured: dict[str, object] = {}

        def _fake_build_transfer_candidates(start, goal, **kwargs):
            captured["search_policy"] = kwargs.get("search_policy")
            captured["short_turn_hint"] = kwargs.get("short_turn_hint")
            captured["straight_blocked_hint"] = kwargs.get("straight_blocked_hint")
            p0 = np.asarray(start, dtype=float).reshape(2)
            p1 = np.asarray(goal, dtype=float).reshape(2)
            return [TransferCandidatePath(path=np.vstack([p0, p1]), source="direct_dubins")]

        with patch("paper1.paper2_mvp_planner.build_transfer_candidates", side_effect=_fake_build_transfer_candidates):
            sel = _select_transfer(
                np.array([0.0, 0.0], dtype=float),
                0.0,
                np.array([3.0, 0.0], dtype=float),
                0.0,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=(-1.0, 4.0, -1.0, 1.0),
                dynamic_validation_enabled=False,
                transfer_eval_mode="screen",
            )

        self.assertTrue(sel.feasible)
        policy = captured["search_policy"]
        self.assertIsNotNone(policy)
        self.assertEqual(tuple(policy.family_order), ("direct",))
        self.assertFalse(bool(policy.allow_astar))
        self.assertFalse(bool(policy.allow_orbit))
        self.assertFalse(bool(captured["short_turn_hint"]))
        self.assertFalse(bool(captured["straight_blocked_hint"]))

    def test_short_turn_screen_edge_can_enable_orbit_fallback(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=0.5, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            planner_speed_mode="fast_search_strict_finalize",
            orbit_trigger_policy="fallback_only",
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})
        captured: dict[str, object] = {}

        def _fake_build_transfer_candidates(start, goal, **kwargs):
            captured["search_policy"] = kwargs.get("search_policy")
            captured["short_turn_hint"] = kwargs.get("short_turn_hint")
            p0 = np.asarray(start, dtype=float).reshape(2)
            p1 = np.asarray(goal, dtype=float).reshape(2)
            return [
                TransferCandidatePath(
                    path=np.array([p0, 0.5 * (p0 + p1) + np.array([0.0, -0.3], dtype=float), p1], dtype=float),
                    source="orbit_direct_dubins",
                    orbit_used=True,
                    orbit_direction="cw",
                    orbit_center=np.array([0.0, -1.0], dtype=float),
                    orbit_sweep_rad=0.5 * np.pi,
                    orbit_base_source="direct_dubins",
                    orbit_prefix_end_index=1,
                )
            ]

        with patch("paper1.paper2_mvp_planner.build_transfer_candidates", side_effect=_fake_build_transfer_candidates):
            sel = _select_transfer(
                np.array([0.0, 0.0], dtype=float),
                0.0,
                np.array([1.0, 0.0], dtype=float),
                np.pi,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=(-2.0, 2.0, -2.0, 2.0),
                dynamic_validation_enabled=False,
                transfer_eval_mode="screen",
            )

        self.assertTrue(sel.feasible)
        policy = captured["search_policy"]
        self.assertTrue(bool(captured["short_turn_hint"]))
        self.assertTrue(bool(policy.allow_orbit))
        self.assertFalse(bool(policy.allow_astar))
        self.assertFalse(bool(policy.early_stop))
        self.assertIn("orbit", tuple(policy.family_order))
        self.assertEqual(sel.guide_source, "orbit_direct_dubins")

    def test_strict_select_transfer_rejects_geometry_fallback(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=0.5, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="se2_hybrid",
            obstacle_avoidance=True,
            strict_dynamic_connectors=True,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={})

        with patch("paper1.paper2_mvp_planner.build_transfer_candidates", return_value=[]):
            sel = _select_transfer(
                np.array([0.0, 0.0], dtype=float),
                0.0,
                np.array([5.0, 0.0], dtype=float),
                0.0,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=(0.0, 5.0, -1.0, 1.0),
                dynamic_validation_enabled=False,
            )
        self.assertFalse(sel.feasible)
        self.assertEqual(sel.source, "infeasible")

    def test_strict_select_transfer_rejects_se2_astar_bezier_as_final_solution(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=0.5, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="se2_hybrid",
            obstacle_avoidance=True,
            strict_dynamic_connectors=True,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={})
        candidate = type(
            "FakeTransferCandidate",
            (),
            {
                "path": np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float),
                "source": "se2_astar_bezier",
            },
        )()

        with patch("paper1.paper2_mvp_planner.build_transfer_candidates", return_value=[candidate]):
            sel = _select_transfer(
                np.array([0.0, 0.0], dtype=float),
                0.0,
                np.array([1.0, 0.0], dtype=float),
                0.0,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=(0.0, 1.0, -1.0, 1.0),
                dynamic_validation_enabled=True,
            )
        self.assertFalse(sel.feasible)
        self.assertEqual(sel.source, "infeasible")

    def test_strict_transfer_plan_raises_when_no_dynamic_connector_exists(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=0.5, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="se2_hybrid",
            obstacle_avoidance=True,
            strict_dynamic_connectors=True,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={})

        patterns = [
            CandidatePattern(
                cell_id=10,
                pattern_id=0,
                scan_heading=0.0,
                entry_point=np.array([0.0, 0.0], dtype=float),
                exit_point=np.array([0.0, 0.0], dtype=float),
                entry_heading=0.0,
                exit_heading=0.0,
                coverage_path=np.array([[0.0, 0.0], [0.5, 0.0]], dtype=float),
                coverage_cost=1.0,
                turn_count=0,
            ),
            CandidatePattern(
                cell_id=11,
                pattern_id=0,
                scan_heading=0.0,
                entry_point=np.array([5.0, 0.0], dtype=float),
                exit_point=np.array([5.0, 0.0], dtype=float),
                entry_heading=0.0,
                exit_heading=0.0,
                coverage_path=np.array([[5.0, 0.0], [5.5, 0.0]], dtype=float),
                coverage_cost=1.0,
                turn_count=0,
            ),
        ]

        with patch("paper1.paper2_mvp_planner._select_transfer", return_value=_TransferSelection(
            feasible=False,
            path=np.zeros((0, 2), dtype=float),
            geom_length_m=float("inf"),
            validation=TransferValidationResult(
                feasible=False,
                path_length_m=float("inf"),
                completion_time_s=float("inf"),
                reached_goal=False,
                terminal_position_error_m=float("inf"),
                terminal_heading_error_rad=float("inf"),
            ),
            source="infeasible",
        )):
            with self.assertRaises(RuntimeError):
                _build_transfer_plan_for_patterns(
                    patterns,
                    survey_cfg=survey_cfg,
                    fusion_cfg=fusion_cfg,
                    caches=caches,
                    start_point=None,
                    start_heading=None,
                    obstacles=None,
                    avoidance_config=None,
                    planning_bounds=(0.0, 6.0, -1.0, 1.0),
                    dynamic_validation_enabled=True,
                )

    def test_cbf_guided_transfer_accepts_optimized_connector(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=0.5, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=True,
            strict_dynamic_connectors=True,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})
        candidate = type(
            "FakeTransferCandidate",
            (),
            {
                "path": np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 0.0]], dtype=float),
                "source": "se2_hybrid",
            },
        )()
        validation = TransferValidationResult(
            feasible=True,
            path_length_m=1.5,
            completion_time_s=1.5,
            reached_goal=True,
            terminal_position_error_m=0.0,
            terminal_heading_error_rad=0.0,
        )
        cbf_result = CBFMPCConnectorResult(
            feasible=True,
            path=np.array([[0.0, 0.0], [0.6, 0.4], [1.0, 0.0]], dtype=float),
            controls=np.zeros((2, 2), dtype=float),
            solver_status="solved",
            qp_solves=4,
            avg_linearization_iters=2.0,
            max_slack=0.0,
            solve_time_s=0.2,
            guide_source="se2_hybrid",
            final_source="cbf_mpc_guided",
        )
        with patch("paper1.paper2_mvp_planner.build_transfer_candidates", return_value=[candidate]):
            with patch("paper1.paper2_mvp_planner.build_cbf_mpc_guided_connector", return_value=cbf_result):
                with patch("paper1.paper2_mvp_planner.evaluate_open_transfer_path", return_value=validation):
                    sel = _select_transfer(
                        np.array([0.0, 0.0], dtype=float),
                        0.0,
                        np.array([1.0, 0.0], dtype=float),
                        0.0,
                        survey_cfg=survey_cfg,
                        fusion_cfg=fusion_cfg,
                        caches=caches,
                        obstacles=None,
                        avoidance_config=None,
                        planning_bounds=(-1.0, 2.0, -1.0, 1.0),
                        dynamic_validation_enabled=True,
                    )
        self.assertTrue(sel.feasible)
        self.assertEqual(sel.source, "cbf_mpc_guided")
        self.assertEqual(sel.guide_source, "se2_hybrid")
        self.assertEqual(sel.qp_steps, 4)

    def test_cbf_guided_transfer_skips_optimizer_for_direct_dubins(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=0.5, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=True,
            strict_dynamic_connectors=True,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})
        candidate = type(
            "FakeTransferCandidate",
            (),
            {
                "path": np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float),
                "source": "direct_dubins",
            },
        )()
        validation = TransferValidationResult(
            feasible=True,
            path_length_m=1.0,
            completion_time_s=1.0,
            reached_goal=True,
            terminal_position_error_m=0.0,
            terminal_heading_error_rad=0.0,
        )
        with patch("paper1.paper2_mvp_planner.build_transfer_candidates", return_value=[candidate]):
            with patch("paper1.paper2_mvp_planner.build_cbf_mpc_guided_connector", side_effect=AssertionError("should not be called")):
                with patch("paper1.paper2_mvp_planner.evaluate_open_transfer_path", return_value=validation):
                    sel = _select_transfer(
                        np.array([0.0, 0.0], dtype=float),
                        0.0,
                        np.array([1.0, 0.0], dtype=float),
                        0.0,
                        survey_cfg=survey_cfg,
                        fusion_cfg=fusion_cfg,
                        caches=caches,
                        obstacles=None,
                        avoidance_config=None,
                        planning_bounds=(-1.0, 2.0, -1.0, 1.0),
                        dynamic_validation_enabled=True,
                    )
        self.assertTrue(sel.feasible)
        self.assertEqual(sel.source, "direct_dubins")

    def test_cbf_guided_transfer_accepts_portal_guide_source(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=True,
            strict_dynamic_connectors=True,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})
        candidate = type(
            "FakeTransferCandidate",
            (),
            {
                "path": np.array([[0.0, 0.0], [0.5, 0.6], [1.0, 0.0]], dtype=float),
                "source": "portal_se2_hybrid",
                "portal_point": np.array([0.5, 0.6], dtype=float),
                "portal_clearance_m": 0.25,
                "guide_generation_stage": "portal_bottleneck",
            },
        )()
        validation = TransferValidationResult(
            feasible=True,
            path_length_m=1.6,
            completion_time_s=1.6,
            reached_goal=True,
            terminal_position_error_m=0.0,
            terminal_heading_error_rad=0.0,
        )
        cbf_result = CBFMPCConnectorResult(
            feasible=True,
            path=np.array([[0.0, 0.0], [0.55, 0.45], [1.0, 0.0]], dtype=float),
            controls=np.zeros((2, 2), dtype=float),
            solver_status="solved",
            qp_solves=3,
            avg_linearization_iters=2.0,
            max_slack=0.0,
            solve_time_s=0.15,
            guide_source="portal_se2_hybrid",
            final_source="cbf_mpc_guided",
        )
        with patch("paper1.paper2_mvp_planner.build_transfer_candidates", return_value=[candidate]):
            with patch("paper1.paper2_mvp_planner.build_cbf_mpc_guided_connector", return_value=cbf_result):
                with patch("paper1.paper2_mvp_planner.evaluate_open_transfer_path", return_value=validation):
                    sel = _select_transfer(
                        np.array([0.0, 0.0], dtype=float),
                        0.0,
                        np.array([1.0, 0.0], dtype=float),
                        0.0,
                        survey_cfg=survey_cfg,
                        fusion_cfg=fusion_cfg,
                        caches=caches,
                        obstacles=None,
                        avoidance_config=None,
                        planning_bounds=(-1.0, 2.0, -1.0, 2.0),
                        dynamic_validation_enabled=True,
                    )
        self.assertTrue(sel.feasible)
        self.assertEqual(sel.source, "cbf_mpc_guided")
        self.assertEqual(sel.guide_source, "portal_se2_hybrid")
        self.assertEqual(sel.guide_generation_stage, "portal_bottleneck")
        self.assertIsNotNone(sel.portal_point)

    def test_cbf_guided_transfer_refines_astar_raw_guide_source_for_strict_finalize(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=True,
            strict_dynamic_connectors=True,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, strict_eval_cache={}, cbf_connector_cache={})
        candidate = type(
            "FakeTransferCandidate",
            (),
            {
                "path": np.array([[0.0, 0.0], [1.0, 0.4], [2.0, 0.4], [3.0, 0.0]], dtype=float),
                "source": "astar_raw",
                "portal_point": None,
                "portal_clearance_m": float("inf"),
                "guide_generation_stage": "astar",
            },
        )()
        validation = TransferValidationResult(
            feasible=True,
            path_length_m=3.2,
            completion_time_s=3.2,
            reached_goal=True,
            terminal_position_error_m=0.0,
            terminal_heading_error_rad=0.0,
        )
        cbf_result = CBFMPCConnectorResult(
            feasible=True,
            path=np.array([[0.0, 0.0], [0.9, 0.3], [2.1, 0.3], [3.0, 0.0]], dtype=float),
            controls=np.zeros((2, 2), dtype=float),
            solver_status="solved",
            qp_solves=2,
            avg_linearization_iters=1.5,
            max_slack=0.0,
            solve_time_s=0.08,
            guide_source="corridor_refined_from_astar",
            final_source="cbf_mpc_guided",
        )
        with patch("paper1.paper2_mvp_planner.build_transfer_candidates", return_value=[candidate]):
            with patch("paper1.paper2_mvp_planner.build_cbf_mpc_guided_connector", return_value=cbf_result):
                with patch("paper1.paper2_mvp_planner.evaluate_open_transfer_path", return_value=validation):
                    sel = _select_transfer(
                        np.array([0.0, 0.0], dtype=float),
                        0.0,
                        np.array([3.0, 0.0], dtype=float),
                        0.0,
                        survey_cfg=survey_cfg,
                        fusion_cfg=fusion_cfg,
                        caches=caches,
                        obstacles=None,
                        avoidance_config=None,
                        planning_bounds=(-1.0, 4.0, -1.0, 2.0),
                        dynamic_validation_enabled=True,
                    )
        self.assertTrue(sel.feasible)
        self.assertEqual(sel.source, "cbf_mpc_guided")
        self.assertEqual(sel.guide_source, "corridor_refined_from_astar")
        self.assertEqual(sel.guide_generation_stage, "corridor_refined")
        self.assertEqual(sel.corridor_input_guide_source, "astar_raw")
        self.assertTrue(sel.corridor_centerline_smoothed)

    def test_cbf_guided_transfer_refines_portal_astar_raw_for_strict_finalize(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=True,
            strict_dynamic_connectors=True,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, strict_eval_cache={}, cbf_connector_cache={})
        candidate = type(
            "FakeTransferCandidate",
            (),
            {
                "path": np.array([[0.0, 0.0], [1.0, 0.4], [2.0, 0.4], [3.0, 0.0]], dtype=float),
                "source": "portal_astar_raw",
                "portal_point": np.array([1.5, 0.4], dtype=float),
                "portal_clearance_m": 0.8,
                "guide_generation_stage": "portal_bottleneck",
            },
        )()
        validation = TransferValidationResult(
            feasible=True,
            path_length_m=3.2,
            completion_time_s=3.2,
            reached_goal=True,
            terminal_position_error_m=0.0,
            terminal_heading_error_rad=0.0,
        )
        cbf_result = CBFMPCConnectorResult(
            feasible=True,
            path=np.array([[0.0, 0.0], [0.9, 0.3], [2.1, 0.3], [3.0, 0.0]], dtype=float),
            controls=np.zeros((2, 2), dtype=float),
            solver_status="solved",
            qp_solves=2,
            avg_linearization_iters=1.5,
            max_slack=0.0,
            solve_time_s=0.08,
            guide_source="corridor_refined_from_portal",
            final_source="cbf_mpc_guided",
        )
        with patch("paper1.paper2_mvp_planner.build_transfer_candidates", return_value=[candidate]):
            with patch("paper1.paper2_mvp_planner.build_cbf_mpc_guided_connector", return_value=cbf_result):
                with patch("paper1.paper2_mvp_planner.evaluate_open_transfer_path", return_value=validation):
                    sel = _select_transfer(
                        np.array([0.0, 0.0], dtype=float),
                        0.0,
                        np.array([3.0, 0.0], dtype=float),
                        0.0,
                        survey_cfg=survey_cfg,
                        fusion_cfg=fusion_cfg,
                        caches=caches,
                        obstacles=None,
                        avoidance_config=None,
                        planning_bounds=(-1.0, 4.0, -1.0, 2.0),
                        dynamic_validation_enabled=True,
                    )
        self.assertTrue(sel.feasible)
        self.assertEqual(sel.source, "cbf_mpc_guided")
        self.assertEqual(sel.guide_source, "corridor_refined_from_portal")
        self.assertEqual(sel.guide_generation_stage, "corridor_refined")
        self.assertEqual(sel.corridor_input_guide_source, "portal_astar_raw")
        self.assertTrue(sel.corridor_centerline_smoothed)

    def test_portal_corridor_trim_is_deeper_than_regular_raw(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            astar_strict_trim_radius_scale=1.0,
            astar_short_turn_trim_radius_scale=1.5,
            portal_strict_trim_radius_scale=1.5,
            portal_short_turn_trim_radius_scale=1.75,
        )
        regular = _corridor_trim_distance(
            5.0,
            guide_source="astar_raw",
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            short_turn_edge=False,
        )
        regular_short = _corridor_trim_distance(
            5.0,
            guide_source="astar_raw",
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            short_turn_edge=True,
        )
        portal = _corridor_trim_distance(
            5.0,
            guide_source="portal_astar_raw",
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            short_turn_edge=False,
        )
        portal_short = _corridor_trim_distance(
            5.0,
            guide_source="portal_astar_raw",
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            short_turn_edge=True,
        )
        self.assertGreater(regular_short, regular)
        self.assertGreater(portal, regular)
        self.assertGreaterEqual(portal_short, portal)

    def test_10_fewobs_cell8_to_13_geometry_transfer_no_longer_empty(self) -> None:
        map2d = generate_map_2d(
            region_size=10.0,
            num_obstacles=4,
            min_size=2.0,
            max_size=3.0,
            seed=0,
        )
        decomp = decompose_region_convex_bisect(map2d=map2d, r=1.0, k_uav=3)
        by_id = {int(cell.id): cell for cell in decomp.cells}
        self.assertIn(8, by_id)
        self.assertIn(13, by_id)

        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=True,
            strict_dynamic_connectors=True,
            portal_enabled=True,
            portal_candidate_limit=1,
            portal_endpoint_margin_m=1.0,
        )
        avoid_cfg = _avoidance_config(survey_cfg, fusion_cfg)
        bounds = compute_bounds_from_points(
            [np.asarray(cell.vertices, dtype=float) for cell in decomp.cells],
            None,
            padding=0.0,
        )
        patterns8 = list(generate_candidate_patterns_mvp(by_id[8], survey_cfg, strict_intracell_turns=True))
        patterns13 = list(generate_candidate_patterns_mvp(by_id[13], survey_cfg, strict_intracell_turns=True))

        found_any = False
        found_portal = False
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})
        for prev in patterns8:
            for cur in patterns13:
                selection = _select_pattern_transition(
                    prev,
                    cur,
                    survey_cfg=survey_cfg,
                    fusion_cfg=fusion_cfg,
                    caches=caches,
                    obstacles=map2d.obstacles,
                    avoidance_config=avoid_cfg,
                    planning_bounds=bounds,
                    dynamic_validation_enabled=False,
                    transfer_eval_mode="geometry",
                )
                if selection.feasible:
                    found_any = True
                if selection.guide_source in {"portal_se2_hybrid", "portal_astar_raw"} or selection.source in {"portal_se2_hybrid", "portal_astar_raw"}:
                    found_portal = True
                if found_any and found_portal:
                    break
            if found_any and found_portal:
                break
        self.assertTrue(found_any)
        self.assertTrue(found_portal)

    def test_10_fewobs_cell8_has_pattern_that_connects_both_sides_with_endpoint_relaxation(self) -> None:
        map2d = generate_map_2d(
            region_size=10.0,
            num_obstacles=4,
            min_size=2.0,
            max_size=3.0,
            seed=0,
        )
        decomp = decompose_region_convex_bisect(map2d=map2d, r=1.0, k_uav=3)
        by_id = {int(cell.id): cell for cell in decomp.cells}

        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=True,
            strict_dynamic_connectors=True,
            strict_intracell_turns=True,
            portal_enabled=True,
            endpoint_relaxed_patterns=True,
            transfer_dynamic_validation=False,
        )
        avoid_cfg = _avoidance_config(survey_cfg, fusion_cfg)
        bounds = compute_bounds_from_points(
            [np.asarray(cell.vertices, dtype=float) for cell in decomp.cells],
            None,
            padding=0.0,
        )
        order = MacroVisitOrder(cell_ids=[7, 8, 13], cost_estimate=0.0, seed_method="nearest_neighbor")
        solution = _assemble_tour_dp(
            order,
            by_id,
            survey_cfg,
            fusion_cfg,
            caches=_PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={}),
            start_point=None,
            obstacles=map2d.obstacles,
            avoidance_config=avoid_cfg,
            planning_bounds=bounds,
        )
        self.assertGreater(solution.metadata["geometry_reachable_pattern_counts"][-1], 0)
        self.assertIn("connectivity_augmented_cells", solution.metadata)

    def test_connectivity_augmentation_retries_geometry_with_endpoint_relaxed_patterns(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=1.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="euclidean",
            obstacle_avoidance=False,
            transfer_dynamic_validation=False,
            endpoint_relaxed_patterns=True,
            connectivity_augment_on_demand=True,
        )
        cells = [
            _square_cell(7, (0.0, 0.0)),
            _square_cell(8, (1.0, 0.0)),
            _square_cell(13, (2.0, 0.0)),
        ]
        by_id = {int(c.id): c for c in cells}
        order = MacroVisitOrder(cell_ids=[7, 8, 13], cost_estimate=0.0, seed_method="nearest_neighbor")

        def _pattern(cell_id: int, pattern_id: int, entry_x: float, exit_x: float, *, variant_kind: str = "base") -> CandidatePattern:
            path = np.array([[entry_x, 0.0], [exit_x, 0.0]], dtype=float)
            return CandidatePattern(
                cell_id=cell_id,
                pattern_id=pattern_id,
                scan_heading=0.0,
                entry_point=np.array([entry_x, 0.0], dtype=float),
                exit_point=np.array([exit_x, 0.0], dtype=float),
                entry_heading=0.0,
                exit_heading=0.0,
                coverage_path=path,
                coverage_cost=1.0,
                turn_count=0,
                base_pattern_id=pattern_id,
                family_id=0,
                variant_kind=variant_kind,
            )

        def _fake_generate(
            cell,
            _survey_cfg,
            *,
            strict_intracell_turns=False,
            endpoint_relaxed_patterns=False,
            base_pattern_budget_per_family=1,
            relaxed_pattern_budget_per_family=3,
            handoff_window_enabled=False,
            handoff_samples_per_side=3,
            handoff_max_trim_radius_scale=1.0,
        ):
            if int(cell.id) == 7:
                return [_pattern(7, 0, 10.0, 10.0)]
            if int(cell.id) == 8:
                base = [
                    _pattern(8, 0, 20.0, 30.0),
                    _pattern(8, 1, 21.0, 31.0),
                ]
                if endpoint_relaxed_patterns:
                    base.append(_pattern(8, 2, 20.0, 31.0, variant_kind="flip_last"))
                return base
            if int(cell.id) == 13:
                return [_pattern(13, 0, 40.0, 40.0)]
            return []

        def _fake_select_transfer(prev_point, prev_heading, next_point, next_heading, **_kwargs):
            if prev_point is None:
                validation = TransferValidationResult(
                    feasible=True,
                    path_length_m=0.0,
                    completion_time_s=0.0,
                    reached_goal=True,
                    terminal_position_error_m=0.0,
                    terminal_heading_error_rad=0.0,
                )
                return _TransferSelection(
                    feasible=True,
                    path=np.zeros((0, 2), dtype=float),
                    geom_length_m=0.0,
                    validation=validation,
                    source="none",
                )
            src = int(round(float(np.asarray(prev_point, dtype=float)[0])))
            dst = int(round(float(np.asarray(next_point, dtype=float)[0])))
            feasible = (src, dst) in {(10, 20), (31, 40)}
            validation = TransferValidationResult(
                feasible=feasible,
                path_length_m=1.0 if feasible else float("inf"),
                completion_time_s=1.0 if feasible else float("inf"),
                reached_goal=feasible,
                terminal_position_error_m=0.0 if feasible else float("inf"),
                terminal_heading_error_rad=0.0 if feasible else float("inf"),
            )
            return _TransferSelection(
                feasible=feasible,
                path=np.array([[float(src), 0.0], [float(dst), 0.0]], dtype=float) if feasible else np.zeros((0, 2), dtype=float),
                geom_length_m=1.0 if feasible else float("inf"),
                validation=validation,
                source="mock" if feasible else "infeasible",
            )

        with patch("paper1.paper2_mvp_planner.generate_candidate_patterns_mvp", side_effect=_fake_generate):
            with patch("paper1.paper2_mvp_planner._select_transfer", side_effect=_fake_select_transfer):
                solution = _assemble_tour_dp(
                    order,
                    by_id,
                    survey_cfg,
                    fusion_cfg,
                    caches=_PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={}),
                    obstacles=None,
                    avoidance_config=None,
                    planning_bounds=None,
                )

        self.assertEqual(solution.pattern_choice[8], 2)
        self.assertIn(8, solution.metadata["connectivity_augmented_cells"])
        self.assertGreaterEqual(solution.metadata["endpoint_relaxed_pattern_count"], 1)
        self.assertEqual(solution.metadata["geometry_reachable_pattern_counts"][0], 1)
        self.assertGreaterEqual(solution.metadata["geometry_reachable_pattern_counts"][1], 1)
        self.assertEqual(solution.metadata["geometry_reachable_pattern_counts"][2], 1)
        self.assertIn("stage_timing_s", solution.metadata)
        self.assertIn("edge_eval_counts", solution.metadata)

    def test_pattern_transition_prefers_smoother_handoff_pair(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(transfer_mode="euclidean", obstacle_avoidance=False, transfer_dynamic_validation=False)
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})

        prev = CandidatePattern(
            cell_id=6,
            pattern_id=0,
            scan_heading=0.0,
            entry_point=np.array([0.0, 0.0], dtype=float),
            exit_point=np.array([1.0, 0.0], dtype=float),
            entry_heading=0.0,
            exit_heading=0.0,
            coverage_path=np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]], dtype=float),
            coverage_cost=1.0,
            turn_count=0,
            exit_handoff_states=(
                HandoffState(path_index=2, point=np.array([1.0, 0.0], dtype=float), heading=0.0, trim_distance_m=0.0),
                HandoffState(path_index=1, point=np.array([0.5, 0.0], dtype=float), heading=-0.2, trim_distance_m=0.5),
            ),
        )
        cur = CandidatePattern(
            cell_id=7,
            pattern_id=0,
            scan_heading=0.0,
            entry_point=np.array([2.0, 0.0], dtype=float),
            exit_point=np.array([3.0, 0.0], dtype=float),
            entry_heading=0.0,
            exit_heading=0.0,
            coverage_path=np.array([[2.0, 0.0], [2.5, 0.0], [3.0, 0.0]], dtype=float),
            coverage_cost=1.0,
            turn_count=0,
            entry_handoff_states=(
                HandoffState(path_index=0, point=np.array([2.0, 0.0], dtype=float), heading=-1.2, trim_distance_m=0.0),
                HandoffState(path_index=1, point=np.array([2.5, 0.0], dtype=float), heading=-0.25, trim_distance_m=0.5),
            ),
        )

        def _fake_select_transfer(prev_point, prev_heading, next_point, next_heading, **_kwargs):
            heading_cost = abs(float(next_heading) - float(prev_heading))
            geom = float(np.linalg.norm(np.asarray(next_point, dtype=float) - np.asarray(prev_point, dtype=float)))
            total = 10.0 * heading_cost + geom
            validation = TransferValidationResult(
                feasible=True,
                path_length_m=geom,
                completion_time_s=total,
                reached_goal=True,
                terminal_position_error_m=0.0,
                terminal_heading_error_rad=heading_cost,
            )
            return _TransferSelection(
                feasible=True,
                path=np.vstack([np.asarray(prev_point, dtype=float), np.asarray(next_point, dtype=float)]),
                geom_length_m=geom,
                validation=validation,
                source="mock",
            )

        with patch("paper1.paper2_mvp_planner._select_transfer", side_effect=_fake_select_transfer):
            sel = _select_pattern_transition(
                prev,
                cur,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=None,
                dynamic_validation_enabled=False,
                transfer_eval_mode="screen",
            )

        self.assertTrue(sel.feasible)
        self.assertEqual(sel.source_path_index, 1)
        self.assertEqual(sel.target_path_index, 1)

    def test_screen_pattern_transition_can_prefer_orbit_handoff_pair(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            transfer_dynamic_validation=False,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})

        prev = CandidatePattern(
            cell_id=6,
            pattern_id=0,
            scan_heading=0.0,
            entry_point=np.array([0.0, 0.0], dtype=float),
            exit_point=np.array([1.0, 0.0], dtype=float),
            entry_heading=0.0,
            exit_heading=0.0,
            coverage_path=np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]], dtype=float),
            coverage_cost=1.0,
            turn_count=0,
            exit_handoff_states=(
                HandoffState(path_index=2, point=np.array([0.0, 0.0], dtype=float), heading=0.0, trim_distance_m=0.0),
                HandoffState(path_index=1, point=np.array([0.5, 0.0], dtype=float), heading=-0.7, trim_distance_m=0.5),
            ),
        )
        cur = CandidatePattern(
            cell_id=7,
            pattern_id=0,
            scan_heading=0.0,
            entry_point=np.array([1.0, 0.0], dtype=float),
            exit_point=np.array([2.0, 0.0], dtype=float),
            entry_heading=0.0,
            exit_heading=0.0,
            coverage_path=np.array([[1.0, 0.0], [1.5, 0.0], [2.0, 0.0]], dtype=float),
            coverage_cost=1.0,
            turn_count=0,
            entry_handoff_states=(
                HandoffState(path_index=0, point=np.array([1.0, 0.0], dtype=float), heading=0.5 * np.pi, trim_distance_m=0.0),
                HandoffState(path_index=1, point=np.array([1.0, 0.0], dtype=float), heading=0.5 * np.pi, trim_distance_m=0.5),
            ),
        )

        def _fake_build_transfer_candidates(start, goal, **_kwargs):
            p0 = np.asarray(start, dtype=float).reshape(2)
            p1 = np.asarray(goal, dtype=float).reshape(2)
            if float(p0[0]) < 0.25:
                return [
                    TransferCandidatePath(
                        path=np.vstack([p0, p1]),
                        source="direct_dubins",
                    )
                ]
            return [
                TransferCandidatePath(
                    path=np.array([[0.5, 0.0], [1.0, -0.4], [1.0, 0.0]], dtype=float),
                    source="orbit_direct_dubins",
                    orbit_used=True,
                    orbit_direction="cw",
                    orbit_center=np.array([0.5, -1.0], dtype=float),
                    orbit_sweep_rad=0.5 * np.pi,
                    orbit_base_source="direct_dubins",
                    orbit_prefix_end_index=1,
                )
            ]

        with patch("paper1.paper2_mvp_planner.build_transfer_candidates", side_effect=_fake_build_transfer_candidates):
            sel = _select_pattern_transition(
                prev,
                cur,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=None,
                dynamic_validation_enabled=False,
                transfer_eval_mode="screen",
            )

        self.assertTrue(sel.feasible)
        self.assertEqual(sel.source_path_index, 1)
        self.assertEqual(sel.target_path_index, 1)
        self.assertEqual(sel.guide_source, "orbit_direct_dubins")
        self.assertTrue(sel.orbit_used)

    def test_strict_cbf_guided_transfer_can_recover_with_orbit_candidate(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            strict_dynamic_connectors=True,
        )
        direct_candidate = TransferCandidatePath(
            path=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float),
            source="direct_dubins",
        )
        orbit_candidate = TransferCandidatePath(
            path=np.array([[0.0, 0.0], [0.3, -0.5], [0.9, -0.5], [1.0, 0.0]], dtype=float),
            source="orbit_direct_dubins",
            orbit_used=True,
            orbit_direction="cw",
            orbit_center=np.array([0.0, -1.0], dtype=float),
            orbit_sweep_rad=0.5 * np.pi,
            orbit_base_source="direct_dubins",
            orbit_prefix_end_index=1,
        )
        infeasible_validation = TransferValidationResult(
            feasible=False,
            path_length_m=1.0,
            completion_time_s=float("inf"),
            reached_goal=False,
            terminal_position_error_m=float("inf"),
            terminal_heading_error_rad=float("inf"),
        )
        feasible_validation = TransferValidationResult(
            feasible=True,
            path_length_m=1.8,
            completion_time_s=2.0,
            reached_goal=True,
            terminal_position_error_m=0.0,
            terminal_heading_error_rad=0.0,
        )
        cbf_result = CBFMPCConnectorResult(
            feasible=True,
            path=np.asarray(orbit_candidate.path, dtype=float),
            controls=np.zeros((0, 2), dtype=float),
            solver_status="solved",
            qp_solves=2,
            avg_linearization_iters=1.0,
            max_slack=0.0,
            solve_time_s=0.01,
            guide_source="orbit_direct_dubins",
            final_source="cbf_mpc_guided",
        )

        with patch("paper1.paper2_mvp_planner.build_transfer_candidates", return_value=[direct_candidate]):
            with patch("paper1.paper2_mvp_planner.evaluate_open_transfer_path", return_value=infeasible_validation):
                failed = _select_transfer(
                    np.array([0.0, 0.0], dtype=float),
                    0.0,
                    np.array([1.0, 0.0], dtype=float),
                    0.5 * np.pi,
                    survey_cfg=survey_cfg,
                    fusion_cfg=fusion_cfg,
                    caches=_PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={}),
                    obstacles=None,
                    avoidance_config=None,
                    planning_bounds=(-1.0, 2.0, -2.0, 2.0),
                    dynamic_validation_enabled=True,
                    transfer_eval_mode="strict",
                )
        self.assertFalse(failed.feasible)

        with patch("paper1.paper2_mvp_planner.build_transfer_candidates", return_value=[orbit_candidate]):
            with patch("paper1.paper2_mvp_planner.build_cbf_mpc_guided_connector", return_value=cbf_result):
                with patch("paper1.paper2_mvp_planner.evaluate_open_transfer_path", return_value=feasible_validation):
                    recovered = _select_transfer(
                        np.array([0.0, 0.0], dtype=float),
                        0.0,
                        np.array([1.0, 0.0], dtype=float),
                        0.5 * np.pi,
                        survey_cfg=survey_cfg,
                        fusion_cfg=fusion_cfg,
                        caches=_PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={}),
                        obstacles=None,
                        avoidance_config=None,
                        planning_bounds=(-1.0, 2.0, -2.0, 2.0),
                        dynamic_validation_enabled=True,
                        transfer_eval_mode="strict",
                    )

        self.assertTrue(recovered.feasible)
        self.assertEqual(recovered.source, "cbf_mpc_guided")
        self.assertEqual(recovered.guide_source, "orbit_direct_dubins")
        self.assertTrue(recovered.orbit_used)
        self.assertEqual(recovered.orbit_direction, "cw")

    def test_strict_local_repair_prefers_joint_feasible_triple(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            transfer_dynamic_validation=True,
            strict_local_beam_width=4,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})

        def _pattern(cell_id: int, pattern_id: int, x: float) -> CandidatePattern:
            path = np.array([[x, 0.0], [x, 1.0], [x, 2.0]], dtype=float)
            return CandidatePattern(
                cell_id=cell_id,
                pattern_id=pattern_id,
                scan_heading=np.pi / 2.0,
                entry_point=np.array([x, 0.0], dtype=float),
                exit_point=np.array([x, 2.0], dtype=float),
                entry_heading=np.pi / 2.0,
                exit_heading=np.pi / 2.0,
                coverage_path=path,
                coverage_cost=0.0,
                turn_count=0,
            )

        p00 = _pattern(0, 0, 0.0)
        p07 = _pattern(0, 7, 0.7)
        p21 = _pattern(2, 1, 2.1)
        p24 = _pattern(2, 4, 2.4)
        p11 = _pattern(1, 1, 1.1)
        p17 = _pattern(1, 7, 1.7)

        selected = [p07, p21, p11]
        pattern_lists = [
            [p00, p07],
            [p21, p24],
            [p11, p17],
        ]

        strict_feasible = {
            (0, 2, 0, 4),
            (0, 2, 7, 4),
            (2, 1, 4, 7),
        }

        def _fake_edge_transfer(patterns, idx, **kwargs):
            mode = kwargs["transfer_eval_mode"]
            dynamic = bool(kwargs["dynamic_validation_enabled"])
            if idx == 0:
                validation = TransferValidationResult(
                    feasible=True,
                    path_length_m=0.0,
                    completion_time_s=0.0,
                    reached_goal=True,
                    terminal_position_error_m=0.0,
                    terminal_heading_error_rad=0.0,
                )
                return _TransferSelection(
                    feasible=True,
                    path=np.zeros((0, 2), dtype=float),
                    geom_length_m=0.0,
                    validation=validation,
                    source="none",
                    guide_source="none",
                    guide_generation_stage="direct",
                    solver_status="none",
                )
            prev = patterns[idx - 1]
            cur = patterns[idx]
            key = (int(prev.cell_id), int(cur.cell_id), int(prev.pattern_id), int(cur.pattern_id))
            if mode == "screen" and not dynamic:
                screen_cost = 0.5 if key == (0, 2, 7, 1) else 1.5
                validation = TransferValidationResult(
                    feasible=True,
                    path_length_m=1.0,
                    completion_time_s=screen_cost,
                    reached_goal=True,
                    terminal_position_error_m=0.0,
                    terminal_heading_error_rad=0.0,
                )
                return _TransferSelection(
                    feasible=True,
                    path=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float),
                    geom_length_m=1.0,
                    validation=validation,
                    source="astar_raw",
                    guide_source="astar_raw",
                    guide_generation_stage="direct",
                    solver_status="screen",
                )
            feasible = key in strict_feasible
            validation = TransferValidationResult(
                feasible=feasible,
                path_length_m=1.0 if feasible else float("inf"),
                completion_time_s=1.0 if feasible else float("inf"),
                reached_goal=feasible,
                terminal_position_error_m=0.0 if feasible else float("inf"),
                terminal_heading_error_rad=0.0 if feasible else float("inf"),
            )
            return _TransferSelection(
                feasible=feasible,
                path=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float) if feasible else np.zeros((0, 2), dtype=float),
                geom_length_m=1.0 if feasible else float("inf"),
                validation=validation,
                source="direct_dubins" if feasible else "infeasible",
                guide_source="direct_dubins" if feasible else "none",
                guide_generation_stage="direct",
                solver_status="strict" if feasible else "strict_infeasible",
            )

        with patch("paper1.paper2_mvp_planner._edge_transfer_for_index", side_effect=_fake_edge_transfer):
            repaired, _, summary = _repair_patterns_with_dynamic_validation(
                selected,
                pattern_lists,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=None,
                start_heading=None,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=None,
                transfer_eval_mode="strict",
                target_indices=[0, 1, 2],
                max_passes=1,
            )

        repaired_ids = [int(p.pattern_id) for p in repaired]
        self.assertIn(repaired_ids[0], {0, 7})
        self.assertEqual(repaired_ids[1:], [4, 7])
        self.assertEqual(summary["repair_mode"], "joint")
        self.assertTrue(bool(summary["joint_repair_used"]))

    def test_strict_repair_tries_right_side_before_joint_repair(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            strict_single_side_repair_first=True,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})

        def _pattern(cell_id: int, pattern_id: int) -> CandidatePattern:
            x = float(cell_id + pattern_id * 0.1)
            return CandidatePattern(
                cell_id=cell_id,
                pattern_id=pattern_id,
                scan_heading=0.0,
                entry_point=np.array([x, 0.0], dtype=float),
                exit_point=np.array([x, 1.0], dtype=float),
                entry_heading=0.0,
                exit_heading=0.0,
                coverage_path=np.array([[x, 0.0], [x, 1.0]], dtype=float),
                coverage_cost=0.0,
                turn_count=0,
            )

        selected = [_pattern(0, 0), _pattern(1, 0)]
        alt_right = _pattern(1, 9)
        pattern_lists = [[selected[0]], [selected[1], alt_right]]
        call_order: list[str] = []

        def _fake_single_side(*args, **kwargs):
            side = str(kwargs["modify_side"])
            call_order.append(side)
            if side == "right":
                return [selected[0], alt_right]
            return None

        with patch("paper1.paper2_mvp_planner._single_side_repair", side_effect=_fake_single_side):
            with patch("paper1.paper2_mvp_planner._joint_local_repair", side_effect=AssertionError("joint repair should not run")):
                repaired, _, summary = _repair_patterns_with_dynamic_validation(
                    selected,
                    pattern_lists,
                    survey_cfg=survey_cfg,
                    fusion_cfg=fusion_cfg,
                    caches=caches,
                    start_point=None,
                    start_heading=None,
                    obstacles=None,
                    avoidance_config=None,
                    planning_bounds=None,
                    transfer_eval_mode="strict",
                    target_indices=[0, 1],
                    max_passes=1,
                    failed_edge_index=1,
                )

        self.assertEqual(call_order, ["right"])
        self.assertEqual(int(repaired[1].pattern_id), 9)
        self.assertEqual(summary["repair_mode"], "single_side_right")
        self.assertEqual(summary["single_side_repair_success"], "right")
        self.assertFalse(bool(summary["joint_repair_used"]))

    def test_strict_repair_tries_left_side_when_right_side_fails(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            strict_single_side_repair_first=True,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})

        def _pattern(cell_id: int, pattern_id: int) -> CandidatePattern:
            x = float(cell_id + pattern_id * 0.1)
            return CandidatePattern(
                cell_id=cell_id,
                pattern_id=pattern_id,
                scan_heading=0.0,
                entry_point=np.array([x, 0.0], dtype=float),
                exit_point=np.array([x, 1.0], dtype=float),
                entry_heading=0.0,
                exit_heading=0.0,
                coverage_path=np.array([[x, 0.0], [x, 1.0]], dtype=float),
                coverage_cost=0.0,
                turn_count=0,
            )

        left_alt = _pattern(0, 8)
        selected = [_pattern(0, 0), _pattern(1, 0)]
        pattern_lists = [[selected[0], left_alt], [selected[1]]]
        call_order: list[str] = []

        def _fake_single_side(*args, **kwargs):
            side = str(kwargs["modify_side"])
            call_order.append(side)
            if side == "left":
                return [left_alt, selected[1]]
            return None

        with patch("paper1.paper2_mvp_planner._single_side_repair", side_effect=_fake_single_side):
            with patch("paper1.paper2_mvp_planner._joint_local_repair", side_effect=AssertionError("joint repair should not run")):
                repaired, _, summary = _repair_patterns_with_dynamic_validation(
                    selected,
                    pattern_lists,
                    survey_cfg=survey_cfg,
                    fusion_cfg=fusion_cfg,
                    caches=caches,
                    start_point=None,
                    start_heading=None,
                    obstacles=None,
                    avoidance_config=None,
                    planning_bounds=None,
                    transfer_eval_mode="strict",
                    target_indices=[0, 1],
                    max_passes=1,
                    failed_edge_index=1,
                )

        self.assertEqual(call_order, ["right", "left"])
        self.assertEqual(int(repaired[0].pattern_id), 8)
        self.assertEqual(summary["repair_mode"], "single_side_left")
        self.assertEqual(summary["single_side_repair_success"], "left")

    def test_joint_repair_runs_only_after_single_side_repair_fails(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            strict_single_side_repair_first=True,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})

        def _pattern(cell_id: int, pattern_id: int) -> CandidatePattern:
            x = float(cell_id + pattern_id * 0.1)
            return CandidatePattern(
                cell_id=cell_id,
                pattern_id=pattern_id,
                scan_heading=0.0,
                entry_point=np.array([x, 0.0], dtype=float),
                exit_point=np.array([x, 1.0], dtype=float),
                entry_heading=0.0,
                exit_heading=0.0,
                coverage_path=np.array([[x, 0.0], [x, 1.0]], dtype=float),
                coverage_cost=0.0,
                turn_count=0,
            )

        selected = [_pattern(0, 0), _pattern(1, 0)]
        joint_repaired = [_pattern(0, 4), _pattern(1, 6)]
        pattern_lists = [[selected[0], joint_repaired[0]], [selected[1], joint_repaired[1]]]
        call_order: list[str] = []

        def _fake_single_side(*args, **kwargs):
            call_order.append(str(kwargs["modify_side"]))
            return None

        def _fake_joint(*_args, **_kwargs):
            call_order.append("joint")
            return list(joint_repaired)

        with patch("paper1.paper2_mvp_planner._single_side_repair", side_effect=_fake_single_side):
            with patch("paper1.paper2_mvp_planner._joint_local_repair", side_effect=_fake_joint):
                repaired, _, summary = _repair_patterns_with_dynamic_validation(
                    selected,
                    pattern_lists,
                    survey_cfg=survey_cfg,
                    fusion_cfg=fusion_cfg,
                    caches=caches,
                    start_point=None,
                    start_heading=None,
                    obstacles=None,
                    avoidance_config=None,
                    planning_bounds=None,
                    transfer_eval_mode="strict",
                    target_indices=[0, 1],
                    max_passes=1,
                    failed_edge_index=1,
                )

        self.assertEqual(call_order, ["right", "left", "downstream_1", "joint"])
        self.assertEqual([int(p.pattern_id) for p in repaired], [4, 6])
        self.assertEqual(summary["repair_mode"], "joint")
        self.assertTrue(bool(summary["joint_repair_used"]))

    def test_strict_failed_edge_only_repair_does_not_expand_unrelated_cells(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            strict_failed_edge_only_repair=True,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})
        selected = []
        pattern_lists = []
        for cell_id in range(4):
            path = np.array([[float(cell_id), 0.0], [float(cell_id), 1.0]], dtype=float)
            pat = CandidatePattern(
                cell_id=cell_id,
                pattern_id=0,
                scan_heading=0.0,
                entry_point=path[0],
                exit_point=path[-1],
                entry_heading=0.0,
                exit_heading=0.0,
                coverage_path=path,
                coverage_cost=0.0,
                turn_count=0,
            )
            selected.append(pat)
            pattern_lists.append([pat])

        with patch("paper1.paper2_mvp_planner._single_side_repair", return_value=None):
            with patch("paper1.paper2_mvp_planner._joint_local_repair", return_value=None):
                with patch("paper1.paper2_mvp_planner._evaluate_edge_subset", return_value=(True, 0.0, 0.0)):
                    repaired, _, summary = _repair_patterns_with_dynamic_validation(
                        selected,
                        pattern_lists,
                        survey_cfg=survey_cfg,
                        fusion_cfg=fusion_cfg,
                        caches=caches,
                        start_point=None,
                        start_heading=None,
                        obstacles=None,
                        avoidance_config=None,
                        planning_bounds=None,
                        transfer_eval_mode="strict",
                        target_indices=[0, 1, 2, 3],
                        max_passes=1,
                        failed_edge_index=2,
        )

        self.assertEqual([int(p.pattern_id) for p in repaired], [0, 0, 0, 0])
        self.assertEqual(summary["repair_target_indices"], [1, 2, 3])

    def test_strict_repair_beam_width_respects_config(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            strict_repair_beam_width=3,
            strict_local_beam_width=8,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})
        patterns = []
        pattern_lists = []
        for cell_id in range(2):
            base = CandidatePattern(
                cell_id=cell_id,
                pattern_id=0,
                scan_heading=0.0,
                entry_point=np.array([float(cell_id), 0.0], dtype=float),
                exit_point=np.array([float(cell_id), 1.0], dtype=float),
                entry_heading=0.0,
                exit_heading=0.0,
                coverage_path=np.array([[float(cell_id), 0.0], [float(cell_id), 1.0]], dtype=float),
                coverage_cost=0.0,
                turn_count=0,
            )
            patterns.append(base)
            pattern_lists.append([base])
        seen_shortlists: list[int] = []

        def _fake_shortlist(*args, **kwargs):
            seen_shortlists.append(int(kwargs["shortlist_k"]))
            idx = int(args[2])
            return [patterns[idx]]

        with patch("paper1.paper2_mvp_planner._local_candidate_shortlist", side_effect=_fake_shortlist):
            with patch("paper1.paper2_mvp_planner._evaluate_edge_subset", return_value=(True, 1.0, 1.0)):
                repaired = _joint_local_repair(
                    patterns,
                    pattern_lists,
                    [0, 1],
                    survey_cfg=survey_cfg,
                    fusion_cfg=fusion_cfg,
                    caches=caches,
                    start_point=None,
                    start_heading=None,
                    obstacles=None,
                    avoidance_config=None,
                    planning_bounds=None,
                    transfer_eval_mode="strict",
                )

        self.assertIsNotNone(repaired)
        self.assertTrue(seen_shortlists)
        self.assertTrue(all(v == 3 for v in seen_shortlists))

    def test_strict_local_candidate_shortlist_prefilters_with_surrogate_then_screens(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            strict_repair_beam_width=2,
            strict_repair_surrogate_prefilter_multiplier=2,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})

        def _pattern(cell_id: int, pattern_id: int) -> CandidatePattern:
            x = float(pattern_id)
            return CandidatePattern(
                cell_id=cell_id,
                pattern_id=pattern_id,
                scan_heading=0.0,
                entry_point=np.array([x, 0.0], dtype=float),
                exit_point=np.array([x, 1.0], dtype=float),
                entry_heading=0.0,
                exit_heading=0.0,
                coverage_path=np.array([[x, 0.0], [x, 1.0]], dtype=float),
                coverage_cost=0.0,
                turn_count=0,
            )

        fixed = _pattern(0, 0)
        current = _pattern(1, 0)
        patterns = [fixed, current]
        pattern_lists = [[fixed], [_pattern(1, pid) for pid in range(6)]]
        recorded: dict[str, list[int]] = {"surrogate": [], "screen": [], "strict": []}

        def _fake_edge_transfer(trial, edge_idx, **kwargs):
            mode = str(kwargs["transfer_eval_mode"])
            pid = int(trial[1].pattern_id)
            recorded.setdefault(mode, []).append(pid)
            cost = float(pid) + (0.25 if mode == "screen" else 0.0)
            validation = TransferValidationResult(
                feasible=True,
                path_length_m=cost,
                completion_time_s=cost,
                reached_goal=True,
                terminal_position_error_m=0.0,
                terminal_heading_error_rad=0.0,
            )
            return _TransferSelection(
                feasible=True,
                path=np.array([[0.0, 0.0], [cost, 0.0]], dtype=float),
                geom_length_m=cost,
                validation=validation,
                source="mock",
                guide_source="mock",
            )

        with patch("paper1.paper2_mvp_planner._edge_transfer_for_index", side_effect=_fake_edge_transfer):
            shortlist = _local_candidate_shortlist(
                patterns,
                pattern_lists,
                1,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=None,
                start_heading=None,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=None,
                shortlist_k=2,
                transfer_eval_mode="strict",
                edge_indices=[1],
            )

        self.assertFalse(recorded["surrogate"])
        self.assertTrue(recorded["screen"])
        self.assertTrue(all(pid in {0, 1, 2, 3} for pid in recorded["screen"]))
        self.assertFalse(recorded["strict"])
        self.assertGreaterEqual(len(shortlist), 2)
        self.assertEqual(caches.runtime_stats.repair_surrogate_prefilter_count, 4)

    def test_edge_transfer_for_index_uses_selection_cache(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(transfer_mode="cbf_mpc_guided", obstacle_avoidance=False)
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})

        def _pattern(cell_id: int, pattern_id: int, x: float) -> CandidatePattern:
            return CandidatePattern(
                cell_id=cell_id,
                pattern_id=pattern_id,
                scan_heading=0.0,
                entry_point=np.array([x, 0.0], dtype=float),
                exit_point=np.array([x, 1.0], dtype=float),
                entry_heading=0.0,
                exit_heading=0.0,
                coverage_path=np.array([[x, 0.0], [x, 1.0]], dtype=float),
                coverage_cost=0.0,
                turn_count=0,
            )

        patterns = [_pattern(0, 0, 0.0), _pattern(1, 0, 1.0)]
        validation = TransferValidationResult(
            feasible=True,
            path_length_m=1.0,
            completion_time_s=1.0,
            reached_goal=True,
            terminal_position_error_m=0.0,
            terminal_heading_error_rad=0.0,
        )
        selection = _TransferSelection(
            feasible=True,
            path=np.array([[0.0, 1.0], [1.0, 0.0]], dtype=float),
            geom_length_m=1.0,
            validation=validation,
            source="mock",
            guide_source="mock",
        )

        with patch("paper1.paper2_mvp_planner._select_pattern_transition", return_value=selection) as selector_mock:
            first = _edge_transfer_for_index(
                patterns,
                1,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=None,
                start_heading=None,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=None,
                dynamic_validation_enabled=False,
                transfer_eval_mode="screen",
            )
            second = _edge_transfer_for_index(
                patterns,
                1,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=None,
                start_heading=None,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=None,
                dynamic_validation_enabled=False,
                transfer_eval_mode="screen",
            )

        self.assertIs(first, selection)
        self.assertIs(second, selection)
        selector_mock.assert_called_once()
        self.assertEqual(caches.edge_transfer_selection_cache_hits, 1)

    def test_evaluate_edge_subset_uses_repair_cache(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(transfer_mode="cbf_mpc_guided", obstacle_avoidance=False)
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})

        def _pattern(cell_id: int, pattern_id: int) -> CandidatePattern:
            x = float(cell_id + pattern_id * 0.1)
            return CandidatePattern(
                cell_id=cell_id,
                pattern_id=pattern_id,
                scan_heading=0.0,
                entry_point=np.array([x, 0.0], dtype=float),
                exit_point=np.array([x, 1.0], dtype=float),
                entry_heading=0.0,
                exit_heading=0.0,
                coverage_path=np.array([[x, 0.0], [x, 1.0]], dtype=float),
                coverage_cost=0.0,
                turn_count=0,
            )

        patterns = [_pattern(0, 0), _pattern(1, 0)]
        call_counter = {"count": 0}

        def _fake_edge_transfer(*_args, **_kwargs):
            call_counter["count"] += 1
            validation = TransferValidationResult(
                feasible=True,
                path_length_m=1.0,
                completion_time_s=1.0,
                reached_goal=True,
                terminal_position_error_m=0.0,
                terminal_heading_error_rad=0.0,
            )
            return _TransferSelection(
                feasible=True,
                path=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float),
                geom_length_m=1.0,
                validation=validation,
                source="mock",
                guide_source="mock",
            )

        with patch("paper1.paper2_mvp_planner._edge_transfer_for_index", side_effect=_fake_edge_transfer):
            first = _evaluate_edge_subset(
                patterns,
                [1],
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=None,
                start_heading=None,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=None,
                transfer_eval_mode="strict",
            )
            second = _evaluate_edge_subset(
                patterns,
                [1],
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=None,
                start_heading=None,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=None,
                transfer_eval_mode="strict",
            )

        self.assertEqual(first, second)
        self.assertEqual(call_counter["count"], 1)
        self.assertEqual(caches.repair_edge_subset_cache_hits, 1)

    def test_single_side_repair_only_evaluates_affected_edges(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            strict_failed_edge_only_repair=True,
            strict_repair_beam_width=2,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})

        def _pattern(cell_id: int, pattern_id: int) -> CandidatePattern:
            x = float(cell_id + pattern_id * 0.1)
            return CandidatePattern(
                cell_id=cell_id,
                pattern_id=pattern_id,
                scan_heading=0.0,
                entry_point=np.array([x, 0.0], dtype=float),
                exit_point=np.array([x, 1.0], dtype=float),
                entry_heading=0.0,
                exit_heading=0.0,
                coverage_path=np.array([[x, 0.0], [x, 1.0]], dtype=float),
                coverage_cost=0.0,
                turn_count=0,
            )

        patterns = [_pattern(i, 0) for i in range(4)]
        pattern_lists = [
            [patterns[0]],
            [patterns[1]],
            [patterns[2], _pattern(2, 9)],
            [patterns[3]],
        ]
        seen_edges: list[int] = []

        def _fake_edge_transfer(*args, **kwargs):
            seen_edges.append(int(args[1]))
            validation = TransferValidationResult(
                feasible=True,
                path_length_m=1.0,
                completion_time_s=1.0,
                reached_goal=True,
                terminal_position_error_m=0.0,
                terminal_heading_error_rad=0.0,
            )
            return _TransferSelection(
                feasible=True,
                path=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float),
                geom_length_m=1.0,
                validation=validation,
                source="mock",
                guide_source="mock",
            )

        with patch("paper1.paper2_mvp_planner._edge_transfer_for_index", side_effect=_fake_edge_transfer):
            repaired = _single_side_repair(
                patterns,
                pattern_lists,
                2,
                modify_side="right",
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=None,
                start_heading=None,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=None,
                transfer_eval_mode="strict",
            )

        self.assertIsNotNone(repaired)
        self.assertTrue(seen_edges)
        self.assertTrue(all(edge in {2, 3} for edge in seen_edges))

    def test_downstream_single_side_repair_keeps_failed_edge_in_scope(self) -> None:
        survey_cfg = USVSurveyConfig(alpha_v=1.0, alpha_w=1.0, swath_width_b=1.0, window_length_l=2.0)
        fusion_cfg = FusionPlanConfig(
            transfer_mode="cbf_mpc_guided",
            obstacle_avoidance=False,
            strict_failed_edge_only_repair=True,
            strict_repair_beam_width=2,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})

        def _pattern(cell_id: int, pattern_id: int) -> CandidatePattern:
            x = float(cell_id + pattern_id * 0.1)
            return CandidatePattern(
                cell_id=cell_id,
                pattern_id=pattern_id,
                scan_heading=0.0,
                entry_point=np.array([x, 0.0], dtype=float),
                exit_point=np.array([x, 1.0], dtype=float),
                entry_heading=0.0,
                exit_heading=0.0,
                coverage_path=np.array([[x, 0.0], [x, 1.0]], dtype=float),
                coverage_cost=0.0,
                turn_count=0,
            )

        patterns = [_pattern(i, 0) for i in range(4)]
        pattern_lists = [
            [patterns[0]],
            [patterns[1]],
            [patterns[2]],
            [patterns[3], _pattern(3, 9)],
        ]
        seen_edges: list[int] = []

        def _fake_edge_transfer(*args, **kwargs):
            seen_edges.append(int(args[1]))
            validation = TransferValidationResult(
                feasible=True,
                path_length_m=1.0,
                completion_time_s=1.0,
                reached_goal=True,
                terminal_position_error_m=0.0,
                terminal_heading_error_rad=0.0,
            )
            return _TransferSelection(
                feasible=True,
                path=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float),
                geom_length_m=1.0,
                validation=validation,
                source="mock",
                guide_source="mock",
            )

        with patch("paper1.paper2_mvp_planner._edge_transfer_for_index", side_effect=_fake_edge_transfer):
            repaired = _single_side_repair(
                patterns,
                pattern_lists,
                2,
                modify_side="downstream_1",
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=None,
                start_heading=None,
                obstacles=None,
                avoidance_config=None,
                planning_bounds=None,
                transfer_eval_mode="strict",
            )

        self.assertIsNotNone(repaired)
        self.assertTrue(seen_edges)
        self.assertEqual(set(seen_edges), {2, 3})


if __name__ == "__main__":
    unittest.main()
