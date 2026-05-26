from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import product
import time
from typing import Dict, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np

from .cbf_mpc_connector import CBFMPCConfig, CBFMPCConnectorResult, build_cbf_mpc_guided_connector
from .dubins_smoothing import DubinsSmoothingConfig, build_curvature_limited_connector, smooth_open_polyline_dubins
from .fusion_config import FusionPlanConfig, USVSurveyConfig
from .obstacle_avoidance import (
    AvoidanceConfig,
    ObstacleQueryCache,
    PathClearanceReport,
    TransferCandidatePath,
    TransferSearchPolicy,
    _string_pull,
    build_obstacle_query_cache,
    build_transfer_candidates,
    compute_bounds_from_points,
    obstacles_to_polygons,
    path_clearance_report,
    segment_collides_inflated,
)
from .paper2_candidate_patterns import CandidatePattern, generate_candidate_patterns_mvp
from .paper2_ordering import (
    MacroVisitOrder,
    build_initial_macro_order_nearest_neighbor,
    improve_order_two_opt_macro,
)
from .paper2_tour_solution import TourSolution
from .partitioning import PartitionResult
from .polygon_cells import ConvexCell
from .tracking6dof import TransferValidationResult, evaluate_open_transfer_path
from .trajectory_generation import Trajectory2D


@dataclass(frozen=True)
class SingleUSVMVPPlan:
    trajectory: Trajectory2D
    solution: TourSolution


@dataclass
class _PlannerRuntimeStats:
    pattern_generation_calls: int = 0
    pattern_generation_s: float = 0.0
    surrogate_search_calls: int = 0
    surrogate_search_s: float = 0.0
    geometry_search_calls: int = 0
    geometry_search_s: float = 0.0
    connectivity_augmentation_events: int = 0
    connectivity_augmentation_s: float = 0.0
    search_stage_calls: int = 0
    search_stage_s: float = 0.0
    final_strict_finalize_calls: int = 0
    final_strict_finalize_s: float = 0.0
    local_repair_calls: int = 0
    local_repair_s: float = 0.0
    surrogate_edge_evals: int = 0
    guide_edge_evals: int = 0
    screen_edge_evals: int = 0
    strict_edge_evals: int = 0
    cbf_calls: int = 0
    cbf_s: float = 0.0
    sixdof_calls: int = 0
    sixdof_s: float = 0.0
    obstacle_query_cache_builds: int = 0
    repair_surrogate_prefilter_count: int = 0


@dataclass
class _PlannerCaches:
    pattern_cache: Dict[Tuple[int, bool, int], List[CandidatePattern]] = field(default_factory=dict)
    connector_cache: Dict[tuple[object, ...], List[TransferCandidatePath]] = field(default_factory=dict)
    dynamic_eval_cache: Dict[tuple[object, ...], TransferValidationResult] = field(default_factory=dict)
    strict_eval_cache: Dict[tuple[object, ...], TransferValidationResult] = field(default_factory=dict)
    cbf_connector_cache: Dict[tuple[object, ...], CBFMPCConnectorResult] = field(default_factory=dict)
    obstacle_query_caches: Dict[tuple[object, ...], ObstacleQueryCache] = field(default_factory=dict)
    repair_shortlist_cache: Dict[tuple[object, ...], List[CandidatePattern]] = field(default_factory=dict)
    repair_edge_subset_cache: Dict[tuple[object, ...], tuple[bool, float, float]] = field(default_factory=dict)
    edge_profile_cache: Dict[tuple[object, ...], _EdgeSearchProfile] = field(default_factory=dict)
    clearance_report_cache: Dict[tuple[object, ...], PathClearanceReport] = field(default_factory=dict)
    edge_transfer_selection_cache: Dict[tuple[object, ...], _TransferSelection] = field(default_factory=dict)
    transfer_cache_hits: int = 0
    dynamic_eval_cache_hits: int = 0
    strict_eval_cache_hits: int = 0
    cbf_cache_hits: int = 0
    repair_shortlist_cache_hits: int = 0
    repair_edge_subset_cache_hits: int = 0
    edge_profile_cache_hits: int = 0
    clearance_report_cache_hits: int = 0
    edge_transfer_selection_cache_hits: int = 0
    runtime_stats: _PlannerRuntimeStats = field(default_factory=_PlannerRuntimeStats)


@dataclass(frozen=True)
class _TransferSelection:
    feasible: bool
    path: np.ndarray
    geom_length_m: float
    validation: TransferValidationResult
    source: str
    guide_source: str = "none"
    portal_point: Optional[np.ndarray] = None
    portal_clearance_m: float = float("inf")
    guide_generation_stage: str = "direct"
    solver_status: str = "none"
    max_slack: float = 0.0
    qp_steps: int = 0
    solve_time_s: float = 0.0
    avg_linearization_iters: float = 0.0
    source_path_index: Optional[int] = None
    target_path_index: Optional[int] = None
    source_trim_distance_m: float = 0.0
    target_trim_distance_m: float = 0.0
    short_turn_passthrough_blocked: bool = False
    corridor_input_guide_source: str = "none"
    corridor_centerline_smoothed: bool = False
    corridor_trim_distance_m: float = 0.0
    orbit_used: bool = False
    orbit_direction: str = "none"
    orbit_center: Optional[np.ndarray] = None
    orbit_sweep_rad: float = 0.0
    orbit_base_source: str = "none"
    orbit_prefix_end_index: Optional[int] = None


@dataclass(frozen=True)
class _CorridorRefinementResult:
    path: np.ndarray
    refined_source: str
    guide_generation_stage: str
    input_guide_source: str
    centerline_smoothed: bool
    trim_distance_m: float
    orbit_prefix_end_index: Optional[int] = None


@dataclass(frozen=True)
class _PatternDPResult:
    patterns: List[CandidatePattern]
    transfer_paths: List[np.ndarray]
    transfer_selections: List[_TransferSelection]
    transfer_cost: float
    dynamic_validation_relaxed: bool = False
    reachable_pattern_counts: List[int] = field(default_factory=list)


class _PatternDPFailure(RuntimeError):
    def __init__(self, *, stage: str, reachable_pattern_counts: Sequence[int]):
        self.stage = str(stage)
        self.reachable_pattern_counts = [int(v) for v in reachable_pattern_counts]
        super().__init__(
            "No feasible pattern chain found for the current cell order during "
            f"{self.stage}; reachable_pattern_counts={self.reachable_pattern_counts}"
        )


class _StrictTransferFailure(RuntimeError):
    def __init__(self, *, edge_index: int, from_cell: Optional[int], to_cell: int):
        self.edge_index = int(edge_index)
        self.from_cell = None if from_cell is None else int(from_cell)
        self.to_cell = int(to_cell)
        edge_label = f"start->{self.to_cell}" if self.from_cell is None else f"{self.from_cell}->{self.to_cell}"
        super().__init__(f"No strict dynamically feasible connector found for edge {edge_label}.")


TransferEvalMode = Literal["surrogate", "geometry", "screen", "strict"]
_HandoffStateTuple = tuple[Optional[int], np.ndarray, Optional[float], float]
_TargetHandoffStateTuple = tuple[int, np.ndarray, float, float]


@dataclass(frozen=True)
class _EdgeSearchProfile:
    distance_m: float
    heading_delta_rad: float
    short_turn: bool
    straight_blocked: bool
    likely_bottleneck: bool


def _pattern_budget_per_family(
    fusion_cfg: FusionPlanConfig,
    *,
    endpoint_relaxed: bool,
    budget_override: Optional[int] = None,
) -> int:
    if budget_override is not None:
        return max(1, int(budget_override))
    if not endpoint_relaxed:
        return max(1, int(fusion_cfg.base_pattern_budget_per_family))
    if str(fusion_cfg.planner_speed_mode) == "strict_full":
        return max(8, int(fusion_cfg.relaxed_pattern_budget_per_family))
    return max(
        max(1, int(fusion_cfg.base_pattern_budget_per_family)),
        int(fusion_cfg.relaxed_pattern_budget_per_family),
    )


def _pattern_cache_key(cell_id: int, *, endpoint_relaxed: bool, budget_per_family: int) -> Tuple[int, bool, int]:
    return (int(cell_id), bool(endpoint_relaxed), max(1, int(budget_per_family)))


def _load_pattern_list(
    cell: ConvexCell,
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    endpoint_relaxed: bool,
    budget_override: Optional[int],
) -> List[CandidatePattern]:
    budget_per_family = _pattern_budget_per_family(
        fusion_cfg,
        endpoint_relaxed=endpoint_relaxed,
        budget_override=budget_override,
    )
    key = _pattern_cache_key(int(cell.id), endpoint_relaxed=endpoint_relaxed, budget_per_family=budget_per_family)
    cached = caches.pattern_cache.get(key)
    if cached is None:
        t0 = time.perf_counter()
        cached = list(
            generate_candidate_patterns_mvp(
                cell,
                survey_cfg,
                strict_intracell_turns=bool(fusion_cfg.strict_intracell_turns),
                endpoint_relaxed_patterns=bool(endpoint_relaxed and fusion_cfg.endpoint_relaxed_patterns),
                base_pattern_budget_per_family=max(1, int(fusion_cfg.base_pattern_budget_per_family)),
                relaxed_pattern_budget_per_family=budget_per_family,
                handoff_window_enabled=bool(fusion_cfg.handoff_window_enabled),
                handoff_samples_per_side=max(1, int(fusion_cfg.handoff_samples_per_side)),
                handoff_max_trim_radius_scale=max(float(fusion_cfg.handoff_max_trim_radius_scale), 0.0),
            )
        )
        caches.pattern_cache[key] = cached
        caches.runtime_stats.pattern_generation_calls += 1
        caches.runtime_stats.pattern_generation_s += time.perf_counter() - t0
    return cached


def _build_pattern_lists(
    cell_order: Sequence[int],
    by_id: Dict[int, ConvexCell],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    endpoint_relaxed_cells: Set[int],
    budget_overrides: Dict[int, int],
) -> List[List[CandidatePattern]]:
    pattern_lists: List[List[CandidatePattern]] = []
    for cell_id in cell_order:
        cell = by_id[int(cell_id)]
        cached = _load_pattern_list(
            cell,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            caches=caches,
            endpoint_relaxed=int(cell_id) in endpoint_relaxed_cells,
            budget_override=budget_overrides.get(int(cell_id)),
        )
        if not cached:
            raise RuntimeError(f"No candidate patterns generated for cell {cell_id}.")
        pattern_lists.append(list(cached))
    return pattern_lists


def _cells_to_connectivity_augment(
    cell_order: Sequence[int],
    reachable_pattern_counts: Sequence[int],
    *,
    already_augmented: Set[int],
) -> List[int]:
    zero_idx = next((idx for idx, count in enumerate(reachable_pattern_counts) if int(count) <= 0), None)
    if zero_idx is None:
        return []
    target_indices = [zero_idx]
    if zero_idx > 0:
        target_indices.append(zero_idx - 1)
    out: List[int] = []
    for idx in target_indices:
        cell_id = int(cell_order[idx])
        if cell_id not in already_augmented:
            out.append(cell_id)
    return out


def _cells_near_first_disconnect(
    cell_order: Sequence[int],
    reachable_pattern_counts: Sequence[int],
) -> List[int]:
    zero_idx = next((idx for idx, count in enumerate(reachable_pattern_counts) if int(count) <= 0), None)
    if zero_idx is None:
        return []
    target_indices = [zero_idx]
    if zero_idx > 0:
        target_indices.append(zero_idx - 1)
    return [int(cell_order[idx]) for idx in target_indices]


def optimize_partition_paths_mvp(
    cells: Sequence[ConvexCell],
    partition: PartitionResult,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    *,
    start_points: Optional[Sequence[np.ndarray]] = None,
    obstacles: Optional[Sequence[object]] = None,
) -> List[SingleUSVMVPPlan]:
    by_id: Dict[int, ConvexCell] = {int(c.id): c for c in cells}
    k = len(partition.node_sets)
    out: List[SingleUSVMVPPlan] = []
    traj_version = _planner_traj_version(survey_cfg)
    avoid_cfg = _avoidance_config(survey_cfg, fusion_cfg)
    bounds = compute_bounds_from_points(
        [np.asarray(c.vertices, dtype=float) for c in cells],
        None,
        padding=0.0,
    )
    for sid in range(k):
        node_ids = sorted(int(i) for i in partition.node_sets[sid])
        cell_seq = [by_id[i] for i in node_ids if i in by_id]
        start = None if start_points is None or sid >= len(start_points) else np.asarray(start_points[sid], dtype=float)
        order = build_initial_macro_order_nearest_neighbor(cell_seq, start_point=start)
        order = improve_order_two_opt_macro(
            order,
            cell_seq,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            start_point=start,
            obstacles=obstacles,
            avoidance_config=avoid_cfg,
            planning_bounds=bounds,
        )
        caches = _PlannerCaches(pattern_cache={}, connector_cache={}, dynamic_eval_cache={}, cbf_connector_cache={})
        try:
            solution = _assemble_tour_dp(
                order,
                by_id,
                survey_cfg,
                fusion_cfg,
                caches=caches,
                start_point=start,
                obstacles=obstacles,
                avoidance_config=avoid_cfg,
                planning_bounds=bounds,
            )
        except RuntimeError as exc:
            raise RuntimeError(
                f"Single-USV MVP planning failed for sid={sid}, cell_order={order.cell_ids}: {exc}"
            ) from exc
        traj = Trajectory2D(
            points=np.asarray(solution.full_path, dtype=float),
            turn_count_alg3=sum(int(len(tp) > 1) for tp in solution.transfer_paths),
            traj_version=traj_version,
        )
        out.append(SingleUSVMVPPlan(trajectory=traj, solution=solution))
    return out


def _planner_traj_version(survey_cfg: USVSurveyConfig) -> str:
    turn_radius = survey_cfg.turn_radius_min
    if turn_radius is not None and float(turn_radius) > 0.0:
        return "paper2_mvp_v3_intracell_dubins"
    return "paper2_mvp_v2"


def _avoidance_config(
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    *,
    stage: TransferEvalMode = "strict",
) -> AvoidanceConfig:
    b_eff = max(float(survey_cfg.effective_swath_width()), 1e-9)
    inflation = (
        float(fusion_cfg.obstacle_inflation_m)
        if fusion_cfg.obstacle_inflation_m is not None
        else max(0.5, 0.25 * b_eff)
    )
    grid = (
        float(fusion_cfg.astar_grid_resolution_m)
        if fusion_cfg.astar_grid_resolution_m is not None
        else max(0.25, min(1.0, 0.25 * b_eff))
    )
    sample_ds = max(0.1, min(0.5 * grid, 0.5 * inflation))
    primitive_step = max(float(fusion_cfg.hybrid_primitive_step_m), 0.5 * grid, 0.1)
    cfg = AvoidanceConfig(
        inflation=max(float(inflation), 0.0),
        grid_resolution=max(float(grid), 1e-3),
        sample_ds=sample_ds,
        bounds_padding=max(float(inflation), float(grid), 0.0),
        heading_bins=max(8, int(fusion_cfg.hybrid_heading_bins)),
        primitive_step_m=primitive_step,
        max_expansions=max(1, int(fusion_cfg.hybrid_max_expansions)),
        astar_max_expansions=max(1, int(fusion_cfg.hybrid_max_expansions)),
        candidate_budget=max(1, int(fusion_cfg.transfer_candidate_budget)),
        family_early_stop=bool(fusion_cfg.screen_family_early_stop),
        portal_enabled=bool(fusion_cfg.portal_enabled),
        portal_candidate_limit=max(1, int(fusion_cfg.portal_candidate_limit)),
        portal_endpoint_margin_m=max(float(fusion_cfg.portal_endpoint_margin_m), 0.0),
        orbit_reorientation_enabled=bool(fusion_cfg.orbit_reorientation_enabled),
        orbit_coarse_to_fine=bool(fusion_cfg.orbit_coarse_to_fine),
        orbit_coarse_sweep_step_rad=max(float(fusion_cfg.orbit_coarse_sweep_step_rad), 1e-3),
        orbit_max_sweep_rad=max(float(fusion_cfg.orbit_max_sweep_rad), 0.0),
        orbit_sweep_step_rad=max(float(fusion_cfg.orbit_sweep_step_rad), 1e-3),
        orbit_max_trials_per_direction=max(1, int(fusion_cfg.orbit_max_trials_per_direction)),
        orbit_candidate_limit=max(0, int(fusion_cfg.orbit_candidate_limit)),
    )
    if stage == "screen":
        return replace(
            cfg,
            heading_bins=max(8, int(fusion_cfg.screen_hybrid_heading_bins)),
            max_expansions=max(1, int(fusion_cfg.screen_hybrid_max_expansions)),
            astar_max_expansions=max(1, int(fusion_cfg.screen_astar_max_expansions)),
            candidate_budget=max(1, int(fusion_cfg.screen_transfer_candidate_budget)),
            family_early_stop=bool(fusion_cfg.screen_family_early_stop),
        )
    return cfg


def _cbf_mpc_config(survey_cfg: USVSurveyConfig, fusion_cfg: FusionPlanConfig) -> CBFMPCConfig:
    return CBFMPCConfig(
        horizon=max(4, int(fusion_cfg.cbf_mpc_horizon)),
        dt=max(float(fusion_cfg.cbf_mpc_dt), 1e-3),
        u_des=max(float(survey_cfg.alpha_v), 1e-6),
        yaw_rate_limit=max(float(survey_cfg.alpha_w), 1e-6),
        a_max=max(float(fusion_cfg.cbf_mpc_a_max), 1e-6),
        turn_radius_min=float(survey_cfg.resolved_turn_radius()),
        cbf_alpha=max(float(fusion_cfg.cbf_alpha), 1e-6),
        slack_weight=max(float(fusion_cfg.cbf_slack_weight), 1.0),
        terminal_pos_weight=max(float(fusion_cfg.cbf_terminal_pos_weight), 1.0),
        terminal_heading_weight=max(float(fusion_cfg.cbf_terminal_heading_weight), 1.0),
        guide_resample_ds=max(float(fusion_cfg.cbf_guide_resample_ds), 1e-3),
        solver_name=str(fusion_cfg.cbf_solver_name),
        max_linearization_iters=max(1, int(fusion_cfg.cbf_max_linearization_iters)),
        short_turn_length_factor=max(float(fusion_cfg.short_turn_length_factor), 0.0),
        short_turn_heading_threshold_rad=max(float(fusion_cfg.short_turn_heading_threshold_rad), 0.0),
    )


def _search_stage_mode(fusion_cfg: FusionPlanConfig) -> TransferEvalMode:
    return "strict" if str(fusion_cfg.planner_speed_mode) == "strict_full" else "screen"


def _first_dp_stage_mode(fusion_cfg: FusionPlanConfig) -> TransferEvalMode:
    if (
        bool(fusion_cfg.geometry_surrogate_only)
        and bool(fusion_cfg.transfer_dynamic_validation)
        and str(fusion_cfg.planner_speed_mode) == "fast_search_strict_finalize"
    ):
        return "surrogate"
    return "geometry"


def _record_dp_stage_runtime(
    caches: _PlannerCaches,
    *,
    transfer_eval_mode: TransferEvalMode,
    dt: float,
) -> None:
    if transfer_eval_mode == "surrogate":
        caches.runtime_stats.surrogate_search_calls += 1
        caches.runtime_stats.surrogate_search_s += float(dt)
    elif transfer_eval_mode == "geometry":
        caches.runtime_stats.geometry_search_calls += 1
        caches.runtime_stats.geometry_search_s += float(dt)
    else:
        caches.runtime_stats.search_stage_calls += 1
        caches.runtime_stats.search_stage_s += float(dt)


def _local_repair_indices(num_patterns: int, edge_index: int, radius: int) -> List[int]:
    base: Set[int] = {max(0, min(num_patterns - 1, int(edge_index)))}
    if int(edge_index) > 0:
        base.add(int(edge_index) - 1)
    out: Set[int] = set()
    rr = max(0, int(radius))
    for idx in base:
        for j in range(max(0, idx - rr), min(num_patterns - 1, idx + rr) + 1):
            out.add(j)
    return sorted(out)


def _strict_repair_beam_width(fusion_cfg: FusionPlanConfig) -> int:
    configured = int(getattr(fusion_cfg, "strict_repair_beam_width", fusion_cfg.strict_local_beam_width))
    fallback = int(getattr(fusion_cfg, "strict_local_beam_width", configured))
    return max(2, configured if configured > 0 else fallback)


def _strict_repair_target_indices(
    num_patterns: int,
    edge_index: int,
    *,
    fusion_cfg: FusionPlanConfig,
) -> List[int]:
    if num_patterns <= 0:
        return []
    edge_idx = max(0, min(num_patterns - 1, int(edge_index)))
    if bool(fusion_cfg.strict_failed_edge_only_repair):
        indices = {edge_idx}
        if edge_idx > 0:
            indices.add(edge_idx - 1)
        downstream_cells = max(0, int(getattr(fusion_cfg, "strict_failed_edge_downstream_cells", 0)))
        for offset in range(1, downstream_cells + 1):
            down_idx = edge_idx + offset
            if down_idx < num_patterns:
                indices.add(down_idx)
        return sorted(indices)
    return _local_repair_indices(
        num_patterns,
        edge_idx,
        radius=max(0, int(fusion_cfg.strict_finalize_local_repair_radius)),
    )


def _affected_edges_for_pattern_indices(num_patterns: int, pattern_indices: Sequence[int]) -> List[int]:
    return sorted(
        {
            edge
            for idx in {int(v) for v in pattern_indices if 0 <= int(v) < num_patterns}
            for edge in (idx, idx + 1)
            if 0 <= edge < num_patterns
        }
    )


def _pattern_identity(pattern: CandidatePattern) -> tuple[int, int, str]:
    return (
        int(pattern.cell_id),
        int(pattern.pattern_id),
        str(getattr(pattern, "variant_kind", "base")),
    )


def _edge_context_pattern_indices(num_patterns: int, edge_indices: Sequence[int]) -> List[int]:
    out: set[int] = set()
    for edge in {int(v) for v in edge_indices if 0 <= int(v) < num_patterns}:
        out.add(int(edge))
        if edge > 0:
            out.add(int(edge - 1))
    return sorted(out)


def _repair_context_signature(
    patterns: Sequence[CandidatePattern],
    edge_indices: Sequence[int],
) -> tuple[tuple[int, int, str], ...]:
    return tuple(
        _pattern_identity(patterns[idx])
        for idx in _edge_context_pattern_indices(len(patterns), edge_indices)
    )


def _obstacle_cache_key(
    obstacles: Sequence[object] | None,
    *,
    bounds: tuple[float, float, float, float],
    config: AvoidanceConfig,
) -> tuple[object, ...]:
    polys = obstacles_to_polygons(obstacles)
    verts_sig = tuple(
        tuple(int(round(float(v) * 1e6)) for v in np.asarray(obs.vertices, dtype=float).reshape(-1))
        for obs in polys
    )
    return (
        tuple(int(round(float(v) * 1e6)) for v in bounds),
        int(round(float(config.grid_resolution) * 1e6)),
        int(round(float(config.inflation) * 1e6)),
        verts_sig,
    )


def _get_obstacle_query_cache(
    caches: _PlannerCaches,
    *,
    obstacles: Optional[Sequence[object]],
    bounds: tuple[float, float, float, float],
    config: AvoidanceConfig,
) -> Optional[ObstacleQueryCache]:
    if not obstacles:
        return None
    if not (bool(config.precomputed_occupancy_enabled) or bool(config.los_cache_enabled)):
        return None
    key = _obstacle_cache_key(obstacles, bounds=bounds, config=config)
    cached = caches.obstacle_query_caches.get(key)
    if cached is not None:
        return cached
    built = build_obstacle_query_cache(obstacles, bounds=bounds, config=config)
    if built is None:
        return None
    caches.obstacle_query_caches[key] = built
    caches.runtime_stats.obstacle_query_cache_builds += 1
    return built


def _aggregate_obstacle_cache_hits(caches: _PlannerCaches) -> tuple[int, int]:
    occupancy_hits = 0
    los_hits = 0
    for cache in caches.obstacle_query_caches.values():
        occupancy_hits += int(getattr(cache, "occupancy_cache_hits", 0))
        los_hits += int(getattr(cache, "los_cache_hits", 0))
    return int(occupancy_hits), int(los_hits)


def _rounded_point_key(point: np.ndarray) -> tuple[int, int]:
    p = np.asarray(point, dtype=float).reshape(2)
    return int(round(float(p[0]) * 1e6)), int(round(float(p[1]) * 1e6))


def _rounded_heading_key(heading: Optional[float]) -> object:
    return None if heading is None else int(round(float(heading) * 1e6))


def _path_signature(points: np.ndarray) -> tuple[int, ...]:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    return tuple(int(round(float(v) * 1e6)) for v in pts.reshape(-1))


def _clearance_report_cache_key(
    path: np.ndarray,
    *,
    avoidance_config: Optional[AvoidanceConfig],
) -> tuple[object, ...]:
    cfg = avoidance_config or AvoidanceConfig()
    return (
        _path_signature(path),
        int(round(float(cfg.inflation) * 1e6)),
        int(round(float(cfg.sample_ds) * 1e6)),
    )


def _edge_profile_cache_key(
    prev_point: np.ndarray,
    prev_heading: Optional[float],
    next_point: np.ndarray,
    next_heading: Optional[float],
) -> tuple[object, ...]:
    return (
        _rounded_point_key(prev_point),
        _rounded_heading_key(prev_heading),
        _rounded_point_key(next_point),
        _rounded_heading_key(next_heading),
    )


def _planning_bounds_key(
    planning_bounds: Optional[tuple[float, float, float, float]],
) -> object:
    if planning_bounds is None:
        return None
    return tuple(int(round(float(v) * 1e6)) for v in planning_bounds)


def _edge_transfer_selection_cache_key(
    patterns: Sequence[CandidatePattern],
    idx: int,
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    start_point: Optional[np.ndarray],
    start_heading: Optional[float],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    dynamic_validation_enabled: bool,
    transfer_eval_mode: TransferEvalMode,
) -> tuple[object, ...]:
    edge_idx = int(idx)
    if edge_idx == 0:
        context = (
            None,
            _pattern_identity(patterns[edge_idx]),
            None if start_point is None else _rounded_point_key(start_point),
            _rounded_heading_key(start_heading),
        )
    else:
        context = (
            _pattern_identity(patterns[edge_idx - 1]),
            _pattern_identity(patterns[edge_idx]),
        )
    return (
        edge_idx,
        context,
        str(fusion_cfg.transfer_mode),
        int(round(float(survey_cfg.resolved_turn_radius()) * 1e6)),
        _planning_bounds_key(planning_bounds),
        avoidance_config or AvoidanceConfig(),
        bool(dynamic_validation_enabled),
        str(transfer_eval_mode),
    )


def _strict_repair_prefilter_count(fusion_cfg: FusionPlanConfig, shortlist_k: int) -> int:
    mult = max(1, int(getattr(fusion_cfg, "strict_repair_surrogate_prefilter_multiplier", 2)))
    return max(1, int(shortlist_k)) * mult


def _repair_surrogate_edge_score(
    prev_point: np.ndarray,
    prev_heading: Optional[float],
    next_point: np.ndarray,
    next_heading: Optional[float],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
) -> tuple[float, float]:
    profile = _edge_search_profile(
        prev_point,
        prev_heading,
        next_point,
        next_heading,
        survey_cfg=survey_cfg,
        fusion_cfg=fusion_cfg,
        caches=caches,
        obstacles=obstacles,
        avoidance_config=avoidance_config,
        planning_bounds=planning_bounds,
    )
    turn_radius = max(float(survey_cfg.resolved_turn_radius()), 1e-6)
    score = float(profile.distance_m)
    score += 0.35 * turn_radius * min(float(profile.heading_delta_rad), np.pi) / np.pi
    if profile.short_turn:
        score += 0.75 * turn_radius
    if profile.straight_blocked:
        score += 4.0 * turn_radius
    if profile.likely_bottleneck:
        score += 1.0 * turn_radius
    return float(score), float(profile.distance_m)


def _repair_surrogate_candidate_score(
    patterns: Sequence[CandidatePattern],
    idx: int,
    cand: CandidatePattern,
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    start_point: Optional[np.ndarray],
    start_heading: Optional[float],
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    edge_indices: Optional[Set[int]],
) -> tuple[float, float]:
    score_total = float(cand.coverage_cost)
    geom_total = 0.0

    def _edge_is_relevant(edge_idx: int) -> bool:
        return edge_indices is None or int(edge_idx) in edge_indices

    if idx == 0:
        if start_point is not None and _edge_is_relevant(0):
            edge_score, edge_geom = _repair_surrogate_edge_score(
                np.asarray(start_point, dtype=float).reshape(2),
                start_heading,
                cand.entry_point,
                cand.entry_heading,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
            )
            score_total += edge_score
            geom_total += edge_geom
    elif _edge_is_relevant(idx):
        prev = patterns[idx - 1]
        edge_score, edge_geom = _repair_surrogate_edge_score(
            prev.exit_point,
            prev.exit_heading,
            cand.entry_point,
            cand.entry_heading,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            caches=caches,
            obstacles=obstacles,
            avoidance_config=avoidance_config,
            planning_bounds=planning_bounds,
        )
        score_total += edge_score
        geom_total += edge_geom

    if idx + 1 < len(patterns) and _edge_is_relevant(idx + 1):
        nxt = patterns[idx + 1]
        edge_score, edge_geom = _repair_surrogate_edge_score(
            cand.exit_point,
            cand.exit_heading,
            nxt.entry_point,
            nxt.entry_heading,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            caches=caches,
            obstacles=obstacles,
            avoidance_config=avoidance_config,
            planning_bounds=planning_bounds,
        )
        score_total += edge_score
        geom_total += edge_geom

    return float(score_total), float(geom_total)


def _evaluate_edge_subset(
    patterns: Sequence[CandidatePattern],
    edge_indices: Sequence[int],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    start_point: Optional[np.ndarray],
    start_heading: Optional[float],
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    transfer_eval_mode: TransferEvalMode,
) -> tuple[bool, float, float]:
    cache_key = (
        tuple(sorted({int(edge) for edge in edge_indices if 0 <= int(edge) < len(patterns)})),
        tuple(
            _pattern_identity(patterns[idx])
            for idx in _edge_context_pattern_indices(len(patterns), edge_indices)
        ),
        str(transfer_eval_mode),
    )
    cached = caches.repair_edge_subset_cache.get(cache_key)
    if cached is not None:
        caches.repair_edge_subset_cache_hits += 1
        return cached
    geom_cost = 0.0
    time_cost = 0.0
    for edge_idx in sorted({int(edge) for edge in edge_indices if 0 <= int(edge) < len(patterns)}):
        sel = _edge_transfer_for_index(
            patterns,
            edge_idx,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            caches=caches,
            start_point=start_point,
            start_heading=start_heading,
            obstacles=obstacles,
            avoidance_config=avoidance_config,
            planning_bounds=planning_bounds,
            dynamic_validation_enabled=transfer_eval_mode == "strict",
            transfer_eval_mode=transfer_eval_mode,
        )
        if not sel.feasible:
            result = (False, float("inf"), float("inf"))
            caches.repair_edge_subset_cache[cache_key] = result
            return result
        geom_cost += float(sel.geom_length_m)
        time_cost += float(sel.validation.completion_time_s)
    result = (True, float(geom_cost), float(time_cost))
    caches.repair_edge_subset_cache[cache_key] = result
    return result


def _default_repair_summary() -> dict[str, object]:
    return {
        "repair_mode": "none",
        "repair_edge_index": None,
        "repair_target_indices": [],
        "repair_attempt_counts": {
            "single_side": 0,
            "joint": 0,
            "sweep": 0,
        },
        "single_side_repair_success": None,
        "joint_repair_used": False,
    }


def _assemble_tour_dp(
    order: MacroVisitOrder,
    by_id: Dict[int, ConvexCell],
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    *,
    caches: _PlannerCaches,
    start_point: Optional[np.ndarray] = None,
    obstacles: Optional[Sequence[object]] = None,
    avoidance_config: Optional[AvoidanceConfig] = None,
    planning_bounds: Optional[tuple[float, float, float, float]] = None,
) -> TourSolution:
    cell_order = list(order.cell_ids)
    speed_mode = str(fusion_cfg.planner_speed_mode)
    initial_dp_stage = _first_dp_stage_mode(fusion_cfg)
    endpoint_relaxed_cells: Set[int] = set()
    pattern_budget_overrides: Dict[int, int] = {}
    base_budget = max(1, int(fusion_cfg.base_pattern_budget_per_family))
    relaxed_budget = max(base_budget, int(fusion_cfg.relaxed_pattern_budget_per_family))
    local_retry_budget = max(relaxed_budget, 8 if speed_mode != "strict_full" else relaxed_budget)
    pattern_lists = _build_pattern_lists(
        cell_order,
        by_id,
        survey_cfg=survey_cfg,
        fusion_cfg=fusion_cfg,
        caches=caches,
        endpoint_relaxed_cells=endpoint_relaxed_cells,
        budget_overrides=pattern_budget_overrides,
    )
    geometry_reachable_counts: List[int] = []
    while True:
        try:
            geometry_dp = _solve_pattern_dp(
                pattern_lists,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=start_point,
                start_heading=None,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
                dynamic_validation_enabled=False,
                transfer_eval_mode=initial_dp_stage,
            )
            geometry_reachable_counts = list(geometry_dp.reachable_pattern_counts)
            break
        except _PatternDPFailure as exc:
            geometry_reachable_counts = list(exc.reachable_pattern_counts)
            if initial_dp_stage == "surrogate":
                raise
            if not bool(fusion_cfg.connectivity_augment_on_demand and fusion_cfg.endpoint_relaxed_patterns):
                raise
            augment_cells = _cells_to_connectivity_augment(
                cell_order,
                geometry_reachable_counts,
                already_augmented=endpoint_relaxed_cells,
            )
            rebudget_cells: List[int] = []
            if not augment_cells and speed_mode != "strict_full":
                for cell_id in _cells_near_first_disconnect(cell_order, geometry_reachable_counts):
                    if cell_id not in endpoint_relaxed_cells:
                        continue
                    current_budget = int(pattern_budget_overrides.get(cell_id, relaxed_budget))
                    if current_budget < local_retry_budget:
                        rebudget_cells.append(int(cell_id))
            if not augment_cells and not rebudget_cells:
                raise
            aug_t0 = time.perf_counter()
            if augment_cells:
                endpoint_relaxed_cells.update(int(cid) for cid in augment_cells)
            for cell_id in augment_cells:
                pattern_budget_overrides[int(cell_id)] = max(
                    int(pattern_budget_overrides.get(int(cell_id), relaxed_budget)),
                    int(relaxed_budget),
                )
            for cell_id in rebudget_cells:
                pattern_budget_overrides[int(cell_id)] = max(
                    int(pattern_budget_overrides.get(int(cell_id), relaxed_budget)),
                    int(local_retry_budget),
                )
            pattern_lists = _build_pattern_lists(
                cell_order,
                by_id,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                endpoint_relaxed_cells=endpoint_relaxed_cells,
                budget_overrides=pattern_budget_overrides,
            )
            caches.runtime_stats.connectivity_augmentation_events += 1
            caches.runtime_stats.connectivity_augmentation_s += time.perf_counter() - aug_t0
    dynamic_validation_relaxed = False
    repair_summary = _default_repair_summary()
    selected_patterns = list(geometry_dp.patterns)
    if fusion_cfg.transfer_dynamic_validation:
        dynamic_dp = _try_dynamic_pattern_dp(
            pattern_lists,
            reference_patterns=geometry_dp.patterns,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            caches=caches,
            start_point=start_point,
            start_heading=None,
            obstacles=obstacles,
            avoidance_config=avoidance_config,
            planning_bounds=planning_bounds,
            search_mode=_search_stage_mode(fusion_cfg),
        )
        if dynamic_dp is not None:
            selected_patterns = list(dynamic_dp.patterns)
        elif speed_mode == "strict_full":
            selected_patterns, repaired, repair_summary = _repair_patterns_with_dynamic_validation(
                selected_patterns,
                pattern_lists,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=start_point,
                start_heading=None,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
                transfer_eval_mode="strict",
                target_indices=None,
                max_passes=2,
            )
            dynamic_validation_relaxed = repaired

    def _finalize_selected_patterns(patterns_to_finalize: Sequence[CandidatePattern]):
        return _build_transfer_plan_for_patterns(
            patterns_to_finalize,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            caches=caches,
            start_point=start_point,
            start_heading=None,
            obstacles=obstacles,
            avoidance_config=avoidance_config,
            planning_bounds=planning_bounds,
            dynamic_validation_enabled=bool(fusion_cfg.transfer_dynamic_validation),
            transfer_eval_mode="strict" if fusion_cfg.transfer_dynamic_validation else "geometry",
        )

    try:
        transfer_paths, transfer_selections, transfer_cost, transfer_relaxed, transfer_diag, clearance_summary = _finalize_selected_patterns(
            selected_patterns
        )
    except _StrictTransferFailure as exc:
        if speed_mode != "fast_search_strict_finalize":
            raise
        repair_indices = _strict_repair_target_indices(
            len(selected_patterns),
            exc.edge_index,
            fusion_cfg=fusion_cfg,
        )
        strict_repair_cells = {int(cell_order[idx]) for idx in repair_indices if 0 <= int(idx) < len(cell_order)}
        strict_repair_updated = False
        for cell_id in strict_repair_cells:
            if cell_id not in endpoint_relaxed_cells:
                endpoint_relaxed_cells.add(cell_id)
                strict_repair_updated = True
            current_budget = int(pattern_budget_overrides.get(cell_id, base_budget))
            if current_budget < local_retry_budget:
                pattern_budget_overrides[cell_id] = int(local_retry_budget)
                strict_repair_updated = True
        if strict_repair_updated:
            aug_t0 = time.perf_counter()
            pattern_lists = _build_pattern_lists(
                cell_order,
                by_id,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                endpoint_relaxed_cells=endpoint_relaxed_cells,
                budget_overrides=pattern_budget_overrides,
            )
            caches.runtime_stats.connectivity_augmentation_events += 1
            caches.runtime_stats.connectivity_augmentation_s += time.perf_counter() - aug_t0
        selected_patterns, repaired, repair_summary = _repair_patterns_with_dynamic_validation(
            selected_patterns,
            pattern_lists,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            caches=caches,
            start_point=start_point,
            start_heading=None,
            obstacles=obstacles,
            avoidance_config=avoidance_config,
            planning_bounds=planning_bounds,
            transfer_eval_mode="strict",
            target_indices=repair_indices,
            max_passes=2,
            failed_edge_index=exc.edge_index,
        )
        dynamic_validation_relaxed = bool(dynamic_validation_relaxed or repaired)
        transfer_paths, transfer_selections, transfer_cost, transfer_relaxed, transfer_diag, clearance_summary = _finalize_selected_patterns(
            selected_patterns
        )
    dynamic_validation_relaxed = False if fusion_cfg.strict_dynamic_connectors else bool(dynamic_validation_relaxed or transfer_relaxed)

    pattern_choice: Dict[int, int] = {}
    full_parts: List[np.ndarray] = []
    coverage_cost = 0.0
    for idx, pattern in enumerate(selected_patterns):
        pattern_choice[int(pattern.cell_id)] = int(pattern.pattern_id)
        transfer = np.asarray(transfer_paths[idx], dtype=float)
        if transfer.shape[0] >= 2:
            full_parts.append(transfer)
        left_idx = 0
        if idx < len(transfer_selections) and transfer_selections[idx].target_path_index is not None:
            left_idx = int(transfer_selections[idx].target_path_index)
        right_idx = np.asarray(pattern.coverage_path, dtype=float).reshape(-1, 2).shape[0] - 1
        if idx + 1 < len(transfer_selections) and transfer_selections[idx + 1].source_path_index is not None:
            right_idx = int(transfer_selections[idx + 1].source_path_index)
        trimmed_path = _slice_pattern_path(pattern, left_idx, right_idx)
        full_parts.append(trimmed_path)
        coverage_cost += _polyline_length(trimmed_path) / max(float(survey_cfg.alpha_v), 1e-9)

    full_path = _concat_polyline(full_parts)
    occupancy_cache_hits, los_cache_hits = _aggregate_obstacle_cache_hits(caches)
    return TourSolution(
        cell_order=cell_order,
        pattern_choice=pattern_choice,
        transfer_paths=[np.asarray(p, dtype=float) for p in transfer_paths],
        full_path=full_path,
        coverage_cost=float(coverage_cost),
        transfer_cost=float(transfer_cost),
        total_cost=float(coverage_cost + transfer_cost),
        metadata={
            "planner_mode": "paper2_mvp",
            "seed_method": order.seed_method,
            "underactuated": bool(survey_cfg.underactuated),
            "obstacle_avoidance": bool(fusion_cfg.obstacle_avoidance),
            "obstacle_inflation_m": None if avoidance_config is None else float(avoidance_config.inflation),
            "astar_grid_resolution_m": None if avoidance_config is None else float(avoidance_config.grid_resolution),
            "transfer_mode_used": fusion_cfg.transfer_mode,
            "dynamic_validation_enabled": bool(fusion_cfg.transfer_dynamic_validation),
            "strict_dynamic_connectors": bool(fusion_cfg.strict_dynamic_connectors),
            "strict_intracell_turns": bool(fusion_cfg.strict_intracell_turns),
            "dynamic_validation_relaxed": bool(dynamic_validation_relaxed),
            "alpha_v_used": float(survey_cfg.alpha_v),
            "alpha_w_used": float(survey_cfg.alpha_w),
            "resolved_turn_radius_m": float(survey_cfg.resolved_turn_radius()),
            "endpoint_relaxed_pattern_count": int(
                sum(
                    1
                    for patterns in pattern_lists
                    for pattern in patterns
                    if str(getattr(pattern, "variant_kind", "base")) != "base"
                )
            ),
            "connectivity_augmented_cells": sorted(int(cid) for cid in endpoint_relaxed_cells),
            "geometry_reachable_pattern_counts": [int(v) for v in geometry_reachable_counts],
            "raw_obstacle_clearance_ok": bool(clearance_summary["raw_obstacle_clearance_ok"]),
            "inflated_obstacle_clearance_ok": bool(clearance_summary["inflated_obstacle_clearance_ok"]),
            "min_raw_clearance_m": clearance_summary["min_raw_clearance_m"],
            "min_inflated_clearance_m": clearance_summary["min_inflated_clearance_m"],
            "portal_transfer_count": int(clearance_summary["portal_transfer_count"]),
            "cbf_mpc_qp_solves": int(clearance_summary["cbf_mpc_qp_solves"]),
            "cbf_mpc_avg_iters": float(clearance_summary["cbf_mpc_avg_iters"]),
            "cbf_mpc_total_solve_time_s": float(clearance_summary["cbf_mpc_total_solve_time_s"]),
            "cbf_mpc_max_slack": float(clearance_summary["cbf_mpc_max_slack"]),
            "transfer_cache_hits": int(caches.transfer_cache_hits),
            "dynamic_eval_cache_hits": int(caches.dynamic_eval_cache_hits),
            "strict_eval_cache_hits": int(caches.strict_eval_cache_hits),
            "cbf_cache_hits": int(caches.cbf_cache_hits),
            "obstacle_query_cache_builds": int(caches.runtime_stats.obstacle_query_cache_builds),
            "occupancy_cache_hits": int(occupancy_cache_hits),
            "los_cache_hits": int(los_cache_hits),
            "repair_shortlist_cache_hits": int(caches.repair_shortlist_cache_hits),
            "repair_edge_subset_cache_hits": int(caches.repair_edge_subset_cache_hits),
            "edge_profile_cache_hits": int(caches.edge_profile_cache_hits),
            "clearance_report_cache_hits": int(caches.clearance_report_cache_hits),
            "edge_transfer_selection_cache_hits": int(caches.edge_transfer_selection_cache_hits),
            "repair_surrogate_prefilter_count": int(caches.runtime_stats.repair_surrogate_prefilter_count),
            "repair_mode": str(repair_summary["repair_mode"]),
            "repair_edge_index": repair_summary["repair_edge_index"],
            "repair_target_indices": [int(v) for v in repair_summary["repair_target_indices"]],
            "repair_attempt_counts": dict(repair_summary["repair_attempt_counts"]),
            "single_side_repair_success": repair_summary["single_side_repair_success"],
            "joint_repair_used": bool(repair_summary["joint_repair_used"]),
            "planner_speed_mode": speed_mode,
            "initial_dp_stage_mode": initial_dp_stage,
            "stage_timing_s": {
                "pattern_generation": float(caches.runtime_stats.pattern_generation_s),
                "surrogate_search": float(caches.runtime_stats.surrogate_search_s),
                "geometry_search": float(caches.runtime_stats.geometry_search_s),
                "connectivity_augmentation": float(caches.runtime_stats.connectivity_augmentation_s),
                "search_stage": float(caches.runtime_stats.search_stage_s),
                "final_strict_finalize": float(caches.runtime_stats.final_strict_finalize_s),
                "local_repair": float(caches.runtime_stats.local_repair_s),
                "cbf_mpc": float(caches.runtime_stats.cbf_s),
                "open_path_6dof": float(caches.runtime_stats.sixdof_s),
            },
            "edge_eval_counts": {
                "surrogate": int(caches.runtime_stats.surrogate_edge_evals),
                "geometry": int(caches.runtime_stats.guide_edge_evals),
                "search": int(caches.runtime_stats.screen_edge_evals),
                "strict": int(caches.runtime_stats.strict_edge_evals),
            },
            "solver_call_counts": {
                "pattern_generation": int(caches.runtime_stats.pattern_generation_calls),
                "surrogate_search": int(caches.runtime_stats.surrogate_search_calls),
                "geometry_search": int(caches.runtime_stats.geometry_search_calls),
                "search_stage": int(caches.runtime_stats.search_stage_calls),
                "final_strict_finalize": int(caches.runtime_stats.final_strict_finalize_calls),
                "local_repair": int(caches.runtime_stats.local_repair_calls),
                "cbf_mpc": int(caches.runtime_stats.cbf_calls),
                "open_path_6dof": int(caches.runtime_stats.sixdof_calls),
                "obstacle_query_cache_builds": int(caches.runtime_stats.obstacle_query_cache_builds),
            },
            "transfer_diagnostics": transfer_diag,
        },
    )


def _try_dynamic_pattern_dp(
    pattern_lists: Sequence[Sequence[CandidatePattern]],
    reference_patterns: Sequence[CandidatePattern],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    start_point: Optional[np.ndarray],
    start_heading: Optional[float],
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    search_mode: TransferEvalMode = "strict",
) -> Optional[_PatternDPResult]:
    if search_mode == "strict":
        stages: List[Optional[int]] = [3, 5, 8]
        total_patterns = int(sum(len(patterns) for patterns in pattern_lists))
        if total_patterns <= 120:
            stages.append(None)
        reduction_mode: TransferEvalMode = "geometry"
    else:
        topk = max(1, int(fusion_cfg.dynamic_screening_topk))
        stages = [topk]
        total_patterns = int(sum(len(patterns) for patterns in pattern_lists))
        if total_patterns <= max(24, topk * len(pattern_lists)):
            stages.append(None)
        reduction_mode = "screen"

    tried: set[tuple[tuple[tuple[int, int], ...], ...]] = set()
    for max_patterns in stages:
        if max_patterns is None:
            reduced_lists = [list(patterns) for patterns in pattern_lists]
        else:
            reduced_lists = _reduce_pattern_lists_for_dynamic_dp(
                pattern_lists,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=start_point,
                start_heading=start_heading,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
                reference_patterns=reference_patterns,
                max_patterns_per_cell=max_patterns,
                transfer_eval_mode=reduction_mode,
            )
        signature = tuple(
            tuple((int(pattern.cell_id), int(pattern.pattern_id)) for pattern in patterns)
            for patterns in reduced_lists
        )
        if signature in tried:
            continue
        tried.add(signature)
        try:
            return _solve_pattern_dp(
                reduced_lists,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=start_point,
                start_heading=start_heading,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
                dynamic_validation_enabled=True,
                transfer_eval_mode=search_mode,
            )
        except RuntimeError:
            continue
    return None


def _reduce_pattern_lists_for_dynamic_dp(
    pattern_lists: Sequence[Sequence[CandidatePattern]],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    start_point: Optional[np.ndarray],
    start_heading: Optional[float],
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    reference_patterns: Sequence[CandidatePattern],
    max_patterns_per_cell: int,
    transfer_eval_mode: TransferEvalMode = "geometry",
) -> List[List[CandidatePattern]]:
    limit = max(1, int(max_patterns_per_cell))
    if len(pattern_lists) != len(reference_patterns):
        return [list(patterns) for patterns in pattern_lists]

    reduced: List[List[CandidatePattern]] = []
    for idx, patterns in enumerate(pattern_lists):
        pattern_list = list(patterns)
        if len(pattern_list) <= limit:
            reduced.append(pattern_list)
            continue

        if idx == 0:
            left_point = None if start_point is None else np.asarray(start_point, dtype=float).reshape(2)
            left_heading = start_heading
        else:
            left_point = np.asarray(reference_patterns[idx - 1].exit_point, dtype=float)
            left_heading = float(reference_patterns[idx - 1].exit_heading)

        if idx + 1 < len(reference_patterns):
            right_point = np.asarray(reference_patterns[idx + 1].entry_point, dtype=float)
            right_heading = float(reference_patterns[idx + 1].entry_heading)
        else:
            right_point = None
            right_heading = None

        scored: List[tuple[tuple[float, float], CandidatePattern]] = []
        for cand in pattern_list:
            in_sel = _select_start_transition(
                left_point,
                left_heading,
                cand,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
                dynamic_validation_enabled=False,
                transfer_eval_mode=transfer_eval_mode,
            )
            if not in_sel.feasible:
                continue
            geom_cost = float(cand.coverage_cost + in_sel.geom_length_m)
            time_cost = float(in_sel.validation.completion_time_s)
            if right_point is not None:
                temp_next = CandidatePattern(
                    cell_id=-1,
                    pattern_id=-1,
                    scan_heading=0.0,
                    entry_point=np.asarray(right_point, dtype=float),
                    exit_point=np.asarray(right_point, dtype=float),
                    entry_heading=0.0 if right_heading is None else float(right_heading),
                    exit_heading=0.0 if right_heading is None else float(right_heading),
                    coverage_path=np.asarray([right_point, right_point], dtype=float),
                    coverage_cost=0.0,
                    turn_count=0,
                )
                out_sel = _select_pattern_transition(
                    cand,
                    temp_next,
                    survey_cfg=survey_cfg,
                    fusion_cfg=fusion_cfg,
                    caches=caches,
                    obstacles=obstacles,
                    avoidance_config=avoidance_config,
                    planning_bounds=planning_bounds,
                    dynamic_validation_enabled=False,
                    transfer_eval_mode=transfer_eval_mode,
                )
                if not out_sel.feasible:
                    continue
                geom_cost += float(out_sel.geom_length_m)
                time_cost += float(out_sel.validation.completion_time_s)
            scored.append(((geom_cost, time_cost), cand))

        scored.sort(key=lambda item: item[0])
        keep: List[CandidatePattern] = []
        seen: set[tuple[int, int]] = set()

        def _push(pattern: CandidatePattern) -> None:
            key = (int(pattern.cell_id), int(pattern.pattern_id))
            if key in seen:
                return
            seen.add(key)
            keep.append(pattern)

        _push(reference_patterns[idx])
        for _, cand in scored:
            if len(keep) >= limit:
                break
            _push(cand)

        if len(keep) < limit:
            for cand in pattern_list:
                if len(keep) >= limit:
                    break
                _push(cand)
        reduced.append(keep)
    return reduced


def _solve_pattern_dp(
    pattern_lists: Sequence[Sequence[CandidatePattern]],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    start_point: Optional[np.ndarray],
    start_heading: Optional[float],
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    dynamic_validation_enabled: bool,
    transfer_eval_mode: TransferEvalMode = "geometry",
) -> _PatternDPResult:
    t0 = time.perf_counter()
    if not pattern_lists:
        return _PatternDPResult(patterns=[], transfer_paths=[], transfer_selections=[], transfer_cost=0.0)

    n_cells = len(pattern_lists)
    dp_costs: List[List[tuple[float, float]]] = []
    back_ptr: List[List[Optional[int]]] = []
    transfer_choice: List[List[Optional[_TransferSelection]]] = []

    inf_key = (float("inf"), float("inf"))
    for patterns in pattern_lists:
        dp_costs.append([inf_key] * len(patterns))
        back_ptr.append([None] * len(patterns))
        transfer_choice.append([None] * len(patterns))

    for j, pat in enumerate(pattern_lists[0]):
        start_sel = _select_start_transition(
            None if start_point is None else np.asarray(start_point, dtype=float).reshape(2),
            start_heading,
            pat,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            caches=caches,
            obstacles=obstacles,
            avoidance_config=avoidance_config,
            planning_bounds=planning_bounds,
            dynamic_validation_enabled=dynamic_validation_enabled,
            transfer_eval_mode=transfer_eval_mode,
        )
        if start_sel.feasible:
            start_cost = (
                _strict_aware_screen_score(
                    start_sel,
                    survey_cfg=survey_cfg,
                    fusion_cfg=fusion_cfg,
                )
                if transfer_eval_mode == "screen"
                else float(start_sel.validation.completion_time_s)
            )
            dp_costs[0][j] = (
                float(pat.coverage_cost) + float(start_sel.geom_length_m),
                float(start_cost),
            )
            transfer_choice[0][j] = start_sel

    for i in range(1, n_cells):
        for j, cur_pat in enumerate(pattern_lists[i]):
            best_key = inf_key
            best_prev: Optional[int] = None
            best_transfer: Optional[_TransferSelection] = None
            for k, prev_pat in enumerate(pattern_lists[i - 1]):
                prev_key = dp_costs[i - 1][k]
                if not np.isfinite(prev_key[0]):
                    continue
                sel = _select_pattern_transition(
                    prev_pat,
                    cur_pat,
                    survey_cfg=survey_cfg,
                    fusion_cfg=fusion_cfg,
                    caches=caches,
                    obstacles=obstacles,
                    avoidance_config=avoidance_config,
                    planning_bounds=planning_bounds,
                    dynamic_validation_enabled=dynamic_validation_enabled,
                    transfer_eval_mode=transfer_eval_mode,
                )
                if not sel.feasible:
                    continue
                sel_cost = (
                    _strict_aware_screen_score(
                        sel,
                        survey_cfg=survey_cfg,
                        fusion_cfg=fusion_cfg,
                    )
                    if transfer_eval_mode == "screen"
                    else float(sel.validation.completion_time_s)
                )
                cand_key = (
                    float(prev_key[0] + float(cur_pat.coverage_cost) + sel.geom_length_m),
                    float(prev_key[1] + sel_cost),
                )
                if cand_key < best_key:
                    best_key = cand_key
                    best_prev = k
                    best_transfer = sel
            dp_costs[i][j] = best_key
            back_ptr[i][j] = best_prev
            transfer_choice[i][j] = best_transfer

    final_idx = None
    final_key = inf_key
    for j, key in enumerate(dp_costs[-1]):
        if key < final_key:
            final_key = key
            final_idx = j
    feasible_counts = [int(sum(np.isfinite(key[0]) for key in layer)) for layer in dp_costs]
    if final_idx is None or not np.isfinite(final_key[0]):
        if transfer_eval_mode == "strict":
            stage = "dynamic validation"
        elif transfer_eval_mode == "surrogate":
            stage = "surrogate scoring"
        elif transfer_eval_mode == "screen":
            stage = "screened search"
        else:
            stage = "geometry guide"
        dt = time.perf_counter() - t0
        _record_dp_stage_runtime(caches, transfer_eval_mode=transfer_eval_mode, dt=dt)
        raise _PatternDPFailure(
            stage=stage,
            reachable_pattern_counts=feasible_counts,
        )

    selected_patterns: List[CandidatePattern] = []
    selected_transfers: List[_TransferSelection] = []
    idx = final_idx
    for i in range(n_cells - 1, -1, -1):
        selected_patterns.append(pattern_lists[i][idx])
        sel = transfer_choice[i][idx]
        if sel is None:
            sel = _zero_transfer_selection()
        selected_transfers.append(sel)
        prev = back_ptr[i][idx]
        if prev is None:
            break
        idx = prev
    selected_patterns.reverse()
    selected_transfers.reverse()

    transfer_paths = [np.asarray(sel.path, dtype=float) for sel in selected_transfers]
    transfer_cost = float(np.sum([sel.geom_length_m for sel in selected_transfers if sel.feasible]))
    dt = time.perf_counter() - t0
    _record_dp_stage_runtime(caches, transfer_eval_mode=transfer_eval_mode, dt=dt)
    return _PatternDPResult(
        patterns=selected_patterns,
        transfer_paths=transfer_paths,
        transfer_selections=selected_transfers,
        transfer_cost=transfer_cost,
        dynamic_validation_relaxed=not dynamic_validation_enabled,
        reachable_pattern_counts=feasible_counts,
    )


def _local_candidate_shortlist(
    patterns: Sequence[CandidatePattern],
    pattern_lists: Sequence[Sequence[CandidatePattern]],
    idx: int,
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    start_point: Optional[np.ndarray],
    start_heading: Optional[float],
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    shortlist_k: int,
    transfer_eval_mode: TransferEvalMode = "screen",
    edge_indices: Optional[Sequence[int]] = None,
) -> List[CandidatePattern]:
    current = patterns[idx]
    relevant_edges = None if edge_indices is None else {int(edge) for edge in edge_indices}

    def _edge_is_relevant(edge_idx: int) -> bool:
        return relevant_edges is None or int(edge_idx) in relevant_edges

    shortlist_mode = str(transfer_eval_mode)
    cache_key = (
        int(idx),
        int(shortlist_k),
        shortlist_mode,
        tuple(sorted(relevant_edges)) if relevant_edges is not None else tuple(),
        _repair_context_signature(patterns, [] if relevant_edges is None else sorted(relevant_edges)),
    )
    cached = caches.repair_shortlist_cache.get(cache_key)
    if cached is not None:
        caches.repair_shortlist_cache_hits += 1
        return list(cached)

    def _trial_score(
        cand: CandidatePattern,
        *,
        eval_mode: TransferEvalMode,
    ) -> Optional[tuple[tuple[float, ...], CandidatePattern]]:
        trial = list(patterns)
        trial[idx] = cand
        left = None
        if _edge_is_relevant(idx):
            left = _edge_transfer_for_index(
                trial,
                idx,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=start_point,
                start_heading=start_heading,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
                dynamic_validation_enabled=False,
                transfer_eval_mode=eval_mode,
            )
            if not left.feasible:
                return None
        right_geom = 0.0
        right_cost = 0.0
        right = None
        if idx + 1 < len(trial) and _edge_is_relevant(idx + 1):
            right = _edge_transfer_for_index(
                trial,
                idx + 1,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=start_point,
                start_heading=start_heading,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
                dynamic_validation_enabled=False,
                transfer_eval_mode=eval_mode,
            )
            if not right.feasible:
                return None
            right_geom = float(right.geom_length_m)
            right_cost = _strict_aware_screen_score(
                right,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
            )
        left_geom = 0.0 if left is None else float(left.geom_length_m)
        left_cost = _strict_aware_screen_score(
            left,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
        ) if left is not None else 0.0
        base_key = (
            float(left_cost + right_cost + cand.coverage_cost),
            float(left_geom + right_geom),
        )
        return base_key, cand

    candidate_pool: Sequence[CandidatePattern] = list(pattern_lists[idx])
    if shortlist_mode == "strict":
        surrogate_scored: List[tuple[tuple[float, ...], CandidatePattern]] = []
        for cand in candidate_pool:
            surrogate_cost, surrogate_geom = _repair_surrogate_candidate_score(
                patterns,
                idx,
                cand,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=start_point,
                start_heading=start_heading,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
                edge_indices=relevant_edges,
            )
            surrogate_scored.append(((float(surrogate_cost), float(surrogate_geom)), cand))
        surrogate_scored.sort(key=lambda item: item[0])
        prefilter_count = min(
            len(surrogate_scored),
            _strict_repair_prefilter_count(fusion_cfg, shortlist_k),
        )
        caches.runtime_stats.repair_surrogate_prefilter_count += int(prefilter_count)
        candidate_pool = [cand for _score, cand in surrogate_scored[:prefilter_count]]
        shortlist_mode = "screen"

    scored: List[tuple[tuple[float, ...], CandidatePattern]] = []
    for cand in candidate_pool:
        scored_item = _trial_score(cand, eval_mode=shortlist_mode)  # type: ignore[arg-type]
        if scored_item is not None:
            scored.append(scored_item)
    scored.sort(key=lambda item: item[0])
    shortlist: List[CandidatePattern] = []
    seen: Set[tuple[int, int, str]] = set()
    for _score, cand in scored:
        key = (int(cand.cell_id), int(cand.pattern_id), str(cand.variant_kind))
        if key in seen:
            continue
        shortlist.append(cand)
        seen.add(key)
        if len(shortlist) >= max(1, int(shortlist_k)):
            break
    current_key = (int(current.cell_id), int(current.pattern_id), str(current.variant_kind))
    if current_key not in seen:
        shortlist.append(current)
    out = shortlist if shortlist else [current]
    caches.repair_shortlist_cache[cache_key] = list(out)
    return out


def _joint_local_repair(
    patterns: Sequence[CandidatePattern],
    pattern_lists: Sequence[Sequence[CandidatePattern]],
    indices: Sequence[int],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    start_point: Optional[np.ndarray],
    start_heading: Optional[float],
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    transfer_eval_mode: TransferEvalMode,
    failed_edge_index: Optional[int] = None,
) -> Optional[List[CandidatePattern]]:
    repair_indices = sorted({int(idx) for idx in indices if 0 <= int(idx) < len(patterns)})
    if failed_edge_index is not None and bool(fusion_cfg.strict_failed_edge_only_repair):
        focused = set(
            _strict_repair_target_indices(
                len(patterns),
                failed_edge_index,
                fusion_cfg=fusion_cfg,
            )
        )
        repair_indices = [idx for idx in repair_indices if idx in focused]
    if len(repair_indices) < 2:
        return None
    shortlist_k = _strict_repair_beam_width(fusion_cfg)
    affected_edges = _affected_edges_for_pattern_indices(len(patterns), repair_indices)
    candidate_sets: List[List[CandidatePattern]] = []
    for idx in repair_indices:
        candidate_sets.append(
            _local_candidate_shortlist(
                patterns,
                pattern_lists,
                idx,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=start_point,
                start_heading=start_heading,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
                shortlist_k=shortlist_k,
                transfer_eval_mode=transfer_eval_mode,
                edge_indices=affected_edges,
            )
        )

    best_patterns: Optional[List[CandidatePattern]] = None
    best_key = (float("inf"), float("inf"))
    for combo in product(*candidate_sets):
        trial = list(patterns)
        for idx, cand in zip(repair_indices, combo):
            trial[idx] = cand
        feasible, edge_geom, edge_cost = _evaluate_edge_subset(
            trial,
            affected_edges,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            caches=caches,
            start_point=start_point,
            start_heading=start_heading,
            obstacles=obstacles,
            avoidance_config=avoidance_config,
            planning_bounds=planning_bounds,
            transfer_eval_mode=transfer_eval_mode,
        )
        if not feasible:
            continue
        trial_key = (
            float(sum(float(trial[idx].coverage_cost) for idx in repair_indices) + edge_geom),
            float(edge_cost),
        )
        if trial_key < best_key:
            best_key = trial_key
            best_patterns = trial
    return best_patterns


def _single_side_repair(
    patterns: Sequence[CandidatePattern],
    pattern_lists: Sequence[Sequence[CandidatePattern]],
    failed_edge_index: int,
    *,
    modify_side: str,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    start_point: Optional[np.ndarray],
    start_heading: Optional[float],
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    transfer_eval_mode: TransferEvalMode,
) -> Optional[List[CandidatePattern]]:
    if not patterns:
        return None
    side = str(modify_side)
    if side == "right":
        target_idx = int(failed_edge_index)
    elif side == "left":
        target_idx = int(failed_edge_index) - 1
    elif side.startswith("downstream"):
        parts = side.split("_", 1)
        offset = 1
        if len(parts) == 2:
            try:
                offset = max(1, int(parts[1]))
            except ValueError:
                offset = 1
        target_idx = int(failed_edge_index) + offset
    else:
        return None
    if target_idx < 0 or target_idx >= len(patterns):
        return None
    shortlist_k = _strict_repair_beam_width(fusion_cfg)
    affected_pattern_indices = [target_idx]
    if side.startswith("downstream"):
        # Downstream retries are meant to rescue the failed edge by adjusting the
        # next cell as well, so they must keep the original failed edge in scope.
        affected_pattern_indices.append(int(failed_edge_index))
    affected_edges = _affected_edges_for_pattern_indices(len(patterns), affected_pattern_indices)
    candidate_pool = _local_candidate_shortlist(
        patterns,
        pattern_lists,
        target_idx,
        survey_cfg=survey_cfg,
        fusion_cfg=fusion_cfg,
        caches=caches,
        start_point=start_point,
        start_heading=start_heading,
        obstacles=obstacles,
        avoidance_config=avoidance_config,
        planning_bounds=planning_bounds,
        shortlist_k=shortlist_k,
        transfer_eval_mode=transfer_eval_mode,
        edge_indices=affected_edges,
    )
    best_patterns: Optional[List[CandidatePattern]] = None
    best_key = (float("inf"), float("inf"))
    for cand in candidate_pool:
        trial = list(patterns)
        trial[target_idx] = cand
        feasible, edge_geom, edge_cost = _evaluate_edge_subset(
            trial,
            affected_edges,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            caches=caches,
            start_point=start_point,
            start_heading=start_heading,
            obstacles=obstacles,
            avoidance_config=avoidance_config,
            planning_bounds=planning_bounds,
            transfer_eval_mode=transfer_eval_mode,
        )
        if not feasible:
            continue
        trial_key = (
            float(cand.coverage_cost + edge_geom),
            float(edge_cost),
        )
        if trial_key < best_key:
            best_key = trial_key
            best_patterns = trial
    return best_patterns


def _repair_patterns_with_dynamic_validation(
    selected_patterns: Sequence[CandidatePattern],
    pattern_lists: Sequence[Sequence[CandidatePattern]],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    start_point: Optional[np.ndarray],
    start_heading: Optional[float],
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    transfer_eval_mode: TransferEvalMode = "strict",
    target_indices: Optional[Sequence[int]] = None,
    max_passes: int = 2,
    failed_edge_index: Optional[int] = None,
) -> tuple[List[CandidatePattern], bool, dict[str, object]]:
    t0 = time.perf_counter()
    caches.runtime_stats.local_repair_calls += 1
    caches.repair_shortlist_cache.clear()
    caches.repair_edge_subset_cache.clear()
    patterns = list(selected_patterns)
    relaxed = False
    summary = _default_repair_summary()
    if failed_edge_index is not None:
        summary["repair_edge_index"] = int(failed_edge_index)
    if not patterns:
        caches.runtime_stats.local_repair_s += time.perf_counter() - t0
        return patterns, relaxed, summary

    if target_indices is None:
        indices = list(range(len(patterns)))
    else:
        indices = sorted({int(idx) for idx in target_indices if 0 <= int(idx) < len(patterns)})
    if (
        transfer_eval_mode == "strict"
        and failed_edge_index is not None
        and bool(fusion_cfg.strict_failed_edge_only_repair)
    ):
        focused = set(
            _strict_repair_target_indices(
                len(patterns),
                failed_edge_index,
                fusion_cfg=fusion_cfg,
            )
        )
        filtered = [idx for idx in indices if idx in focused]
        indices = filtered if filtered else sorted(focused)
    summary["repair_target_indices"] = [int(idx) for idx in indices]

    for _ in range(max(1, int(max_passes))):
        changed = False
        if (
            transfer_eval_mode == "strict"
            and failed_edge_index is not None
            and bool(fusion_cfg.strict_single_side_repair_first)
        ):
            side_order: List[str] = ["right", "left"]
            if bool(getattr(fusion_cfg, "strict_single_side_downstream_first", True)):
                downstream_cells = max(0, int(getattr(fusion_cfg, "strict_failed_edge_downstream_cells", 0)))
                side_order.extend(f"downstream_{offset}" for offset in range(1, downstream_cells + 1))
            for side in side_order:
                summary_attempts = dict(summary["repair_attempt_counts"])
                summary_attempts["single_side"] = int(summary_attempts["single_side"]) + 1
                summary["repair_attempt_counts"] = summary_attempts
                trial = _single_side_repair(
                    patterns,
                    pattern_lists,
                    failed_edge_index,
                    modify_side=side,
                    survey_cfg=survey_cfg,
                    fusion_cfg=fusion_cfg,
                    caches=caches,
                    start_point=start_point,
                    start_heading=start_heading,
                    obstacles=obstacles,
                    avoidance_config=avoidance_config,
                    planning_bounds=planning_bounds,
                    transfer_eval_mode=transfer_eval_mode,
                )
                if trial is not None and any(trial[i] is not patterns[i] for i in range(len(patterns))):
                    patterns = trial
                    summary["repair_mode"] = f"single_side_{side}"
                    summary["single_side_repair_success"] = str(side)
                    changed = True
                    break
            if changed:
                continue

        if transfer_eval_mode == "strict" and len(indices) >= 2:
            summary_attempts = dict(summary["repair_attempt_counts"])
            summary_attempts["joint"] = int(summary_attempts["joint"]) + 1
            summary["repair_attempt_counts"] = summary_attempts
            joint = _joint_local_repair(
                patterns,
                pattern_lists,
                indices,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=start_point,
                start_heading=start_heading,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
                transfer_eval_mode=transfer_eval_mode,
                failed_edge_index=failed_edge_index,
            )
            if joint is not None and any(joint[i] is not patterns[i] for i in range(len(patterns))):
                patterns = joint
                summary["repair_mode"] = "joint"
                summary["joint_repair_used"] = True
                changed = True
                continue
        for idx in indices:
            summary_attempts = dict(summary["repair_attempt_counts"])
            summary_attempts["sweep"] = int(summary_attempts["sweep"]) + 1
            summary["repair_attempt_counts"] = summary_attempts
            affected_edges = _affected_edges_for_pattern_indices(len(patterns), [idx])
            feasible_now, _, _ = _evaluate_edge_subset(
                patterns,
                affected_edges,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=start_point,
                start_heading=start_heading,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
                transfer_eval_mode=transfer_eval_mode,
            )
            if feasible_now:
                continue

            best = patterns[idx]
            best_key = (float("inf"), float("inf"))
            candidate_pool = _local_candidate_shortlist(
                patterns,
                pattern_lists,
                idx,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=start_point,
                start_heading=start_heading,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
                shortlist_k=_strict_repair_beam_width(fusion_cfg),
                transfer_eval_mode=transfer_eval_mode,
                edge_indices=affected_edges,
            )
            for cand in candidate_pool:
                trial = list(patterns)
                trial[idx] = cand
                feasible_trial, edge_geom, edge_time = _evaluate_edge_subset(
                    trial,
                    affected_edges,
                    survey_cfg=survey_cfg,
                    fusion_cfg=fusion_cfg,
                    caches=caches,
                    start_point=start_point,
                    start_heading=start_heading,
                    obstacles=obstacles,
                    avoidance_config=avoidance_config,
                    planning_bounds=planning_bounds,
                    transfer_eval_mode=transfer_eval_mode,
                )
                if not feasible_trial:
                    continue
                key = (
                    float(cand.coverage_cost + edge_geom),
                    float(edge_time),
                )
                if key < best_key:
                    best_key = key
                    best = cand
            if best is not patterns[idx]:
                patterns[idx] = best
                summary["repair_mode"] = "sweep"
                changed = True
        if not changed:
            if not (
                transfer_eval_mode == "strict"
                and failed_edge_index is not None
                and bool(fusion_cfg.strict_single_side_repair_first)
            ):
                if transfer_eval_mode == "strict" and len(indices) >= 2:
                    summary_attempts = dict(summary["repair_attempt_counts"])
                    summary_attempts["joint"] = int(summary_attempts["joint"]) + 1
                    summary["repair_attempt_counts"] = summary_attempts
                    joint = _joint_local_repair(
                        patterns,
                        pattern_lists,
                        indices,
                        survey_cfg=survey_cfg,
                        fusion_cfg=fusion_cfg,
                        caches=caches,
                        start_point=start_point,
                        start_heading=start_heading,
                        obstacles=obstacles,
                        avoidance_config=avoidance_config,
                        planning_bounds=planning_bounds,
                        transfer_eval_mode=transfer_eval_mode,
                        failed_edge_index=failed_edge_index,
                    )
                    if joint is not None and any(joint[i] is not patterns[i] for i in range(len(patterns))):
                        patterns = joint
                        summary["repair_mode"] = "joint"
                        summary["joint_repair_used"] = True
                        changed = True
        if not changed:
            break
    caches.runtime_stats.local_repair_s += time.perf_counter() - t0
    return patterns, relaxed, summary


def _build_transfer_plan_for_patterns(
    patterns: Sequence[CandidatePattern],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    start_point: Optional[np.ndarray],
    start_heading: Optional[float],
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    dynamic_validation_enabled: bool,
    transfer_eval_mode: TransferEvalMode = "strict",
) -> tuple[List[np.ndarray], List[_TransferSelection], float, bool, List[dict[str, object]], dict[str, object]]:
    t0 = time.perf_counter()
    caches.runtime_stats.final_strict_finalize_calls += 1
    selections: List[_TransferSelection] = []
    paths: List[np.ndarray] = []
    total_cost = 0.0
    relaxed = False
    diagnostics: List[dict[str, object]] = []
    for idx in range(len(patterns)):
        sel = _edge_transfer_for_index(
            patterns,
            idx,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            caches=caches,
            start_point=start_point,
            start_heading=start_heading,
            obstacles=obstacles,
            avoidance_config=avoidance_config,
            planning_bounds=planning_bounds,
            dynamic_validation_enabled=dynamic_validation_enabled,
            transfer_eval_mode=transfer_eval_mode,
        )
        if not sel.feasible and dynamic_validation_enabled:
            if fusion_cfg.strict_dynamic_connectors:
                from_cell = None if idx == 0 else int(patterns[idx - 1].cell_id)
                to_cell = int(patterns[idx].cell_id)
                caches.runtime_stats.final_strict_finalize_s += time.perf_counter() - t0
                raise _StrictTransferFailure(edge_index=idx, from_cell=from_cell, to_cell=to_cell)
            relaxed = True
            sel = _edge_transfer_for_index(
                patterns,
                idx,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                start_point=start_point,
                start_heading=start_heading,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
                dynamic_validation_enabled=False,
                transfer_eval_mode="geometry",
            )
        selections.append(sel)
        paths.append(np.asarray(sel.path, dtype=float))
        diagnostics.append(
            _transfer_diagnostic_entry(
                idx,
                patterns,
                sel,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
            )
        )
        if sel.feasible:
            total_cost += float(sel.geom_length_m)
    caches.runtime_stats.final_strict_finalize_s += time.perf_counter() - t0
    return paths, selections, float(total_cost), relaxed, diagnostics, _aggregate_clearance_summary(diagnostics)


def _entry_handoff_states(pattern: CandidatePattern) -> List[tuple[int, np.ndarray, float, float]]:
    states = list(getattr(pattern, "entry_handoff_states", ()) or ())
    if states:
        return [
            (
                int(state.path_index),
                np.asarray(state.point, dtype=float),
                float(state.heading),
                float(state.trim_distance_m),
            )
            for state in states
        ]
    return [(0, np.asarray(pattern.entry_point, dtype=float), float(pattern.entry_heading), 0.0)]


def _exit_handoff_states(pattern: CandidatePattern) -> List[tuple[int, np.ndarray, float, float]]:
    states = list(getattr(pattern, "exit_handoff_states", ()) or ())
    if states:
        return [
            (
                int(state.path_index),
                np.asarray(state.point, dtype=float),
                float(state.heading),
                float(state.trim_distance_m),
            )
            for state in states
        ]
    last_idx = max(0, np.asarray(pattern.coverage_path, dtype=float).reshape(-1, 2).shape[0] - 1)
    return [(last_idx, np.asarray(pattern.exit_point, dtype=float), float(pattern.exit_heading), 0.0)]


def _annotate_transfer_selection(
    selection: _TransferSelection,
    *,
    source_idx: Optional[int],
    target_idx: Optional[int],
    source_trim_distance_m: float,
    target_trim_distance_m: float,
) -> _TransferSelection:
    return replace(
        selection,
        source_path_index=None if source_idx is None else int(source_idx),
        target_path_index=None if target_idx is None else int(target_idx),
        source_trim_distance_m=float(source_trim_distance_m),
        target_trim_distance_m=float(target_trim_distance_m),
    )


def _selection_rank_key(selection: _TransferSelection) -> tuple[float, float, float]:
    return (
        float(selection.validation.completion_time_s),
        float(selection.geom_length_m),
        float(selection.source_trim_distance_m + selection.target_trim_distance_m),
    )


def _state_pair_is_short_turn(
    src_point: np.ndarray,
    src_heading: Optional[float],
    tgt_point: np.ndarray,
    tgt_heading: Optional[float],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
) -> bool:
    if src_heading is None or tgt_heading is None:
        return False
    dist = float(np.linalg.norm(np.asarray(tgt_point, dtype=float) - np.asarray(src_point, dtype=float)))
    heading_delta = abs(_wrap_to_pi(float(tgt_heading) - float(src_heading)))
    turn_radius = float(survey_cfg.resolved_turn_radius())
    if not np.isfinite(turn_radius) or turn_radius <= 0.0:
        return False
    return bool(
        dist < float(fusion_cfg.short_turn_length_factor) * turn_radius
        and heading_delta > float(fusion_cfg.short_turn_heading_threshold_rad)
    )


def _state_is_endpoint(trim_distance_m: float, *, trims: Sequence[float]) -> bool:
    trim = float(trim_distance_m)
    if trim <= 1e-9:
        return True
    if not trims:
        return True
    min_trim = min(float(v) for v in trims)
    return trim <= min_trim + 1e-9


def _build_state_pair_batches(
    source_states: Sequence[_HandoffStateTuple],
    target_states: Sequence[_TargetHandoffStateTuple],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    transfer_eval_mode: TransferEvalMode,
) -> List[List[tuple[Optional[int], np.ndarray, Optional[float], float, int, np.ndarray, float, float]]]:
    source_list = list(source_states)
    target_list = list(target_states)
    pair_items = [
        (src_idx, src_point, src_heading, src_trim, tgt_idx, tgt_point, tgt_heading, tgt_trim)
        for src_idx, src_point, src_heading, src_trim in source_list
        for tgt_idx, tgt_point, tgt_heading, tgt_trim in target_list
    ]
    if not pair_items:
        return []
    if not bool(fusion_cfg.lazy_handoff_batching):
        return [pair_items]

    expand_policy = str(fusion_cfg.handoff_expand_policy)
    if expand_policy == "full":
        return [pair_items]

    source_trims = [float(state[3]) for state in source_list]
    target_trims = [float(state[3]) for state in target_list]
    source_endpoint_ids = [idx for idx, state in enumerate(source_list) if _state_is_endpoint(float(state[3]), trims=source_trims)]
    target_endpoint_ids = [idx for idx, state in enumerate(target_list) if _state_is_endpoint(float(state[3]), trims=target_trims)]
    if not source_endpoint_ids:
        source_endpoint_ids = [0]
    if not target_endpoint_ids:
        target_endpoint_ids = [0]
    source_trim_ids = [idx for idx in range(len(source_list)) if idx not in source_endpoint_ids]
    target_trim_ids = [idx for idx in range(len(target_list)) if idx not in target_endpoint_ids]

    seen_pairs: set[tuple[int, int]] = set()

    def _pairs_from_indices(source_ids: Sequence[int], target_ids: Sequence[int]) -> List[tuple[Optional[int], np.ndarray, Optional[float], float, int, np.ndarray, float, float]]:
        batch: List[tuple[Optional[int], np.ndarray, Optional[float], float, int, np.ndarray, float, float]] = []
        for src_i in source_ids:
            for tgt_i in target_ids:
                key = (int(src_i), int(tgt_i))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                src_idx, src_point, src_heading, src_trim = source_list[src_i]
                tgt_idx, tgt_point, tgt_heading, tgt_trim = target_list[tgt_i]
                batch.append(
                    (
                        src_idx,
                        src_point,
                        src_heading,
                        src_trim,
                        tgt_idx,
                        tgt_point,
                        tgt_heading,
                        tgt_trim,
                    )
                )
        return batch

    batches: List[List[tuple[Optional[int], np.ndarray, Optional[float], float, int, np.ndarray, float, float]]] = []
    endpoint_batch = _pairs_from_indices(source_endpoint_ids, target_endpoint_ids)
    if endpoint_batch:
        batches.append(endpoint_batch)

    if expand_policy == "endpoint_then_single_side_then_full":
        batch = _pairs_from_indices(source_endpoint_ids, target_trim_ids)
        if batch:
            batches.append(batch)
        batch = _pairs_from_indices(source_trim_ids, target_endpoint_ids)
        if batch:
            batches.append(batch)
        batch = _pairs_from_indices(source_trim_ids, target_trim_ids)
        if batch:
            batches.append(batch)
    elif expand_policy == "endpoint_then_full":
        remaining = _pairs_from_indices(range(len(source_list)), range(len(target_list)))
        if remaining:
            batches.append(remaining)
    else:
        return [pair_items]

    if (
        transfer_eval_mode == "strict"
        and bool(fusion_cfg.strict_nonzero_trim_first)
        and len(batches) > 1
        and endpoint_batch
    ):
        short_turn_endpoint = any(
            float(src_trim) <= 1e-9
            and float(tgt_trim) <= 1e-9
            and _state_pair_is_short_turn(
                np.asarray(src_point, dtype=float),
                None if src_heading is None else float(src_heading),
                np.asarray(tgt_point, dtype=float),
                float(tgt_heading),
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
            )
            for src_idx, src_point, src_heading, src_trim, tgt_idx, tgt_point, tgt_heading, tgt_trim in endpoint_batch
        )
        if short_turn_endpoint:
            batches = [batch for batch in batches[1:] if batch] + [endpoint_batch]

    return [batch for batch in batches if batch]


def _edge_search_profile(
    prev_point: np.ndarray,
    prev_heading: Optional[float],
    next_point: np.ndarray,
    next_heading: Optional[float],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
) -> _EdgeSearchProfile:
    cache_key = _edge_profile_cache_key(prev_point, prev_heading, next_point, next_heading)
    cached = caches.edge_profile_cache.get(cache_key)
    if cached is not None:
        caches.edge_profile_cache_hits += 1
        return cached
    p0 = np.asarray(prev_point, dtype=float).reshape(2)
    p1 = np.asarray(next_point, dtype=float).reshape(2)
    distance_m = float(np.linalg.norm(p1 - p0))
    if prev_heading is None or next_heading is None:
        heading_delta_rad = 0.0
    else:
        heading_delta_rad = abs(_wrap_to_pi(float(next_heading) - float(prev_heading)))
    short_turn = _state_pair_is_short_turn(
        p0,
        prev_heading,
        p1,
        next_heading,
        survey_cfg=survey_cfg,
        fusion_cfg=fusion_cfg,
    )
    straight_blocked = False
    likely_bottleneck = False
    if bool(fusion_cfg.obstacle_avoidance) and obstacles is not None:
        cfg = avoidance_config or AvoidanceConfig()
        obstacle_polys = obstacles_to_polygons(obstacles)
        query_cache = None
        if planning_bounds is not None:
            query_cache = _get_obstacle_query_cache(
                caches,
                obstacles=obstacles,
                bounds=planning_bounds,
                config=cfg,
            )
        straight_blocked = bool(
            segment_collides_inflated(
                p0,
                p1,
                obstacle_polys,
                inflation=max(float(cfg.inflation), 0.0),
                sample_ds=max(float(cfg.sample_ds), 0.1),
                query_cache=query_cache,
            )
        )
        turn_radius = float(survey_cfg.resolved_turn_radius())
        likely_bottleneck = bool(
            straight_blocked
            and not short_turn
            and np.isfinite(turn_radius)
            and distance_m >= max(turn_radius, 1e-6)
        )
    profile = _EdgeSearchProfile(
        distance_m=distance_m,
        heading_delta_rad=float(heading_delta_rad),
        short_turn=bool(short_turn),
        straight_blocked=bool(straight_blocked),
        likely_bottleneck=bool(likely_bottleneck),
    )
    caches.edge_profile_cache[cache_key] = profile
    return profile


def _transfer_search_policy(
    requested_transfer_mode: str,
    eval_mode: TransferEvalMode,
    profile: _EdgeSearchProfile,
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
) -> TransferSearchPolicy:
    mode = str(requested_transfer_mode)
    turn_radius = float(survey_cfg.resolved_turn_radius())
    short_edge_limit = (
        float(fusion_cfg.orbit_short_edge_max_distance_factor) * turn_radius
        if np.isfinite(turn_radius) and turn_radius > 0.0
        else float("inf")
    )
    orbit_enabled = bool(fusion_cfg.orbit_reorientation_enabled)
    orbit_policy = str(fusion_cfg.orbit_trigger_policy)
    orbit_short_only = orbit_policy == "short_turn_only"
    orbit_requires_failure = orbit_policy == "fallback_only"
    orbit_for_short_turn = bool(
        orbit_enabled
        and profile.short_turn
        and profile.distance_m <= short_edge_limit
        and mode in {"dubins", "se2_hybrid", "cbf_mpc_guided", "screen_guide"}
    )

    if eval_mode == "screen":
        if profile.short_turn:
            return TransferSearchPolicy(
                family_order=("direct", "orbit") if mode == "screen_guide" else ("direct", "se2", "orbit"),
                early_stop=False,
                max_candidates_per_family=1,
                allow_portal=False,
                allow_astar=False,
                allow_orbit=bool(orbit_for_short_turn),
                orbit_requires_failure=False,
                orbit_short_turn_only=bool(orbit_short_only),
            )
        if profile.straight_blocked:
            return TransferSearchPolicy(
                family_order=("direct", "portal", "astar"),
                early_stop=bool(fusion_cfg.screen_family_early_stop),
                max_candidates_per_family=max(1, int(fusion_cfg.screen_transfer_candidate_budget)),
                allow_portal=bool(profile.likely_bottleneck),
                allow_astar=True,
                allow_orbit=bool(orbit_policy == "always" and orbit_enabled),
                orbit_requires_failure=bool(orbit_requires_failure),
                orbit_short_turn_only=bool(orbit_short_only),
            )
        return TransferSearchPolicy(
            family_order=("direct",),
            early_stop=bool(fusion_cfg.screen_family_early_stop),
            max_candidates_per_family=max(1, int(fusion_cfg.screen_transfer_candidate_budget)),
            allow_portal=False,
            allow_astar=False,
            allow_orbit=False,
        )

    if eval_mode == "strict":
        allow_orbit = False
        if orbit_policy == "always":
            allow_orbit = bool(orbit_enabled)
            orbit_requires_failure = False
        elif orbit_policy == "fallback_only":
            allow_orbit = bool(orbit_enabled and (profile.short_turn or profile.straight_blocked))
        elif orbit_policy == "short_turn_only":
            allow_orbit = bool(orbit_for_short_turn)
        return TransferSearchPolicy(
            family_order=("direct", "se2", "portal", "astar", "orbit"),
            early_stop=False,
            max_candidates_per_family=max(1, int(fusion_cfg.transfer_candidate_budget)),
            allow_portal=True,
            allow_astar=True,
            allow_orbit=bool(allow_orbit and mode in {"dubins", "se2_hybrid", "cbf_mpc_guided", "screen_guide"}),
            orbit_requires_failure=bool(orbit_requires_failure),
            orbit_short_turn_only=bool(orbit_short_only),
        )

    return TransferSearchPolicy(
        family_order=("direct", "se2", "portal", "astar", "orbit"),
        early_stop=False,
        max_candidates_per_family=max(1, int(fusion_cfg.transfer_candidate_budget)),
        allow_portal=True,
        allow_astar=True,
        allow_orbit=bool(orbit_enabled and orbit_policy == "always"),
        orbit_requires_failure=False,
        orbit_short_turn_only=False,
    )


def _path_cumulative_lengths(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] <= 1:
        return np.zeros((pts.shape[0],), dtype=float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _nearest_path_index_for_arclen(cumulative: np.ndarray, target_s: float) -> int:
    if cumulative.size == 0:
        return 0
    s = float(min(max(target_s, 0.0), float(cumulative[-1])))
    return int(np.argmin(np.abs(cumulative - s)))


def _heading_along_path(points: np.ndarray, idx: int, *, fallback: Optional[float]) -> float:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0 if fallback is None else float(fallback)
    i = max(0, min(int(idx), pts.shape[0] - 1))
    if i <= 0:
        delta = pts[1] - pts[0]
    elif i >= pts.shape[0] - 1:
        delta = pts[-1] - pts[-2]
    else:
        delta = pts[i + 1] - pts[i - 1]
    if float(np.linalg.norm(delta)) <= 1e-9:
        return 0.0 if fallback is None else float(fallback)
    return float(np.arctan2(delta[1], delta[0]))


def _slice_path_by_arclen(points: np.ndarray, start_s: float, end_s: float) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] <= 2:
        return pts.copy()
    cumulative = _path_cumulative_lengths(pts)
    i0 = _nearest_path_index_for_arclen(cumulative, start_s)
    i1 = _nearest_path_index_for_arclen(cumulative, end_s)
    if i1 <= i0:
        return np.vstack([pts[i0], pts[i1]])
    return pts[i0 : i1 + 1].copy()


def _concat_path_parts(parts: Sequence[np.ndarray]) -> np.ndarray:
    out: List[np.ndarray] = []
    for part in parts:
        pts = np.asarray(part, dtype=float).reshape(-1, 2)
        if pts.shape[0] == 0:
            continue
        if not out:
            out.extend(list(pts))
            continue
        if float(np.linalg.norm(out[-1] - pts[0])) <= 1e-9:
            out.extend(list(pts[1:]))
        else:
            out.extend(list(pts))
    if not out:
        return np.zeros((0, 2), dtype=float)
    return np.asarray(out, dtype=float).reshape(-1, 2)


def _resample_polyline_local(points: np.ndarray, ds: float) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] <= 1:
        return pts.copy()
    step = max(float(ds), 1e-6)
    cumulative = _path_cumulative_lengths(pts)
    total = float(cumulative[-1]) if cumulative.size else 0.0
    if total <= 1e-9:
        return pts[[0, -1]].copy()
    samples = np.arange(0.0, total, step, dtype=float)
    if samples.size == 0 or abs(samples[-1] - total) > 1e-9:
        samples = np.append(samples, total)
    out: List[np.ndarray] = []
    for s in samples:
        i1 = int(np.searchsorted(cumulative, s, side="left"))
        if i1 <= 0:
            out.append(pts[0].copy())
            continue
        if i1 >= pts.shape[0]:
            out.append(pts[-1].copy())
            continue
        i0 = i1 - 1
        seg_len = float(cumulative[i1] - cumulative[i0])
        if seg_len <= 1e-9:
            out.append(pts[i1].copy())
            continue
        t = float((s - cumulative[i0]) / seg_len)
        out.append(pts[i0] + t * (pts[i1] - pts[i0]))
    return np.asarray(out, dtype=float).reshape(-1, 2)


def _is_orbit_source(source: str) -> bool:
    return str(source).startswith("orbit_")


def _orbit_base_source_name(source: str) -> str:
    src = str(source)
    return src[6:] if src.startswith("orbit_") else src


def _corridor_trim_distance(
    total_len: float,
    *,
    guide_source: str,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    short_turn_edge: bool,
) -> float:
    turn_radius = float(survey_cfg.resolved_turn_radius())
    if not np.isfinite(turn_radius) or turn_radius <= 0.0:
        return float(min(max(0.25 * total_len, 0.0), max(0.0, 0.5 * total_len - 1e-6)))
    raw_source = str(guide_source)
    base_source = _orbit_base_source_name(raw_source)
    max_trim = max(0.0, 0.5 * float(total_len) - max(float(fusion_cfg.cbf_guide_resample_ds), 1e-3))
    if base_source.startswith("portal_"):
        scale = max(float(fusion_cfg.portal_strict_trim_radius_scale), 0.0)
        if short_turn_edge:
            scale = max(scale, float(fusion_cfg.portal_short_turn_trim_radius_scale))
        desired = max(0.25 * float(total_len), scale * turn_radius)
        return float(min(desired, max_trim))
    if base_source == "astar_raw":
        scale = max(float(fusion_cfg.astar_strict_trim_radius_scale), 0.0)
        if short_turn_edge:
            scale = max(scale, float(fusion_cfg.astar_short_turn_trim_radius_scale))
        desired = max(0.25 * float(total_len), scale * turn_radius)
        return float(min(desired, max_trim))
    desired = min(0.25 * float(total_len), turn_radius)
    return float(min(desired, max_trim))


def _refine_corridor_guide(
    guide_path: np.ndarray,
    *,
    caches: Optional[_PlannerCaches],
    guide_source: str,
    start_point: np.ndarray,
    goal_point: np.ndarray,
    start_heading: Optional[float],
    goal_heading: Optional[float],
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    orbit_prefix_end_index: Optional[int] = None,
) -> Optional[_CorridorRefinementResult]:
    if not bool(fusion_cfg.strict_corridor_refinement_enabled):
        return None
    raw_source = str(guide_source)
    orbit_mode = _is_orbit_source(raw_source)
    base_source = _orbit_base_source_name(raw_source)
    if base_source not in {"astar_raw", "portal_astar_raw"}:
        return None
    pts = np.asarray(guide_path, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2 or not np.all(np.isfinite(pts)):
        return None

    orbit_prefix: Optional[np.ndarray] = None
    corridor_start_point = np.asarray(start_point, dtype=float)
    corridor_start_heading = start_heading
    corridor_pts = pts
    preserved_prefix_end_index: Optional[int] = None
    if orbit_mode:
        prefix_end = None if orbit_prefix_end_index is None else int(orbit_prefix_end_index)
        if prefix_end is None or prefix_end <= 0 or prefix_end >= pts.shape[0] - 1:
            return None
        orbit_prefix = np.asarray(pts[: prefix_end + 1], dtype=float).reshape(-1, 2)
        corridor_pts = np.asarray(pts[prefix_end:], dtype=float).reshape(-1, 2)
        corridor_start_point = np.asarray(corridor_pts[0], dtype=float)
        corridor_start_heading = _heading_along_path(pts, prefix_end, fallback=start_heading)
        preserved_prefix_end_index = int(orbit_prefix.shape[0] - 1)

    cumulative = _path_cumulative_lengths(corridor_pts)
    total_len = float(cumulative[-1]) if cumulative.size else 0.0
    if total_len <= 1e-9:
        return None
    turn_radius = float(survey_cfg.resolved_turn_radius())
    centerline_pts = corridor_pts
    centerline_smoothed = False
    if base_source in {"portal_astar_raw", "astar_raw"} and bool(
        fusion_cfg.portal_centerline_refinement_enabled if base_source == "portal_astar_raw" else fusion_cfg.astar_centerline_refinement_enabled
    ):
        obstacle_polys = obstacles_to_polygons(obstacles)
        cfg = avoidance_config or AvoidanceConfig()
        pulled = _string_pull(corridor_pts, obstacle_polys, cfg)
        pulled = _resample_polyline_local(pulled, max(float(fusion_cfg.cbf_guide_resample_ds), 1e-3))
        smoothed = smooth_open_polyline_dubins(
            pulled,
            DubinsSmoothingConfig(
                r_min=max(turn_radius, 1e-3),
                sample_ds=max(float(fusion_cfg.cbf_guide_resample_ds), 1e-3),
            ),
        )
        smoothed = _resample_polyline_local(smoothed, max(float(fusion_cfg.cbf_guide_resample_ds), 1e-3))
        report = _selection_clearance_report(
            smoothed,
            caches=caches,
            obstacles=obstacles,
            avoidance_config=avoidance_config,
            planning_bounds=planning_bounds,
        )
        if smoothed.shape[0] >= 2 and not report.raw_collision and not report.inflated_collision:
            centerline_pts = smoothed
            centerline_smoothed = True
    pts = np.asarray(centerline_pts, dtype=float).reshape(-1, 2)
    cumulative = _path_cumulative_lengths(pts)
    total_len = float(cumulative[-1]) if cumulative.size else 0.0
    short_turn_edge = _state_pair_is_short_turn(
        np.asarray(corridor_start_point, dtype=float),
        corridor_start_heading,
        np.asarray(goal_point, dtype=float),
        goal_heading,
        survey_cfg=survey_cfg,
        fusion_cfg=fusion_cfg,
    )
    trim = _corridor_trim_distance(
        total_len,
        guide_source=base_source,
        survey_cfg=survey_cfg,
        fusion_cfg=fusion_cfg,
        short_turn_edge=short_turn_edge,
    )
    if trim <= 1e-6:
        return None
    s0 = trim
    s1 = max(trim, total_len - trim)
    if s1 - s0 <= 1e-6:
        return None
    i0 = _nearest_path_index_for_arclen(cumulative, s0)
    i1 = _nearest_path_index_for_arclen(cumulative, s1)
    if i1 <= i0:
        return None
    anchor_start = np.asarray(pts[i0], dtype=float)
    anchor_end = np.asarray(pts[i1], dtype=float)
    anchor_start_heading = _heading_along_path(pts, i0, fallback=corridor_start_heading)
    anchor_end_heading = _heading_along_path(pts, i1, fallback=goal_heading)
    prefix = build_curvature_limited_connector(
        np.asarray(corridor_start_point, dtype=float),
        anchor_start,
        r_min=max(turn_radius, 1e-3),
        sample_ds=max(float(fusion_cfg.cbf_guide_resample_ds), 1e-3),
        start_heading=corridor_start_heading,
        goal_heading=anchor_start_heading,
    )
    middle = _slice_path_by_arclen(pts, s0, s1)
    suffix = build_curvature_limited_connector(
        anchor_end,
        np.asarray(goal_point, dtype=float),
        r_min=max(turn_radius, 1e-3),
        sample_ds=max(float(fusion_cfg.cbf_guide_resample_ds), 1e-3),
        start_heading=anchor_end_heading,
        goal_heading=goal_heading,
    )
    refined_corridor = _concat_path_parts([prefix, middle, suffix])
    if bool(fusion_cfg.strict_corridor_final_smoothing_enabled) and refined_corridor.shape[0] >= 3:
        refined_corridor = smooth_open_polyline_dubins(
            refined_corridor,
            DubinsSmoothingConfig(
                r_min=max(turn_radius, 1e-3),
                sample_ds=max(float(fusion_cfg.cbf_guide_resample_ds), 1e-3),
            ),
        )
        refined_corridor = _resample_polyline_local(
            refined_corridor,
            max(float(fusion_cfg.cbf_guide_resample_ds), 1e-3),
        )
    refined = (
        _concat_path_parts([orbit_prefix, refined_corridor[1:]])
        if orbit_prefix is not None and refined_corridor.shape[0] >= 2
        else refined_corridor
    )
    if refined.shape[0] < 2:
        return None
    report = _selection_clearance_report(
        refined,
        caches=caches,
        obstacles=obstacles,
        avoidance_config=avoidance_config,
        planning_bounds=planning_bounds,
    )
    if report.raw_collision or report.inflated_collision:
        return None
    if orbit_mode:
        refined_source = (
            "orbit_corridor_refined_from_portal"
            if base_source == "portal_astar_raw"
            else "orbit_corridor_refined_from_astar"
        )
    else:
        refined_source = "corridor_refined_from_portal" if base_source == "portal_astar_raw" else "corridor_refined_from_astar"
    return _CorridorRefinementResult(
        path=refined,
        refined_source=refined_source,
        guide_generation_stage="corridor_refined",
        input_guide_source=raw_source,
        centerline_smoothed=bool(centerline_smoothed),
        trim_distance_m=float(trim),
        orbit_prefix_end_index=preserved_prefix_end_index,
    )


def _select_start_transition(
    start_point: Optional[np.ndarray],
    start_heading: Optional[float],
    pattern: CandidatePattern,
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    dynamic_validation_enabled: bool,
    transfer_eval_mode: TransferEvalMode,
) -> _TransferSelection:
    if start_point is None:
        target_idx, _target_point, _target_heading, target_trim = _entry_handoff_states(pattern)[0]
        return _annotate_transfer_selection(
            _zero_transfer_selection(),
            source_idx=None,
            target_idx=target_idx,
            source_trim_distance_m=0.0,
            target_trim_distance_m=target_trim,
        )
    source_states: List[tuple[Optional[int], np.ndarray, Optional[float], float]] = [
        (None, np.asarray(start_point, dtype=float).reshape(2), None if start_heading is None else float(start_heading), 0.0)
    ]
    return _select_transition_from_states(
        source_states,
        _entry_handoff_states(pattern),
        survey_cfg=survey_cfg,
        fusion_cfg=fusion_cfg,
        caches=caches,
        obstacles=obstacles,
        avoidance_config=avoidance_config,
        planning_bounds=planning_bounds,
        dynamic_validation_enabled=dynamic_validation_enabled,
        transfer_eval_mode=transfer_eval_mode,
    )


def _select_pattern_transition(
    prev_pattern: CandidatePattern,
    next_pattern: CandidatePattern,
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    dynamic_validation_enabled: bool,
    transfer_eval_mode: TransferEvalMode,
) -> _TransferSelection:
    return _select_transition_from_states(
        _exit_handoff_states(prev_pattern),
        _entry_handoff_states(next_pattern),
        survey_cfg=survey_cfg,
        fusion_cfg=fusion_cfg,
        caches=caches,
        obstacles=obstacles,
        avoidance_config=avoidance_config,
        planning_bounds=planning_bounds,
        dynamic_validation_enabled=dynamic_validation_enabled,
        transfer_eval_mode=transfer_eval_mode,
    )


def _select_transition_from_states(
    source_states: Sequence[_HandoffStateTuple],
    target_states: Sequence[_TargetHandoffStateTuple],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    dynamic_validation_enabled: bool,
    transfer_eval_mode: TransferEvalMode,
) -> _TransferSelection:
    def _evaluate_pairs(
        pairs: Sequence[tuple[Optional[int], np.ndarray, Optional[float], float, int, np.ndarray, float, float]]
    ) -> Optional[_TransferSelection]:
        best_local: Optional[_TransferSelection] = None
        for src_idx, src_point, src_heading, src_trim, tgt_idx, tgt_point, tgt_heading, tgt_trim in pairs:
            sel = _select_transfer(
                np.asarray(src_point, dtype=float),
                None if src_heading is None else float(src_heading),
                np.asarray(tgt_point, dtype=float),
                float(tgt_heading),
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                caches=caches,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
                dynamic_validation_enabled=dynamic_validation_enabled,
                transfer_eval_mode=transfer_eval_mode,
            )
            if not sel.feasible:
                continue
            sel = _annotate_transfer_selection(
                sel,
                source_idx=src_idx,
                target_idx=tgt_idx,
                source_trim_distance_m=src_trim,
                target_trim_distance_m=tgt_trim,
            )
            if transfer_eval_mode == "screen":
                score = _strict_aware_screen_score(sel, survey_cfg=survey_cfg, fusion_cfg=fusion_cfg)
                sel = replace(
                    sel,
                    validation=TransferValidationResult(
                        feasible=sel.validation.feasible,
                        path_length_m=float(sel.validation.path_length_m),
                        completion_time_s=float(score),
                        reached_goal=sel.validation.reached_goal,
                        terminal_position_error_m=float(sel.validation.terminal_position_error_m),
                        terminal_heading_error_rad=float(sel.validation.terminal_heading_error_rad),
                    ),
                )
            if best_local is None or _selection_rank_key(sel) < _selection_rank_key(best_local):
                best_local = sel
        return best_local

    pair_batches = _build_state_pair_batches(
        source_states,
        target_states,
        survey_cfg=survey_cfg,
        fusion_cfg=fusion_cfg,
        transfer_eval_mode=transfer_eval_mode,
    )
    best_across_batches: Optional[_TransferSelection] = None
    for batch in pair_batches:
        best = _evaluate_pairs(batch)
        if best is not None:
            if transfer_eval_mode != "screen":
                return best
            if best_across_batches is None or _selection_rank_key(best) < _selection_rank_key(best_across_batches):
                best_across_batches = best
    if best_across_batches is not None:
        return best_across_batches
    return _infeasible_transfer_selection()


def _edge_transfer_for_index(
    patterns: Sequence[CandidatePattern],
    idx: int,
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    start_point: Optional[np.ndarray],
    start_heading: Optional[float],
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    dynamic_validation_enabled: bool,
    transfer_eval_mode: TransferEvalMode = "strict",
) -> _TransferSelection:
    cache_key = _edge_transfer_selection_cache_key(
        patterns,
        idx,
        survey_cfg=survey_cfg,
        fusion_cfg=fusion_cfg,
        start_point=start_point,
        start_heading=start_heading,
        avoidance_config=avoidance_config,
        planning_bounds=planning_bounds,
        dynamic_validation_enabled=dynamic_validation_enabled,
        transfer_eval_mode=transfer_eval_mode,
    )
    cached = caches.edge_transfer_selection_cache.get(cache_key)
    if cached is not None:
        caches.edge_transfer_selection_cache_hits += 1
        return cached
    cur = patterns[idx]
    if idx == 0:
        selection = _select_start_transition(
            start_point,
            start_heading,
            cur,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            caches=caches,
            obstacles=obstacles,
            avoidance_config=avoidance_config,
            planning_bounds=planning_bounds,
            dynamic_validation_enabled=dynamic_validation_enabled,
            transfer_eval_mode=transfer_eval_mode,
        )
    else:
        prev = patterns[idx - 1]
        selection = _select_pattern_transition(
            prev,
            cur,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            caches=caches,
            obstacles=obstacles,
            avoidance_config=avoidance_config,
            planning_bounds=planning_bounds,
            dynamic_validation_enabled=dynamic_validation_enabled,
            transfer_eval_mode=transfer_eval_mode,
        )
    caches.edge_transfer_selection_cache[cache_key] = selection
    return selection


def _zero_transfer_selection() -> _TransferSelection:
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


def _infeasible_transfer_selection(
    *,
    solver_status: str = "infeasible",
    guide_source: str = "none",
    guide_generation_stage: str = "direct",
    short_turn_passthrough_blocked: bool = False,
) -> _TransferSelection:
    validation = TransferValidationResult(
        feasible=False,
        path_length_m=float("inf"),
        completion_time_s=float("inf"),
        reached_goal=False,
        terminal_position_error_m=float("inf"),
        terminal_heading_error_rad=float("inf"),
    )
    return _TransferSelection(
        feasible=False,
        path=np.zeros((0, 2), dtype=float),
        geom_length_m=float("inf"),
        validation=validation,
        source="infeasible",
        guide_source=str(guide_source),
        guide_generation_stage=str(guide_generation_stage),
        solver_status=str(solver_status),
        short_turn_passthrough_blocked=bool(short_turn_passthrough_blocked),
    )


def _surrogate_transfer_selection(
    prev_point: np.ndarray,
    prev_heading: Optional[float],
    next_point: np.ndarray,
    next_heading: Optional[float],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
) -> _TransferSelection:
    p0 = np.asarray(prev_point, dtype=float).reshape(2)
    p1 = np.asarray(next_point, dtype=float).reshape(2)
    pts = np.vstack([p0, p1])
    if pts.shape[0] < 2 or not np.all(np.isfinite(pts)):
        return _infeasible_transfer_selection(solver_status="surrogate_invalid")

    geom_length = _polyline_length(pts)
    path_heading = _path_endpoint_heading(pts, at_start=True)
    heading_jump = 0.0
    if prev_heading is not None:
        heading_jump += abs(_wrap_to_pi(float(path_heading) - float(prev_heading)))
    if next_heading is not None:
        heading_jump += abs(_wrap_to_pi(float(next_heading) - float(path_heading)))

    turn_radius = float(survey_cfg.resolved_turn_radius())
    short_turn_penalty = 0.0
    if _state_pair_is_short_turn(
        p0,
        prev_heading,
        p1,
        next_heading,
        survey_cfg=survey_cfg,
        fusion_cfg=fusion_cfg,
    ):
        short_turn_penalty += 2.0

    obstacle_penalty = 0.0
    terminal_pos_error = 0.0
    if bool(fusion_cfg.obstacle_avoidance):
        cfg = avoidance_config or AvoidanceConfig()
        report = path_clearance_report(
            pts,
            obstacles,
            inflation=float(cfg.inflation),
            sample_ds=float(cfg.sample_ds),
        )
        if report.raw_collision:
            obstacle_penalty += 4.0
            terminal_pos_error += 0.25
        if report.inflated_collision:
            obstacle_penalty += 2.0
            terminal_pos_error += 0.25
        if np.isfinite(turn_radius) and turn_radius > 0.0 and np.isfinite(float(report.min_inflated_clearance_m)):
            obstacle_penalty += max(0.0, min(turn_radius, turn_radius - float(report.min_inflated_clearance_m)))

    completion_time = (
        geom_length / max(float(survey_cfg.alpha_v), 1e-6)
        + heading_jump / max(float(survey_cfg.alpha_w), 1e-6)
        + short_turn_penalty
        + obstacle_penalty
    )
    validation = TransferValidationResult(
        feasible=True,
        path_length_m=float(geom_length),
        completion_time_s=float(completion_time),
        reached_goal=True,
        terminal_position_error_m=float(terminal_pos_error),
        terminal_heading_error_rad=float(heading_jump),
    )
    return _TransferSelection(
        feasible=True,
        path=pts,
        geom_length_m=float(geom_length),
        validation=validation,
        source="surrogate_straight",
        guide_source="surrogate_straight",
        guide_generation_stage="surrogate",
        solver_status="surrogate_scored",
    )


def _select_transfer(
    prev_point: Optional[np.ndarray],
    prev_heading: Optional[float],
    next_point: np.ndarray,
    next_heading: Optional[float],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    caches: _PlannerCaches,
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    dynamic_validation_enabled: bool,
    transfer_eval_mode: TransferEvalMode = "strict",
) -> _TransferSelection:
    if prev_point is None:
        return _zero_transfer_selection()

    p0 = np.asarray(prev_point, dtype=float).reshape(2)
    p1 = np.asarray(next_point, dtype=float).reshape(2)
    if float(np.linalg.norm(p1 - p0)) <= 1e-9:
        heading_err = 0.0
        if prev_heading is not None and next_heading is not None:
            heading_err = abs(_wrap_to_pi(float(next_heading) - float(prev_heading)))
        if heading_err <= np.deg2rad(10.0):
            return _zero_transfer_selection()
        return _infeasible_transfer_selection()

    eval_mode = str(transfer_eval_mode)
    if eval_mode not in {"surrogate", "geometry", "screen", "strict"}:
        eval_mode = "strict" if dynamic_validation_enabled else "geometry"
    if eval_mode == "surrogate":
        caches.runtime_stats.surrogate_edge_evals += 1
    elif eval_mode == "geometry":
        caches.runtime_stats.guide_edge_evals += 1
    elif eval_mode == "screen":
        caches.runtime_stats.screen_edge_evals += 1
    else:
        caches.runtime_stats.strict_edge_evals += 1

    if eval_mode == "surrogate":
        return _surrogate_transfer_selection(
            p0,
            prev_heading,
            p1,
            next_heading,
            survey_cfg=survey_cfg,
            fusion_cfg=fusion_cfg,
            obstacles=obstacles,
            avoidance_config=avoidance_config,
        )

    if eval_mode == "strict":
        requested_transfer_mode = fusion_cfg.transfer_mode
    elif eval_mode == "screen":
        requested_transfer_mode = (
            "screen_guide"
            if fusion_cfg.transfer_mode in {"cbf_mpc_guided", "se2_hybrid"}
            else fusion_cfg.transfer_mode
        )
    else:
        if (
            str(fusion_cfg.planner_speed_mode) == "fast_search_strict_finalize"
            and fusion_cfg.transfer_mode in {"cbf_mpc_guided", "se2_hybrid"}
        ):
            requested_transfer_mode = "screen_guide"
        else:
            requested_transfer_mode = _geometry_transfer_mode(fusion_cfg.transfer_mode)
    tracking_r = max(0.5 * survey_cfg.effective_swath_width(), 0.5)
    cbf_cfg = _cbf_mpc_config(survey_cfg, fusion_cfg)
    candidate_transfer_mode = requested_transfer_mode
    profile_avoidance_config = avoidance_config or _avoidance_config(
        survey_cfg,
        fusion_cfg,
        stage="screen" if eval_mode == "screen" else "strict",
    )
    edge_profile = _edge_search_profile(
        p0,
        prev_heading,
        p1,
        next_heading,
        survey_cfg=survey_cfg,
        fusion_cfg=fusion_cfg,
        caches=caches,
        obstacles=obstacles,
        avoidance_config=profile_avoidance_config,
        planning_bounds=planning_bounds,
    )
    search_policy = _transfer_search_policy(
        requested_transfer_mode,
        eval_mode,
        edge_profile,
        survey_cfg=survey_cfg,
        fusion_cfg=fusion_cfg,
    )

    def _load_candidates(
        cfg_override: Optional[AvoidanceConfig],
        *,
        search_policy_override: Optional[TransferSearchPolicy] = None,
    ) -> tuple[List[TransferCandidatePath], tuple[object, ...], AvoidanceConfig]:
        cfg = cfg_override or avoidance_config or _avoidance_config(survey_cfg, fusion_cfg)
        if eval_mode == "screen":
            cfg = _avoidance_config(survey_cfg, fusion_cfg, stage="screen") if cfg_override is None and avoidance_config is None else replace(
                cfg,
                heading_bins=max(8, int(fusion_cfg.screen_hybrid_heading_bins)),
                max_expansions=max(1, int(fusion_cfg.screen_hybrid_max_expansions)),
                astar_max_expansions=max(1, int(fusion_cfg.screen_astar_max_expansions)),
                candidate_budget=max(1, int(fusion_cfg.screen_transfer_candidate_budget)),
                family_early_stop=bool(fusion_cfg.screen_family_early_stop),
            )
        candidate_start_heading = prev_heading
        candidate_goal_heading = next_heading
        if eval_mode == "geometry" and candidate_transfer_mode == "se2_hybrid":
            candidate_start_heading = None
            candidate_goal_heading = None
        active_policy = search_policy if search_policy_override is None else search_policy_override
        transfer_key = _transfer_key(
            p0,
            candidate_start_heading,
            p1,
            candidate_goal_heading,
            survey_cfg.resolved_turn_radius(),
            candidate_transfer_mode,
            cfg,
            active_policy,
        )
        connector_candidates = caches.connector_cache.get(transfer_key)
        if connector_candidates is None:
            bounds = planning_bounds
            if bounds is None:
                bounds = compute_bounds_from_points([np.vstack([p0, p1])], None, padding=0.0)
            obstacle_query_cache = _get_obstacle_query_cache(
                caches,
                obstacles=obstacles if fusion_cfg.obstacle_avoidance else None,
                bounds=bounds,
                config=cfg,
            )
            connector_candidates = build_transfer_candidates(
                p0,
                p1,
                obstacles=obstacles if fusion_cfg.obstacle_avoidance else None,
                bounds=bounds,
                config=cfg,
                transfer_mode=candidate_transfer_mode,
                turn_radius=float(survey_cfg.resolved_turn_radius()),
                start_heading=candidate_start_heading,
                goal_heading=candidate_goal_heading,
                search_policy=active_policy,
                short_turn_hint=bool(edge_profile.short_turn),
                straight_blocked_hint=bool(edge_profile.straight_blocked),
                query_cache=obstacle_query_cache,
            )
            caches.connector_cache[transfer_key] = connector_candidates
        else:
            caches.transfer_cache_hits += 1
        return connector_candidates, transfer_key, cfg

    def _pick_best(
        connector_candidates: Sequence[TransferCandidatePath],
        transfer_key: tuple[object, ...],
        cfg: AvoidanceConfig,
        *,
        allow_forced_orbit_retry: bool = True,
    ) -> Optional[_TransferSelection]:
        best: Optional[_TransferSelection] = None
        strict_sources = _strict_allowed_transfer_sources(
            requested_transfer_mode,
            strict_enabled=bool(fusion_cfg.strict_dynamic_connectors),
            guide_only=eval_mode != "strict",
        )
        failure_flags: Set[str] = set()
        blocked_short_turn = False
        for idx, candidate in enumerate(connector_candidates[: max(1, int(len(connector_candidates)))]):
            candidate_path = np.asarray(candidate.path, dtype=float)
            original_source = str(candidate.source)
            final_source = original_source
            guide_source = original_source
            corridor_input_guide_source = "none"
            corridor_centerline_smoothed = False
            corridor_trim_distance_m = 0.0
            candidate_portal = getattr(candidate, "portal_point", None)
            portal_point = None if candidate_portal is None else np.asarray(candidate_portal, dtype=float).reshape(2)
            portal_clearance_m = float(getattr(candidate, "portal_clearance_m", float("inf")))
            guide_generation_stage = str(getattr(candidate, "guide_generation_stage", "direct"))
            orbit_used = bool(getattr(candidate, "orbit_used", False))
            orbit_direction = str(getattr(candidate, "orbit_direction", "none") or "none")
            candidate_orbit_center = getattr(candidate, "orbit_center", None)
            orbit_center = None if candidate_orbit_center is None else np.asarray(candidate_orbit_center, dtype=float).reshape(2)
            orbit_sweep_rad = float(getattr(candidate, "orbit_sweep_rad", 0.0))
            orbit_base_source = str(getattr(candidate, "orbit_base_source", "none"))
            orbit_prefix_end_index = getattr(candidate, "orbit_prefix_end_index", None)
            if orbit_prefix_end_index is not None:
                orbit_prefix_end_index = int(orbit_prefix_end_index)
            solver_status = "skipped"
            max_slack = 0.0
            qp_steps = 0
            solve_time_s = 0.0
            avg_linearization_iters = 0.0
            short_turn_edge = _state_pair_is_short_turn(
                p0,
                prev_heading,
                p1,
                next_heading,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
            )

            if eval_mode == "strict" and requested_transfer_mode == "cbf_mpc_guided":
                refined = _refine_corridor_guide(
                    candidate_path,
                    caches=caches,
                    guide_source=original_source,
                    start_point=p0,
                    goal_point=p1,
                    start_heading=prev_heading,
                    goal_heading=next_heading,
                    survey_cfg=survey_cfg,
                    fusion_cfg=fusion_cfg,
                    obstacles=obstacles,
                    avoidance_config=cfg,
                    planning_bounds=planning_bounds,
                    orbit_prefix_end_index=orbit_prefix_end_index,
                )
                if refined is not None:
                    candidate_path = np.asarray(refined.path, dtype=float)
                    guide_source = str(refined.refined_source)
                    guide_generation_stage = str(refined.guide_generation_stage)
                    corridor_input_guide_source = str(refined.input_guide_source)
                    corridor_centerline_smoothed = bool(refined.centerline_smoothed)
                    corridor_trim_distance_m = float(refined.trim_distance_m)
                    orbit_prefix_end_index = refined.orbit_prefix_end_index
                    final_source = guide_source
                elif _orbit_base_source_name(original_source) in {"astar_raw", "portal_astar_raw"}:
                    failure_flags.add("corridor_refinement_failed")
                    continue

            strict_source = guide_source if eval_mode == "strict" else original_source
            if strict_sources is not None and strict_source not in strict_sources:
                if eval_mode == "strict" and _orbit_base_source_name(original_source) in {"astar_raw", "portal_astar_raw"}:
                    failure_flags.add("raw_only_rejected")
                else:
                    failure_flags.add("no_strict_guide")
                continue

            if eval_mode == "strict" and requested_transfer_mode == "cbf_mpc_guided" and candidate.source != "direct_dubins":
                effective_cbf_cfg = cbf_cfg
                if short_turn_edge:
                    trust_scale = min(max(float(fusion_cfg.cbf_short_turn_trust_region_scale), 1e-3), 1.0)
                    effective_cbf_cfg = replace(
                        cbf_cfg,
                        horizon=max(
                            int(cbf_cfg.horizon),
                            int(cbf_cfg.horizon + max(0, int(getattr(fusion_cfg, "cbf_short_turn_horizon_bonus", 0)))),
                        ),
                        dt=max(
                            1e-3,
                            min(float(cbf_cfg.dt), float(cbf_cfg.dt) * max(float(getattr(fusion_cfg, "cbf_short_turn_dt_scale", 1.0)), 1e-3)),
                        ),
                        guide_resample_ds=max(
                            1e-3,
                            min(
                                float(cbf_cfg.guide_resample_ds),
                                float(cbf_cfg.guide_resample_ds)
                                * max(float(getattr(fusion_cfg, "cbf_short_turn_guide_resample_ds_scale", 1.0)), 1e-3),
                            ),
                        ),
                        a_max=max(float(cbf_cfg.a_max), float(cbf_cfg.a_max) * max(float(getattr(fusion_cfg, "cbf_short_turn_a_max_scale", 1.0)), 1.0)),
                        max_linearization_iters=max(
                            int(cbf_cfg.max_linearization_iters),
                            int(cbf_cfg.max_linearization_iters + fusion_cfg.cbf_short_turn_extra_linearization_iters),
                        ),
                        trust_region_xy=max(float(cbf_cfg.trust_region_xy) * trust_scale, 1e-3),
                        trust_region_psi=max(float(cbf_cfg.trust_region_psi) * trust_scale, 1e-3),
                        trust_region_u=max(float(cbf_cfg.trust_region_u) * trust_scale, 1e-3),
                        terminal_heading_weight=max(
                            float(cbf_cfg.terminal_heading_weight),
                            float(getattr(fusion_cfg, "cbf_short_turn_terminal_heading_weight_scale", 1.5))
                            * float(cbf_cfg.terminal_heading_weight),
                        ),
                    )
                cbf_key = transfer_key + (
                    "cbf",
                    tuple(int(round(float(v) * 1e6)) for v in candidate_path.reshape(-1)),
                    round(float(effective_cbf_cfg.dt), 6),
                    int(effective_cbf_cfg.horizon),
                    round(float(effective_cbf_cfg.a_max), 6),
                    round(float(effective_cbf_cfg.cbf_alpha), 6),
                    int(effective_cbf_cfg.max_linearization_iters),
                    round(float(effective_cbf_cfg.trust_region_xy), 6),
                    round(float(effective_cbf_cfg.trust_region_psi), 6),
                    round(float(effective_cbf_cfg.trust_region_u), 6),
                    round(float(effective_cbf_cfg.terminal_heading_weight), 6),
                )
                cbf_result = caches.cbf_connector_cache.get(cbf_key)
                if cbf_result is None:
                    bounds = planning_bounds
                    if bounds is None:
                        bounds = compute_bounds_from_points([np.vstack([p0, p1]), candidate_path], None, padding=0.0)
                    cbf_result = build_cbf_mpc_guided_connector(
                        p0,
                        p1,
                        guide_path=candidate_path,
                        guide_source=str(candidate.source),
                        obstacles=obstacles if fusion_cfg.obstacle_avoidance else None,
                        bounds=bounds,
                        inflation=float(cfg.inflation),
                        start_heading=prev_heading,
                        goal_heading=next_heading,
                        config=effective_cbf_cfg,
                    )
                    caches.cbf_connector_cache[cbf_key] = cbf_result
                    caches.runtime_stats.cbf_calls += 1
                    caches.runtime_stats.cbf_s += float(cbf_result.solve_time_s)
                else:
                    caches.cbf_cache_hits += 1
                if not cbf_result.feasible:
                    if "short_turn_blocked" in str(cbf_result.solver_status):
                        blocked_short_turn = True
                    failure_flags.add("cbf_infeasible")
                    continue
                candidate_path = np.asarray(cbf_result.path, dtype=float)
                final_source = str(cbf_result.final_source)
                guide_source = str(cbf_result.guide_source)
                solver_status = str(cbf_result.solver_status)
                max_slack = float(cbf_result.max_slack)
                qp_steps = int(cbf_result.qp_solves)
                solve_time_s = float(cbf_result.solve_time_s)
                avg_linearization_iters = float(cbf_result.avg_linearization_iters)
            elif eval_mode == "strict" and requested_transfer_mode == "cbf_mpc_guided":
                final_source = "direct_dubins"
                guide_source = str(candidate.source)
                solver_status = "direct_fast_path"

            eval_key = transfer_key + (eval_mode, idx, final_source, tuple(int(round(float(v) * 1e6)) for v in candidate_path.reshape(-1)))
            if eval_mode == "strict":
                validation = caches.strict_eval_cache.get(eval_key)
            else:
                validation = caches.dynamic_eval_cache.get(eval_key)
            if validation is None:
                if eval_mode == "strict":
                    eval_t0 = time.perf_counter()
                    validation = evaluate_open_transfer_path(
                        candidate_path,
                        r=tracking_r,
                        u_des=float(survey_cfg.alpha_v),
                        yaw_rate_limit=float(survey_cfg.alpha_w),
                        start_heading=prev_heading,
                        goal_heading=next_heading,
                    )
                    caches.runtime_stats.sixdof_calls += 1
                    caches.runtime_stats.sixdof_s += time.perf_counter() - eval_t0
                    caches.strict_eval_cache[eval_key] = validation
                elif eval_mode == "screen":
                    validation = _screen_transfer_validation(
                        candidate_path,
                        prev_heading=prev_heading,
                        next_heading=next_heading,
                        survey_cfg=survey_cfg,
                        source=str(candidate.source),
                        orbit_sweep_rad=orbit_sweep_rad,
                    )
                    caches.dynamic_eval_cache[eval_key] = validation
                else:
                    geom_length = _polyline_length(candidate_path)
                    validation = TransferValidationResult(
                        feasible=True,
                        path_length_m=geom_length,
                        completion_time_s=geom_length / max(float(survey_cfg.alpha_v), 1e-6),
                        reached_goal=True,
                        terminal_position_error_m=0.0,
                        terminal_heading_error_rad=0.0,
                    )
                    caches.dynamic_eval_cache[eval_key] = validation
            else:
                if eval_mode == "strict":
                    caches.strict_eval_cache_hits += 1
                else:
                    caches.dynamic_eval_cache_hits += 1

            if not validation.feasible:
                if eval_mode == "strict":
                    failure_flags.add("sixdof_infeasible")
                continue
            if strict_sources is not None:
                report = _selection_clearance_report(
                    candidate_path,
                    caches=caches,
                    obstacles=obstacles,
                    avoidance_config=cfg,
                    planning_bounds=planning_bounds,
                )
                if report.raw_collision or report.inflated_collision:
                    continue
            selection = _TransferSelection(
                feasible=True,
                path=np.asarray(candidate_path, dtype=float),
                geom_length_m=float(validation.path_length_m),
                validation=validation,
                source=final_source,
                guide_source=guide_source,
                portal_point=portal_point,
                portal_clearance_m=portal_clearance_m,
                guide_generation_stage=guide_generation_stage,
                solver_status=solver_status,
                max_slack=max_slack,
                qp_steps=qp_steps,
                solve_time_s=solve_time_s,
                avg_linearization_iters=avg_linearization_iters,
                short_turn_passthrough_blocked=("short_turn_blocked" in str(solver_status)),
                corridor_input_guide_source=corridor_input_guide_source,
                corridor_centerline_smoothed=corridor_centerline_smoothed,
                corridor_trim_distance_m=corridor_trim_distance_m,
                orbit_used=orbit_used,
                orbit_direction=orbit_direction,
                orbit_center=orbit_center,
                orbit_sweep_rad=orbit_sweep_rad,
                orbit_base_source=orbit_base_source,
                orbit_prefix_end_index=orbit_prefix_end_index,
            )
            if best is None:
                best = selection
                continue
            best_key = (float(best.geom_length_m), float(best.validation.completion_time_s))
            cur_key = (float(selection.geom_length_m), float(selection.validation.completion_time_s))
            if cur_key < best_key:
                best = selection
        if best is not None:
            return best
        if (
            allow_forced_orbit_retry
            and eval_mode == "strict"
            and requested_transfer_mode == "cbf_mpc_guided"
            and bool(getattr(fusion_cfg, "strict_orbit_retry_on_dynamic_failure", True))
            and bool(fusion_cfg.orbit_reorientation_enabled)
            and not any(_is_orbit_source(str(candidate.source)) for candidate in connector_candidates)
            and (
                bool(edge_profile.short_turn)
                or bool(blocked_short_turn)
                or "cbf_infeasible" in failure_flags
                or "sixdof_infeasible" in failure_flags
            )
        ):
            forced_orbit_policy = TransferSearchPolicy(
                family_order=("orbit",),
                early_stop=False,
                max_candidates_per_family=max(
                    1,
                    int(getattr(fusion_cfg, "strict_orbit_retry_candidate_limit", max(int(fusion_cfg.orbit_candidate_limit), 1))),
                ),
                allow_portal=False,
                allow_astar=False,
                allow_orbit=True,
                orbit_requires_failure=False,
                orbit_short_turn_only=False,
            )
            forced_orbit_cfg = replace(
                cfg,
                orbit_max_sweep_rad=max(float(cfg.orbit_max_sweep_rad), 2.0 * np.pi),
                orbit_max_trials_per_direction=max(
                    int(getattr(cfg, "orbit_max_trials_per_direction", 1)),
                    int(getattr(fusion_cfg, "strict_orbit_retry_trials_per_direction", 2)),
                ),
                orbit_candidate_limit=max(
                    int(cfg.orbit_candidate_limit),
                    int(getattr(fusion_cfg, "strict_orbit_retry_candidate_limit", max(int(cfg.orbit_candidate_limit), 1))),
                ),
            )
            orbit_candidates, orbit_transfer_key, orbit_cfg = _load_candidates(
                forced_orbit_cfg,
                search_policy_override=forced_orbit_policy,
            )
            orbit_candidates = [candidate for candidate in orbit_candidates if _is_orbit_source(str(candidate.source))]
            if orbit_candidates:
                orbit_best = _pick_best(
                    orbit_candidates,
                    orbit_transfer_key,
                    orbit_cfg,
                    allow_forced_orbit_retry=False,
                )
                if orbit_best is not None and orbit_best.feasible:
                    return orbit_best
        if eval_mode != "strict":
            return None
        if "sixdof_infeasible" in failure_flags:
            return _infeasible_transfer_selection(
                solver_status="strict_6dof_infeasible",
                guide_source="none",
                guide_generation_stage="strict_validate",
                short_turn_passthrough_blocked=blocked_short_turn,
            )
        if "cbf_infeasible" in failure_flags:
            return _infeasible_transfer_selection(
                solver_status="strict_cbf_infeasible",
                guide_source="none",
                guide_generation_stage="cbf_finalize",
                short_turn_passthrough_blocked=blocked_short_turn,
            )
        if "corridor_refinement_failed" in failure_flags:
            return _infeasible_transfer_selection(
                solver_status="strict_corridor_refinement_failed",
                guide_source="none",
                guide_generation_stage="corridor_refined",
                short_turn_passthrough_blocked=blocked_short_turn,
            )
        if "raw_only_rejected" in failure_flags:
            return _infeasible_transfer_selection(
                solver_status="strict_raw_only_guide_rejected",
                guide_source="none",
                guide_generation_stage="guide_filter",
                short_turn_passthrough_blocked=blocked_short_turn,
            )
        if "no_strict_guide" in failure_flags:
            return _infeasible_transfer_selection(
                solver_status="strict_no_guide",
                guide_source="none",
                guide_generation_stage="guide_filter",
                short_turn_passthrough_blocked=blocked_short_turn,
            )
        return _infeasible_transfer_selection(
            solver_status="strict_infeasible",
            guide_source="none",
            guide_generation_stage="strict_finalize",
            short_turn_passthrough_blocked=blocked_short_turn,
        )

    connector_candidates, transfer_key, active_cfg = _load_candidates(avoidance_config)
    if not connector_candidates:
        if eval_mode == "geometry" and not fusion_cfg.strict_dynamic_connectors:
            geom_length = float(np.linalg.norm(p1 - p0))
            validation = TransferValidationResult(
                feasible=True,
                path_length_m=geom_length,
                completion_time_s=geom_length / max(float(survey_cfg.alpha_v), 1e-6),
                reached_goal=True,
                terminal_position_error_m=0.0,
                terminal_heading_error_rad=0.0,
            )
            return _TransferSelection(
                feasible=True,
                path=np.vstack([p0, p1]),
                geom_length_m=geom_length,
                validation=validation,
                source="geometry_straight_fallback",
                guide_source="geometry_straight_fallback",
                guide_generation_stage="direct",
                solver_status="geometry_straight_fallback",
            )
        return _infeasible_transfer_selection()

    best = _pick_best(connector_candidates, transfer_key, active_cfg)
    if best is not None and (best.feasible or not (eval_mode == "strict" and candidate_transfer_mode == "se2_hybrid")):
        return best

    if eval_mode == "strict" and candidate_transfer_mode == "se2_hybrid":
        retry_cfg = _expanded_dynamic_retry_config(active_cfg)
        retry_key = _transfer_key(
            p0,
            prev_heading,
            p1,
            next_heading,
            survey_cfg.resolved_turn_radius(),
            candidate_transfer_mode,
            retry_cfg,
            search_policy,
        )
        if retry_key != transfer_key:
            retry_candidates, retry_transfer_key, _ = _load_candidates(retry_cfg)
            retry_best = _pick_best(retry_candidates, retry_transfer_key, retry_cfg)
            if retry_best is not None:
                return retry_best

    if best is not None:
        return best
    return _infeasible_transfer_selection()


def _screen_transfer_validation(
    path: np.ndarray,
    *,
    prev_heading: Optional[float],
    next_heading: Optional[float],
    survey_cfg: USVSurveyConfig,
    source: str,
    orbit_sweep_rad: float = 0.0,
) -> TransferValidationResult:
    pts = np.asarray(path, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2 or not np.all(np.isfinite(pts)):
        return TransferValidationResult(
            feasible=False,
            path_length_m=float("inf"),
            completion_time_s=float("inf"),
            reached_goal=False,
            terminal_position_error_m=float("inf"),
            terminal_heading_error_rad=float("inf"),
        )

    geom_length = _polyline_length(pts)
    start_path_heading = _path_endpoint_heading(pts, at_start=True)
    end_path_heading = _path_endpoint_heading(pts, at_start=False)
    heading_jump = 0.0
    if prev_heading is not None:
        heading_jump += abs(_wrap_to_pi(float(start_path_heading) - float(prev_heading)))
    if next_heading is not None:
        heading_jump += abs(_wrap_to_pi(float(next_heading) - float(end_path_heading)))

    curvature_penalty = _screen_curvature_penalty(pts, resolved_turn_radius=float(survey_cfg.resolved_turn_radius()))
    base_source = _orbit_base_source_name(str(source))
    source_penalty = {
        "direct_dubins": 0.0,
        "se2_hybrid": 0.1,
        "portal_se2_hybrid": 0.25,
        "portal_astar_raw": 0.75,
    }.get(base_source, 0.5)
    if _is_orbit_source(str(source)):
        source_penalty += 0.15 + 0.15 * min(max(float(orbit_sweep_rad), 0.0), np.pi) / np.pi
    time_cost = (
        geom_length / max(float(survey_cfg.alpha_v), 1e-6)
        + heading_jump / max(float(survey_cfg.alpha_w), 1e-6)
        + curvature_penalty
        + source_penalty
    )
    return TransferValidationResult(
        feasible=True,
        path_length_m=float(geom_length),
        completion_time_s=float(time_cost),
        reached_goal=True,
        terminal_position_error_m=0.0,
        terminal_heading_error_rad=float(heading_jump),
    )


def _path_endpoint_heading(points: np.ndarray, *, at_start: bool) -> float:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0
    if at_start:
        delta = np.asarray(pts[1] - pts[0], dtype=float)
    else:
        delta = np.asarray(pts[-1] - pts[-2], dtype=float)
    return float(np.arctan2(delta[1], delta[0]))


def _screen_curvature_penalty(points: np.ndarray, *, resolved_turn_radius: float) -> float:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 3 or not np.isfinite(resolved_turn_radius) or float(resolved_turn_radius) <= 0.0:
        return 0.0
    best_radius = float("inf")
    for idx in range(1, pts.shape[0] - 1):
        v1 = np.asarray(pts[idx] - pts[idx - 1], dtype=float)
        v2 = np.asarray(pts[idx + 1] - pts[idx], dtype=float)
        l1 = float(np.linalg.norm(v1))
        l2 = float(np.linalg.norm(v2))
        if l1 <= 1e-9 or l2 <= 1e-9:
            continue
        dot = float(np.dot(v1 / l1, v2 / l2))
        dot = max(-1.0, min(1.0, dot))
        theta = float(np.arccos(dot))
        if theta <= np.deg2rad(5.0):
            continue
        denom = max(2.0 * np.sin(theta * 0.5), 1e-6)
        local_radius = min(l1, l2) / denom
        best_radius = min(best_radius, float(local_radius))
    if not np.isfinite(best_radius):
        return 0.0
    if best_radius >= float(resolved_turn_radius):
        return 0.0
    deficit_ratio = max(0.0, float(resolved_turn_radius - best_radius)) / max(float(resolved_turn_radius), 1e-6)
    return float(2.0 * deficit_ratio)


def _strict_aware_screen_score(
    selection: _TransferSelection,
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
) -> float:
    base = float(selection.validation.completion_time_s)
    geom = max(float(selection.geom_length_m), 1e-6)
    heading_ratio = float(selection.validation.terminal_heading_error_rad) / geom
    turn_radius = float(survey_cfg.resolved_turn_radius())
    score = base
    source = str(selection.guide_source or selection.source)
    base_source = _orbit_base_source_name(source)
    if base_source in {"astar_raw", "portal_astar_raw"}:
        score += 1.25
        if base_source == "portal_astar_raw":
            score += 0.5
    elif base_source in {"portal_se2_hybrid"}:
        score += 0.15
    elif base_source in {"se2_hybrid"}:
        score -= 0.05
    if bool(selection.orbit_used):
        score += 0.2 + 0.25 * min(max(float(selection.orbit_sweep_rad), 0.0), np.pi) / np.pi
    if selection.portal_point is not None and np.isfinite(float(selection.portal_clearance_m)):
        score += max(0.0, turn_radius - float(selection.portal_clearance_m))
    trim_total = float(selection.source_trim_distance_m + selection.target_trim_distance_m)
    if trim_total > 1e-9:
        score -= min(trim_total, turn_radius)
    if _state_pair_is_short_turn(
        np.asarray(selection.path[0], dtype=float) if np.asarray(selection.path).size else np.zeros((2,), dtype=float),
        None,
        np.asarray(selection.path[-1], dtype=float) if np.asarray(selection.path).size else np.zeros((2,), dtype=float),
        None,
        survey_cfg=survey_cfg,
        fusion_cfg=fusion_cfg,
    ):
        score += 0.5
    if geom < max(float(fusion_cfg.short_turn_length_factor) * turn_radius, 1e-6) and heading_ratio > 0.75:
        score += 2.0
        if trim_total <= 1e-9:
            score += 2.0
        if base_source == "portal_astar_raw":
            score += 1.0
    return float(score)


def _polyline_length(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _transfer_key(
    p0: np.ndarray,
    h0: Optional[float],
    p1: np.ndarray,
    h1: Optional[float],
    turn_radius: float,
    transfer_mode: str,
    avoidance_config: Optional[AvoidanceConfig],
    search_policy: Optional[TransferSearchPolicy],
) -> tuple[object, ...]:
    cfg_key = None
    if avoidance_config is not None:
        cfg_key = (
            round(float(avoidance_config.inflation), 6),
            round(float(avoidance_config.grid_resolution), 6),
            int(avoidance_config.heading_bins),
            round(float(avoidance_config.primitive_step_m), 6),
            int(avoidance_config.max_expansions),
            int(getattr(avoidance_config, "astar_max_expansions", avoidance_config.max_expansions)),
            int(avoidance_config.candidate_budget),
            bool(getattr(avoidance_config, "family_early_stop", True)),
            bool(avoidance_config.portal_enabled),
            int(avoidance_config.portal_candidate_limit),
            round(float(avoidance_config.portal_endpoint_margin_m), 6),
            bool(avoidance_config.orbit_reorientation_enabled),
            bool(getattr(avoidance_config, "orbit_coarse_to_fine", True)),
            round(float(getattr(avoidance_config, "orbit_coarse_sweep_step_rad", avoidance_config.orbit_sweep_step_rad)), 6),
            round(float(avoidance_config.orbit_max_sweep_rad), 6),
            round(float(avoidance_config.orbit_sweep_step_rad), 6),
            int(getattr(avoidance_config, "orbit_max_trials_per_direction", 1)),
            int(avoidance_config.orbit_candidate_limit),
        )
    policy_key = None
    if search_policy is not None:
        policy_key = (
            tuple(str(name) for name in search_policy.family_order),
            bool(search_policy.early_stop),
            int(search_policy.max_candidates_per_family),
            bool(search_policy.allow_portal),
            bool(search_policy.allow_astar),
            bool(search_policy.allow_orbit),
            bool(search_policy.orbit_requires_failure),
            bool(search_policy.orbit_short_turn_only),
        )
    return (
        tuple(np.round(np.asarray(p0, dtype=float), 6)),
        None if h0 is None else round(float(h0), 6),
        tuple(np.round(np.asarray(p1, dtype=float), 6)),
        None if h1 is None else round(float(h1), 6),
        round(float(turn_radius), 6) if np.isfinite(turn_radius) else "inf",
        str(transfer_mode),
        cfg_key,
        policy_key,
    )


def _geometry_transfer_mode(transfer_mode: str) -> str:
    if transfer_mode == "cbf_mpc_guided":
        return "se2_hybrid"
    if transfer_mode == "se2_hybrid":
        return "dubins"
    return transfer_mode


def _strict_allowed_transfer_sources(
    transfer_mode: str,
    *,
    strict_enabled: bool,
    guide_only: bool = False,
) -> Optional[set[str]]:
    if not strict_enabled:
        return None
    if transfer_mode == "cbf_mpc_guided":
        out = {
            "direct_dubins",
            "orbit_direct_dubins",
            "se2_hybrid",
            "orbit_se2_hybrid",
            "portal_se2_hybrid",
            "orbit_portal_se2_hybrid",
            "corridor_refined_from_astar",
            "corridor_refined_from_portal",
            "orbit_corridor_refined_from_astar",
            "orbit_corridor_refined_from_portal",
        }
        if guide_only:
            out.update({"portal_astar_raw", "astar_raw", "orbit_portal_astar_raw", "orbit_astar_raw"})
        return out
    if transfer_mode == "se2_hybrid":
        out = {"direct_dubins", "orbit_direct_dubins", "se2_hybrid", "orbit_se2_hybrid", "portal_se2_hybrid", "orbit_portal_se2_hybrid"}
        if guide_only:
            out.update({"portal_astar_raw", "orbit_portal_astar_raw"})
        return out
    if transfer_mode == "dubins":
        return {"direct_dubins", "orbit_direct_dubins"}
    return None


def _selection_clearance_report(
    path: np.ndarray,
    *,
    caches: Optional[_PlannerCaches] = None,
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]] = None,
) -> PathClearanceReport:
    cfg = avoidance_config or AvoidanceConfig()
    cache_key = _clearance_report_cache_key(path, avoidance_config=cfg)
    if caches is not None:
        cached = caches.clearance_report_cache.get(cache_key)
        if cached is not None:
            caches.clearance_report_cache_hits += 1
            return cached
    query_cache = None
    if caches is not None and planning_bounds is not None and obstacles is not None:
        query_cache = _get_obstacle_query_cache(
            caches,
            obstacles=obstacles,
            bounds=planning_bounds,
            config=cfg,
        )
    report = path_clearance_report(
        path,
        obstacles,
        inflation=float(cfg.inflation),
        sample_ds=float(cfg.sample_ds),
        query_cache=query_cache,
    )
    if caches is not None:
        caches.clearance_report_cache[cache_key] = report
    return report


def _transfer_diagnostic_entry(
    idx: int,
    patterns: Sequence[CandidatePattern],
    selection: _TransferSelection,
    *,
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
) -> dict[str, object]:
    report = _selection_clearance_report(selection.path, obstacles=obstacles, avoidance_config=avoidance_config)
    from_cell = None if idx == 0 else int(patterns[idx - 1].cell_id)
    to_cell = int(patterns[idx].cell_id)
    return {
        "edge_index": int(idx),
        "from_cell_id": from_cell,
        "to_cell_id": to_cell,
        "source": str(selection.source),
        "guide_source": str(selection.guide_source),
        "final_source": str(selection.source),
        "portal_used": bool(selection.portal_point is not None),
        "portal_point": None
        if selection.portal_point is None
        else [float(selection.portal_point[0]), float(selection.portal_point[1])],
        "portal_clearance_m": float(selection.portal_clearance_m),
        "orbit_used": bool(selection.orbit_used),
        "orbit_direction": str(selection.orbit_direction),
        "orbit_center": None
        if selection.orbit_center is None
        else [float(selection.orbit_center[0]), float(selection.orbit_center[1])],
        "orbit_sweep_rad": float(selection.orbit_sweep_rad),
        "orbit_base_source": str(selection.orbit_base_source),
        "orbit_prefix_end_index": None if selection.orbit_prefix_end_index is None else int(selection.orbit_prefix_end_index),
        "guide_generation_stage": str(selection.guide_generation_stage),
        "feasible": bool(selection.feasible),
        "raw_obstacle_clearance_ok": bool(not report.raw_collision),
        "inflated_obstacle_clearance_ok": bool(not report.inflated_collision),
        "min_raw_clearance_m": float(report.min_raw_clearance_m),
        "min_inflated_clearance_m": float(report.min_inflated_clearance_m),
        "solver_status": str(selection.solver_status),
        "max_slack": float(selection.max_slack),
        "qp_steps": int(selection.qp_steps),
        "solve_time_s": float(selection.solve_time_s),
        "avg_linearization_iters": float(selection.avg_linearization_iters),
        "source_path_index": None if selection.source_path_index is None else int(selection.source_path_index),
        "target_path_index": None if selection.target_path_index is None else int(selection.target_path_index),
        "source_trim_distance_m": float(selection.source_trim_distance_m),
        "target_trim_distance_m": float(selection.target_trim_distance_m),
        "short_turn_passthrough_blocked": bool(selection.short_turn_passthrough_blocked),
        "corridor_input_guide_source": str(selection.corridor_input_guide_source),
        "corridor_centerline_smoothed": bool(selection.corridor_centerline_smoothed),
        "corridor_trim_distance_m": float(selection.corridor_trim_distance_m),
        "completion_time_s": float(selection.validation.completion_time_s),
        "terminal_position_error_m": float(selection.validation.terminal_position_error_m),
        "terminal_heading_error_rad": float(selection.validation.terminal_heading_error_rad),
    }


def _aggregate_clearance_summary(diagnostics: Sequence[dict[str, object]]) -> dict[str, object]:
    if not diagnostics:
        return {
            "raw_obstacle_clearance_ok": True,
            "inflated_obstacle_clearance_ok": True,
        "min_raw_clearance_m": float("inf"),
        "min_inflated_clearance_m": float("inf"),
        "portal_transfer_count": 0,
        "orbit_transfer_count": 0,
        "orbit_max_sweep_rad": 0.0,
        "cbf_mpc_qp_solves": 0,
        "cbf_mpc_avg_iters": 0.0,
        "cbf_mpc_total_solve_time_s": 0.0,
            "cbf_mpc_max_slack": 0.0,
        }
    qp_steps = [int(d["qp_steps"]) for d in diagnostics]
    solve_times = [float(d["solve_time_s"]) for d in diagnostics]
    avg_iters = [float(d["avg_linearization_iters"]) for d in diagnostics if int(d["qp_steps"]) > 0]
    slacks = [float(d["max_slack"]) for d in diagnostics]
    return {
        "raw_obstacle_clearance_ok": bool(all(bool(d["raw_obstacle_clearance_ok"]) for d in diagnostics)),
        "inflated_obstacle_clearance_ok": bool(all(bool(d["inflated_obstacle_clearance_ok"]) for d in diagnostics)),
        "min_raw_clearance_m": float(min(float(d["min_raw_clearance_m"]) for d in diagnostics)),
        "min_inflated_clearance_m": float(min(float(d["min_inflated_clearance_m"]) for d in diagnostics)),
        "portal_transfer_count": int(sum(1 for d in diagnostics if bool(d["portal_used"]))),
        "orbit_transfer_count": int(sum(1 for d in diagnostics if bool(d["orbit_used"]))),
        "orbit_max_sweep_rad": float(max(float(d["orbit_sweep_rad"]) for d in diagnostics)),
        "cbf_mpc_qp_solves": int(sum(qp_steps)),
        "cbf_mpc_avg_iters": float(np.mean(avg_iters)) if avg_iters else 0.0,
        "cbf_mpc_total_solve_time_s": float(sum(solve_times)),
        "cbf_mpc_max_slack": float(max(slacks)) if slacks else 0.0,
    }


def _expanded_dynamic_retry_config(config: AvoidanceConfig) -> AvoidanceConfig:
    return AvoidanceConfig(
        inflation=float(config.inflation),
        grid_resolution=float(config.grid_resolution),
        sample_ds=float(config.sample_ds),
        bounds_padding=float(config.bounds_padding),
        heading_bins=max(int(config.heading_bins), 36),
        primitive_step_m=max(0.1, 0.8 * float(config.primitive_step_m)),
        max_expansions=max(int(config.max_expansions) * 2, int(config.max_expansions) + 4000),
        astar_max_expansions=max(
            int(getattr(config, "astar_max_expansions", config.max_expansions)) * 2,
            int(getattr(config, "astar_max_expansions", config.max_expansions)) + 4000,
        ),
        candidate_budget=max(int(config.candidate_budget) + 2, 4),
        family_early_stop=False,
        portal_enabled=bool(config.portal_enabled),
        portal_candidate_limit=max(int(config.portal_candidate_limit), 2),
        portal_endpoint_margin_m=float(config.portal_endpoint_margin_m),
        orbit_reorientation_enabled=bool(config.orbit_reorientation_enabled),
        orbit_coarse_to_fine=bool(getattr(config, "orbit_coarse_to_fine", True)),
        orbit_coarse_sweep_step_rad=float(
            getattr(config, "orbit_coarse_sweep_step_rad", config.orbit_sweep_step_rad)
        ),
        orbit_max_sweep_rad=float(config.orbit_max_sweep_rad),
        orbit_sweep_step_rad=float(config.orbit_sweep_step_rad),
        orbit_max_trials_per_direction=max(1, int(getattr(config, "orbit_max_trials_per_direction", 1))),
        orbit_candidate_limit=max(int(config.orbit_candidate_limit), 2),
    )


def _wrap_to_pi(angle: float) -> float:
    return (float(angle) + np.pi) % (2.0 * np.pi) - np.pi


def _concat_polyline(parts: Sequence[np.ndarray], tol: float = 1e-9) -> np.ndarray:
    out: List[np.ndarray] = []
    for seg in parts:
        pts = np.asarray(seg, dtype=float).reshape(-1, 2)
        for p in pts:
            if not out or float(np.linalg.norm(p - out[-1])) > tol:
                out.append(p.copy())
    if not out:
        return np.zeros((0, 2), dtype=float)
    return np.vstack(out)


def _slice_pattern_path(pattern: CandidatePattern, left_idx: int, right_idx: int) -> np.ndarray:
    pts = np.asarray(pattern.coverage_path, dtype=float).reshape(-1, 2)
    if pts.shape[0] == 0:
        return np.zeros((0, 2), dtype=float)
    lo = max(0, min(int(left_idx), pts.shape[0] - 1))
    hi = max(0, min(int(right_idx), pts.shape[0] - 1))
    if hi < lo:
        lo, hi = hi, lo
    if hi == lo:
        if hi < pts.shape[0] - 1:
            hi += 1
        elif lo > 0:
            lo -= 1
    return np.asarray(pts[lo : hi + 1], dtype=float)
