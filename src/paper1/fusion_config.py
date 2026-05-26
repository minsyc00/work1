from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional


DecompositionMode = Literal["paper1_rect", "paper2_convex_bisect"]
WeightMode = Literal["paper1_eq3", "usv_rect_obb", "usv_6dof_tracking"]
SingleUSVPlannerMode = Literal["paper1_stc", "paper2_mvp", "paper2_full"]
TransferMode = Literal["euclidean", "dubins", "se2_hybrid", "cbf_mpc_guided"]
PlannerSpeedMode = Literal["strict_full", "fast_search_strict_finalize"]


@dataclass(frozen=True)
class USVSurveyConfig:
    """Unified survey + motion configuration for the fused paper1/paper2 pipeline."""

    alpha_v: float
    alpha_w: float
    swath_width_b: float
    window_length_l: float
    overlap_gamma: float = 0.0
    turn_radius_min: Optional[float] = None
    underactuated: bool = True

    def effective_swath_width(self) -> float:
        gamma = min(max(float(self.overlap_gamma), 0.0), 1.0 - 1e-12)
        return float(self.swath_width_b) * (1.0 - gamma)

    def resolved_turn_radius(self) -> float:
        if self.turn_radius_min is not None:
            tr = float(self.turn_radius_min)
            if tr <= 0.0:
                return float("inf")
            return tr
        if self.alpha_w <= 1e-12:
            return float("inf")
        return float(self.alpha_v) / float(self.alpha_w)


@dataclass(frozen=True)
class FusionPlanConfig:
    """Top-level switches for the MVP fused framework."""

    decomposition_mode: DecompositionMode = "paper2_convex_bisect"
    weight_mode: WeightMode = "usv_rect_obb"
    single_usv_planner_mode: SingleUSVPlannerMode = "paper2_mvp"
    planner_speed_mode: PlannerSpeedMode = "fast_search_strict_finalize"
    geometry_surrogate_only: bool = True
    transfer_mode: TransferMode = "cbf_mpc_guided"
    use_shape_correction: bool = True
    allow_nonconvex_fallback: bool = True
    obstacle_avoidance: bool = True
    obstacle_inflation_m: Optional[float] = None
    astar_grid_resolution_m: Optional[float] = None
    transfer_dynamic_validation: bool = True
    strict_dynamic_connectors: bool = True
    strict_intracell_turns: bool = True
    hybrid_heading_bins: int = 24
    screen_hybrid_heading_bins: int = 16
    hybrid_primitive_step_m: float = 0.75
    hybrid_max_expansions: int = 6000
    screen_hybrid_max_expansions: int = 1200
    screen_astar_max_expansions: int = 1200
    transfer_candidate_budget: int = 2
    screen_transfer_candidate_budget: int = 1
    screen_family_early_stop: bool = True
    lazy_handoff_batching: bool = True
    handoff_expand_policy: Literal[
        "endpoint_then_single_side_then_full",
        "endpoint_then_full",
        "full",
    ] = "endpoint_then_single_side_then_full"
    portal_enabled: bool = True
    portal_candidate_limit: int = 1
    portal_endpoint_margin_m: float = 1.0
    orbit_reorientation_enabled: bool = True
    orbit_trigger_policy: Literal["always", "fallback_only", "short_turn_only"] = "fallback_only"
    orbit_short_edge_max_distance_factor: float = 3.0
    orbit_coarse_to_fine: bool = True
    orbit_max_sweep_rad: float = 2.0 * math.pi
    orbit_coarse_sweep_step_rad: float = math.pi / 6.0
    orbit_sweep_step_rad: float = math.pi / 12.0
    orbit_max_trials_per_direction: int = 1
    orbit_candidate_limit: int = 2
    endpoint_relaxed_patterns: bool = True
    connectivity_augment_on_demand: bool = True
    base_pattern_budget_per_family: int = 1
    relaxed_pattern_budget_per_family: int = 3
    dynamic_screening_topk: int = 3
    strict_finalize_local_repair_radius: int = 1
    handoff_window_enabled: bool = True
    handoff_samples_per_side: int = 3
    handoff_max_trim_radius_scale: float = 1.0
    short_turn_length_factor: float = 2.0
    short_turn_heading_threshold_rad: float = 0.75
    strict_corridor_refinement_enabled: bool = True
    astar_centerline_refinement_enabled: bool = True
    astar_strict_trim_radius_scale: float = 1.0
    astar_short_turn_trim_radius_scale: float = 1.5
    portal_centerline_refinement_enabled: bool = True
    portal_strict_trim_radius_scale: float = 1.5
    portal_short_turn_trim_radius_scale: float = 1.75
    strict_corridor_final_smoothing_enabled: bool = True
    strict_nonzero_trim_first: bool = True
    strict_single_side_repair_first: bool = True
    strict_failed_edge_only_repair: bool = True
    strict_failed_edge_downstream_cells: int = 1
    strict_single_side_downstream_first: bool = True
    strict_repair_beam_width: int = 4
    strict_repair_surrogate_prefilter_multiplier: int = 2
    strict_local_beam_width: int = 8
    strict_orbit_retry_on_dynamic_failure: bool = True
    strict_orbit_retry_candidate_limit: int = 4
    strict_orbit_retry_trials_per_direction: int = 2
    cbf_short_turn_extra_linearization_iters: int = 2
    cbf_short_turn_trust_region_scale: float = 0.6
    cbf_short_turn_horizon_bonus: int = 4
    cbf_short_turn_dt_scale: float = 0.8
    cbf_short_turn_guide_resample_ds_scale: float = 0.7
    cbf_short_turn_a_max_scale: float = 1.25
    cbf_short_turn_terminal_heading_weight_scale: float = 1.5
    cbf_mpc_horizon: int = 16
    cbf_mpc_dt: float = 0.25
    cbf_mpc_a_max: float = 0.4
    cbf_alpha: float = 1.5
    cbf_slack_weight: float = 5000.0
    cbf_terminal_pos_weight: float = 150.0
    cbf_terminal_heading_weight: float = 40.0
    cbf_max_linearization_iters: int = 2
    cbf_guide_resample_ds: float = 0.5
    cbf_solver_name: str = "osqp"
