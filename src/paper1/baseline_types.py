from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional


Paper1TrajectoryMode = Literal[
    "paper1_alg3_faithful",
    "paper1_alg3_stc",
    "paper1_alg3_global_tree_portal",
    "paper1_alg3_faithful_legacy",
    "paper1_alg3_unified",
    "paper1_alg3",
    "union_serpentine",
]


@dataclass(frozen=True)
class Paper1BaselineRunConfig:
    """Standalone baseline configuration that stays on the paper1 code path only."""

    plot: bool = True
    plot_dir: str = "paper1_baseline_plots"
    save_map_json: bool = True
    map_json_path: Optional[str] = None
    partition_plot: bool = True
    partition_mst_overlay: bool = False
    traj_mode: Paper1TrajectoryMode = "paper1_alg3_faithful"
    boundary_snap_step: Optional[float] = None
    stc_grid_phase: Optional[float] = None
    stc_grid_step_factor: float = 2.0
    use_usv_tracking: bool = False
    use_mpc_tracking: bool = False
    use_dubins: bool = False
    dubins_rmin: Optional[float] = None


@dataclass(frozen=True)
class Paper1BaselineArtifacts:
    map_json_path: Optional[str]
    partition_plot_path: Optional[str]
    trajectory_plot_path: Optional[str]
    markers_plot_path: Optional[str]


@dataclass(frozen=True)
class Paper1BaselineUAVMetrics:
    sid: int
    path_length_m: float
    turn_count: int
    turn_angle_total_rad: float
    completion_time_s: float
    tracked_completion_time_s: Optional[float] = None
    tracked_reached_goal: Optional[bool] = None
    terminal_position_error_m: Optional[float] = None
    terminal_heading_error_rad: Optional[float] = None


@dataclass(frozen=True)
class Paper1BaselineCaseResult:
    k: int
    seed: int
    case_id: int
    region_size: float
    traj_mode: str
    coverage_model: str
    evaluation_mode: str
    use_dubins: bool
    dubins_rmin: Optional[float]
    planning_runtime_s: float
    planned_completion_time_s: float
    planned_avg_completion_time_s: float
    planned_total_turns: int
    planned_avg_turns: float
    completion_time_s: float
    avg_completion_time_s: float
    total_turns: int
    avg_turns: float
    all_tracking_reached_goal: Optional[bool]
    load_balance: Dict[str, Any]
    uav_metrics: List[Paper1BaselineUAVMetrics]
    tracking_results: Optional[List[Dict[str, Any]]]
    artifacts: Paper1BaselineArtifacts
