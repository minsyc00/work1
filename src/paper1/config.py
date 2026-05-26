from __future__ import annotations

"""Experiment presets.

**Default coverage model (Paper 1):** square ground footprint ``r × r`` (axis-aligned). Faithful
(STC) spanning tree uses lattice step ``grid_step_factor * r`` (default ``grid_step_factor=2``, i.e. ``2r``-spaced
nodes, paper Fig.4(c)); boundary walk / CPP follows that lattice. Unified/legacy strip planners use ``2r`` strip spacing
by default. Node weight
``ω`` from 6-DOF tracking on lawnmower references unless multi-beam fields are set on
``RegionConfig``.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .fusion_config import FusionPlanConfig, USVSurveyConfig

# --- Paper V / Fig.5 (multi-UAV coverage scenarios): region side length sweep and UAV count. ---
PAPER_V_REGION_SIZES_FIG5: Tuple[float, ...] = (200.0, 300.0, 400.0)
PAPER_V_FIG5_K = 6
# Fixed seeds per obstacle case for reproducible “paper-style” maps when tuning (override in CLI).
# The paper does not publish exact obstacle vertex tables; these seeds are engineering approximations
# for comparable plots across runs. Recommended: ``--fig5-batch`` with default ``--seed`` and
# ``--r 1 --u-des 1 --yaw-rate-limit 0.5`` (Section V: r×r=1 m², v=1 m/s, α_w=0.5 rad/s).
PAPER_V_FIG5_MAP_SEED: Tuple[int, int, int, int] = (0, 1, 2, 3)


@dataclass(frozen=True)
class UAVKConfig:
    # Number of UAVs (K in the paper)
    k: int


def uses_paper1_coverage_model(region: RegionConfig) -> bool:
    """True if multi-beam ω overrides are off (Paper 1 / default): ``swath_b is None``."""
    return region.swath_b is None


@dataclass(frozen=True)
class RegionConfig:
    # Outer region bounds (square)
    region_size: float
    # Paper 1: square ground FOV r×r (m). Faithful STC: grid step r; unified/legacy: strip spacing 2r unless overridden.
    r: float
    # USV / controller parameters used by the 6-DOF tracker
    u_des: float  # desired surge/body-forward speed [m/s]
    yaw_rate_limit: float  # yaw-rate clamp [rad/s]
    # --- Multi-beam (paper 2) closed-form ω(v_i): when ``swath_b`` is set, ``build_graph`` skips 6-DOF ω sim. ---
    swath_b: Optional[float] = None  # cross-track swath width b [m]; effective spacing uses overlap below
    overlap_gamma: float = 0.0  # overlap ratio in [0,1); b_eff = b * (1 - gamma)
    # Optional overrides for ω only (default: use u_des and yaw_rate_limit as α_v, α_w)
    omega_alpha_v: Optional[float] = None
    omega_alpha_w: Optional[float] = None


@dataclass(frozen=True)
class ObstacleCaseConfig:
    # Approximate obstacle density / size preset (paper uses 4 cases with different
    # obstacle sizes/densities; we use configurable presets).
    name: str
    num_obstacles: int
    min_size: float
    max_size: float


@dataclass(frozen=True)
class ExperimentPreset:
    region: RegionConfig
    obstacle_case: ObstacleCaseConfig
    k_list: List[int]


@dataclass(frozen=True)
class FusionExperimentPreset:
    """Preset container for the fused paper1/paper2 MVP pipeline."""

    region: RegionConfig
    obstacle_case: ObstacleCaseConfig
    survey: USVSurveyConfig
    fusion: FusionPlanConfig
    k_list: List[int]


DEFAULT_R_LIST: List[float] = [1.0]

# Paper V: UAV linear speed fixed at 1 m/s, rotational velocity 0.5 rad/s.
DEFAULT_U_DES = 1.0
DEFAULT_YAW_RATE_LIMIT = 0.5

# Paper: region from 200m x 200m to 400m x 400m; we expose region_size in CLI.


def get_obstacle_case(case_id: int) -> ObstacleCaseConfig:
    # These presets are placeholders based on typical “small/medium/large”
    # obstacle size and densities. They are designed to preserve the expected
    # trend across case ids; you can tune them later to match the paper’s figures.
    if case_id == 1:
        return ObstacleCaseConfig("case1", num_obstacles=35, min_size=5, max_size=12)
    if case_id == 2:
        return ObstacleCaseConfig("case2", num_obstacles=30, min_size=10, max_size=18)
    if case_id == 3:
        return ObstacleCaseConfig("case3", num_obstacles=28, min_size=15, max_size=25)
    if case_id == 4:
        return ObstacleCaseConfig("case4", num_obstacles=25, min_size=20, max_size=35)
    raise ValueError(f"Unsupported case_id={case_id}")


def get_default_k_list() -> List[int]:
    # Paper evaluates 3 to 6 UAVs.
    return [3, 4, 5, 6]


def get_paper_like_preset(
    *,
    case_id: int,
    region_size: float,
    r: float,
    u_des: float = DEFAULT_U_DES,
    yaw_rate_limit: float = DEFAULT_YAW_RATE_LIMIT,
    k_list: List[int] | None = None,
) -> ExperimentPreset:
    """Build a preset using **Paper 1 default coverage** (r×r cell, 2r strips, no ``swath_b``)."""
    if k_list is None:
        k_list = get_default_k_list()

    region = RegionConfig(
        region_size=float(region_size),
        r=float(r),
        u_des=float(u_des),
        yaw_rate_limit=float(yaw_rate_limit),
    )
    obstacle_case = get_obstacle_case(case_id)
    return ExperimentPreset(region=region, obstacle_case=obstacle_case, k_list=k_list)
