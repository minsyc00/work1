from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import (
    ExperimentPreset,
    FusionExperimentPreset,
    ObstacleCaseConfig,
    PAPER_V_FIG5_K,
    PAPER_V_REGION_SIZES_FIG5,
    get_default_k_list,
    get_paper_like_preset,
)
from .fusion_config import FusionPlanConfig, USVSurveyConfig
from .metrics import run_and_measure_one_case
from .run_progress import ProgressReporter


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Paper 1 balanced graph partitioning + 6-DOF USV tracking. "
            "Default coverage model: square footprint r×r on the ground; faithful (default) STC planner "
            "uses lattice step 2r (grid_step_factor=2) for spanning-tree nodes / CPP (paper Fig.4(c)); "
            "override with --stc-grid-step-factor. Legacy/unified strip modes use 2r strip spacing by default. "
            "Optional --swath-b enables multi-beam closed-form ω only (omit for Paper 1 Eq.(3) ω)."
        ),
    )
    p.add_argument(
        "--case",
        type=int,
        default=None,
        help="Obstacle case id (1..4). If omitted and --cases is also omitted, run all cases 1..4.",
    )
    p.add_argument(
        "--cases",
        type=int,
        nargs="*",
        default=None,
        help="Obstacle case ids to run, e.g. --cases 1 2 3 4",
    )
    p.add_argument(
        "--region-size",
        type=float,
        default=250.0,
        help="Outer square region size in meters.",
    )
    p.add_argument(
        "--r",
        type=float,
        default=1.0,
        help="Paper 1: square sensor ground cell r×r (m). Faithful STC trajectory uses r×r grid cells; unified/legacy use 2r strips by default.",
    )
    p.add_argument("--u-des", type=float, default=1.0, help="Desired surge speed u_des (m/s)")
    p.add_argument(
        "--yaw-rate-limit",
        type=float,
        default=0.5,
        help="Yaw-rate clamp (rad/s) used by 6-DOF tracker",
    )
    p.add_argument(
        "--uavs",
        type=int,
        nargs="*",
        default=None,
        help="List of UAV counts to run, e.g. --uavs 3 4 5 6",
    )
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument(
        "--disturbance-std",
        type=float,
        default=0.0,
        help="Gaussian disturbance std applied to [Fx,Fy,Fz,Mx,My,Mz] in body frame.",
    )
    p.add_argument(
        "--out",
        type=str,
        default="paper1_results.json",
        help="Output JSON file (written into current working directory).",
    )
    p.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable trajectory visualization plots (matplotlib required).",
    )
    p.add_argument(
        "--plot-dir",
        type=str,
        default="paper1_plots",
        help="Directory for partition PNG, map JSON, and trajectory PNG outputs.",
    )
    p.add_argument(
        "--no-map-json",
        action="store_true",
        help="Do not write scenario map/partition JSON after balanced partitioning.",
    )
    p.add_argument(
        "--map-json",
        type=str,
        default=None,
        help="Explicit JSON path (single-run friendly); default is auto-named under --plot-dir.",
    )
    p.add_argument(
        "--no-partition-plot",
        action="store_true",
        help="Skip partition visualization PNG (still runs trajectory planning).",
    )
    p.add_argument(
        "--no-disturbance",
        action="store_true",
        help="Force disturbance std to 0 (overrides --disturbance-std).",
    )
    p.add_argument(
        "--log-file",
        type=str,
        default="paper1_run.log",
        help="Append UTF-8 progress log to this file (use --no-log-file to disable).",
    )
    p.add_argument(
        "--no-log-file",
        action="store_true",
        help="Do not write a log file (CLI heartbeat still goes to stderr unless --no-heartbeat).",
    )
    p.add_argument(
        "--heartbeat-interval",
        type=float,
        default=10.0,
        help="Seconds between heartbeat lines on stderr (current phase / sub-progress).",
    )
    p.add_argument(
        "--no-heartbeat",
        action="store_true",
        help="Disable periodic stderr heartbeat (phase lines on transition remain).",
    )
    p.add_argument(
        "--num-obstacles",
        type=int,
        default=None,
        help="Override obstacle count (required for small --region-size vs dense presets).",
    )
    p.add_argument(
        "--obstacle-min-size",
        type=float,
        default=None,
        help="Override random obstacle minimum edge length (m).",
    )
    p.add_argument(
        "--obstacle-max-size",
        type=float,
        default=None,
        help="Override random rectangular obstacle maximum edge length (m).",
    )
    p.add_argument(
        "--boundary-snap-step",
        type=float,
        default=None,
        metavar="G",
        help=(
            "If set (e.g. 0.5), obstacle edges and large-cell split cuts snap to multiples of G (m); "
            "outer region should be a multiple of G. Also aligns decomposition strip boundaries."
        ),
    )
    p.add_argument(
        "--stc-grid-phase",
        type=float,
        default=None,
        metavar="PHI",
        help=(
            "STC faithful mode: fixed grid phase in meters added to 0.5*step (same as grid_phase). "
            "Omit for automatic per-subgraph phase in [0, step) that maximizes initial lattice vertices."
        ),
    )
    p.add_argument(
        "--stc-grid-step-factor",
        type=float,
        default=None,
        metavar="GSF",
        help=(
            "STC faithful: grid_step_factor so lattice step = GSF*r (default 2 for 2r-spaced tree nodes, paper Fig.4(c)). "
            "Use 1 for legacy r-spaced STC lattice."
        ),
    )
    p.add_argument(
        "--swath-b",
        type=float,
        default=None,
        help="Optional: multi-beam swath b (m) for closed-form ω. Omit for Paper 1 Eq. (3) ω (default).",
    )
    p.add_argument(
        "--overlap-gamma",
        type=float,
        default=0.0,
        help="Along-track overlap ratio in [0,1); effective line spacing b_eff = b * (1 - gamma).",
    )
    p.add_argument(
        "--omega-alpha-v",
        type=float,
        default=None,
        help="Linear speed α_v used only in ω(v_i) (default: --u-des).",
    )
    p.add_argument(
        "--omega-alpha-w",
        type=float,
        default=None,
        help="Yaw rate α_w used only in ω(v_i) (default: --yaw-rate-limit).",
    )
    p.add_argument(
        "--traj-mode",
        choices=[
            "paper1_alg3_faithful",
            "paper1_alg3_stc",
            "paper1_alg3_global_tree_portal",
            "paper1_alg3_faithful_legacy",
            "paper1_alg3_unified",
            "paper1_alg3",
            "union_serpentine",
        ],
        default="paper1_alg3_faithful",
        help=(
            "paper1_alg3_faithful (default): project-faithful Fig.4(c)/(d) STC lattice-tree baseline; "
            "paper1_alg3_stc: explicit STC endpoint-tree mode; "
            "paper1_alg3_global_tree_portal: later branch-tree implementation (Fi -> Ti -> T -> loop); "
            "paper1_alg3_faithful_legacy: same branches but legacy cell-to-cell bridges (regression); "
            "paper1_alg3: alias for faithful; paper1_alg3_unified: legacy one strip axis per UAV; "
            "union_serpentine: bbox union snake."
        ),
    )
    p.add_argument(
        "--partition-mst-overlay",
        action="store_true",
        help="On partition PNG, overlay dashed MST edges (induced subgraph per UAV) vs solid partition tree.",
    )
    p.add_argument(
        "--fig5-batch",
        action="store_true",
        help=f"Paper V Fig.5 style: run k={PAPER_V_FIG5_K} UAVs for each region size in {list(PAPER_V_REGION_SIZES_FIG5)} m (overrides --uavs and --region-size per inner loop).",
    )
    p.add_argument(
        "--omega-use-6dof",
        action="store_true",
        help="Use 6-DOF tracking to estimate ω(v_i) instead of Paper 1 Eq. (3) (ignored when --swath-b is set).",
    )
    p.add_argument(
        "--dubins",
        action="store_true",
        help="Apply Dubins smoothing on planned closed-loop trajectories before tracking.",
    )
    p.add_argument(
        "--dubins-rmin",
        type=float,
        default=None,
        help="Minimum turning radius (m) for Dubins smoothing. Default uses u_des/yaw_rate_limit.",
    )
    p.add_argument(
        "--mpc-tracking",
        action="store_true",
        help="Use MPC tracking (kinematic) instead of baseline 6-DOF controller.",
    )
    p.add_argument(
        "--fusion-mvp",
        action="store_true",
        help="Run the fused paper1/paper2 MVP pipeline: convex-cell decomposition + balanced partition + paper2-style single-USV planner.",
    )
    p.add_argument(
        "--survey-b",
        type=float,
        default=None,
        help="USV survey swath width b (m) used by the fused MVP planner. Default uses --swath-b when set, else --r.",
    )
    p.add_argument(
        "--survey-l",
        type=float,
        default=None,
        help="USV rectangular survey window length l (m) used by the fused MVP planner. Default uses 2*--r.",
    )
    p.add_argument(
        "--turn-radius-min",
        type=float,
        default=None,
        help=(
            "Minimum turning radius (m) for the fused MVP planner. Default derives from alpha_v/alpha_w. "
            "Use 0 to ignore curvature limits (straight-line inter-cell transfers; no in-pattern Dubins rounding)."
        ),
    )
    p.add_argument(
        "--obstacle-inflation",
        type=float,
        default=None,
        help="Inflation radius (m) for fused MVP transfer-path A* obstacle avoidance. Default uses 0.25*b_eff, at least 0.5m.",
    )
    p.add_argument(
        "--astar-grid-resolution",
        type=float,
        default=None,
        help="Grid resolution (m) for fused MVP transfer-path A*. Default uses min(1m, 0.25*b_eff), at least 0.25m.",
    )
    p.add_argument(
        "--no-obstacle-avoidance",
        action="store_true",
        help="Disable fused MVP transfer-path A* obstacle avoidance.",
    )
    return p


def _maybe_coverage_region(preset: ExperimentPreset, args: argparse.Namespace) -> ExperimentPreset:
    if (
        args.swath_b is None
        and float(getattr(args, "overlap_gamma", 0.0)) == 0.0
        and getattr(args, "omega_alpha_v", None) is None
        and getattr(args, "omega_alpha_w", None) is None
    ):
        return preset
    new_region = replace(
        preset.region,
        swath_b=args.swath_b,
        overlap_gamma=float(args.overlap_gamma),
        omega_alpha_v=args.omega_alpha_v,
        omega_alpha_w=args.omega_alpha_w,
    )
    return ExperimentPreset(region=new_region, obstacle_case=preset.obstacle_case, k_list=preset.k_list)


def _maybe_override_obstacles(preset: ExperimentPreset, args: argparse.Namespace) -> ExperimentPreset:
    o = preset.obstacle_case
    n = int(args.num_obstacles) if args.num_obstacles is not None else o.num_obstacles
    mn = float(args.obstacle_min_size) if args.obstacle_min_size is not None else float(o.min_size)
    mx = float(args.obstacle_max_size) if args.obstacle_max_size is not None else float(o.max_size)
    if n == o.num_obstacles and mn == o.min_size and mx == o.max_size:
        return preset
    tag = f"{o.name}_n{n}_{mn:g}-{mx:g}"
    new_obs = ObstacleCaseConfig(name=tag, num_obstacles=n, min_size=mn, max_size=mx)
    return ExperimentPreset(region=preset.region, obstacle_case=new_obs, k_list=preset.k_list)


def run() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.cases is not None and len(args.cases) > 0:
        case_list = list(args.cases)
    elif args.case is not None:
        case_list = [int(args.case)]
    else:
        case_list = [1, 2, 3, 4]

    if bool(getattr(args, "fig5_batch", False)):
        region_sizes = [float(x) for x in PAPER_V_REGION_SIZES_FIG5]
        k_list = [PAPER_V_FIG5_K]
    else:
        region_sizes = [float(args.region_size)]
        k_list: List[int] = args.uavs if args.uavs is not None else get_default_k_list()

    if args.no_disturbance:
        disturbance_std = 0.0
    else:
        disturbance_std = float(args.disturbance_std)

    plot = not bool(args.no_plot)

    map_json_override: Optional[str] = str(args.map_json) if args.map_json else None
    batch_runs = len(case_list) * len(region_sizes) * len(k_list)
    if map_json_override is not None and batch_runs > 1:
        _eprint("[paper1] warning: ignoring --map-json for batch run; using per-run auto paths under --plot-dir.")
        map_json_override = None

    log_path: Optional[str] = None if args.no_log_file else str(args.log_file)

    progress = ProgressReporter(
        log_path=log_path,
        heartbeat_interval_s=float(args.heartbeat_interval),
        heartbeat_enabled=not bool(args.no_heartbeat),
        run_label="",
    )
    t0 = time.perf_counter()
    results: Dict[str, Any] = {
        "config": {
            "region_size": args.region_size,
            "r": args.r,
            "u_des": args.u_des,
            "yaw_rate_limit": args.yaw_rate_limit,
            "k_list": k_list,
            "num_obstacles_override": args.num_obstacles,
            "obstacle_min_size_override": args.obstacle_min_size,
            "obstacle_max_size_override": args.obstacle_max_size,
            "swath_b": getattr(args, "swath_b", None),
            "overlap_gamma": float(getattr(args, "overlap_gamma", 0.0)),
            "omega_alpha_v": getattr(args, "omega_alpha_v", None),
            "omega_alpha_w": getattr(args, "omega_alpha_w", None),
            "traj_mode": getattr(args, "traj_mode", "paper1_alg3_faithful"),
            "fig5_batch": bool(getattr(args, "fig5_batch", False)),
            "omega_use_6dof": bool(getattr(args, "omega_use_6dof", False)),
            "dubins": bool(getattr(args, "dubins", False)),
            "dubins_rmin": getattr(args, "dubins_rmin", None),
            "mpc_tracking": bool(getattr(args, "mpc_tracking", False)),
            "stc_grid_phase": getattr(args, "stc_grid_phase", None),
            "stc_grid_step_factor": getattr(args, "stc_grid_step_factor", None),
            "fusion_mvp": bool(getattr(args, "fusion_mvp", False)),
            "survey_b": getattr(args, "survey_b", None),
            "survey_l": getattr(args, "survey_l", None),
            "turn_radius_min": getattr(args, "turn_radius_min", None),
            "obstacle_inflation": getattr(args, "obstacle_inflation", None),
            "astar_grid_resolution": getattr(args, "astar_grid_resolution", None),
            "obstacle_avoidance": not bool(getattr(args, "no_obstacle_avoidance", False)),
        },
        "cases": case_list,
        "seed": args.seed,
        "disturbance_std": disturbance_std,
        "timestamp": time.time(),
        "log_file": log_path,
        "heartbeat_interval_s": float(args.heartbeat_interval),
        "heartbeat_disabled": bool(args.no_heartbeat),
        "runs": [],
    }

    _eprint(
        "[paper1] run start | "
        f"log={log_path!r} | "
        f"heartbeat={float(args.heartbeat_interval)}s"
        f"{' (off)' if args.no_heartbeat else ''} | "
        f"cases={case_list} | region_sizes={region_sizes} | k_list={k_list}"
    )

    progress.start()
    try:
        for case_id in case_list:
            for region_size in region_sizes:
                preset = get_paper_like_preset(
                    case_id=case_id,
                    region_size=region_size,
                    r=args.r,
                    u_des=args.u_des,
                    yaw_rate_limit=args.yaw_rate_limit,
                    k_list=k_list,
                )
                preset = _maybe_override_obstacles(preset, args)
                preset = _maybe_coverage_region(preset, args)
                fusion_plan = None
                survey = None
                if bool(getattr(args, "fusion_mvp", False)):
                    survey_b = float(args.survey_b) if args.survey_b is not None else (
                        float(args.swath_b) if args.swath_b is not None else float(args.r)
                    )
                    survey_l = float(args.survey_l) if args.survey_l is not None else float(2.0 * args.r)
                    survey = USVSurveyConfig(
                        alpha_v=float(args.u_des),
                        alpha_w=float(args.yaw_rate_limit),
                        swath_width_b=survey_b,
                        window_length_l=survey_l,
                        overlap_gamma=float(getattr(args, "overlap_gamma", 0.0)),
                        turn_radius_min=getattr(args, "turn_radius_min", None),
                        underactuated=True,
                    )
                    fusion_plan = FusionPlanConfig(
                        decomposition_mode="paper2_convex_bisect",
                        weight_mode="usv_rect_obb",
                        single_usv_planner_mode="paper2_mvp",
                        transfer_mode="cbf_mpc_guided",
                        use_shape_correction=True,
                        allow_nonconvex_fallback=True,
                        obstacle_avoidance=not bool(getattr(args, "no_obstacle_avoidance", False)),
                        obstacle_inflation_m=getattr(args, "obstacle_inflation", None),
                        astar_grid_resolution_m=getattr(args, "astar_grid_resolution", None),
                    )
                for k in preset.k_list:
                    progress.configure(
                        run_label=f"case={case_id} region={region_size} k={k} seed={args.seed}"
                    )
                    one = run_and_measure_one_case(
                        preset=preset,
                        k=k,
                        seed=args.seed,
                        disturbance_std=disturbance_std,
                        plot=plot,
                        plot_dir=str(args.plot_dir),
                        progress=progress,
                        case_id=int(case_id),
                        save_map_json=not bool(args.no_map_json),
                        map_json_path=map_json_override,
                        partition_plot=not bool(args.no_partition_plot),
                        traj_mode=str(args.traj_mode),
                        omega_use_6dof=bool(args.omega_use_6dof),
                        partition_mst_overlay=bool(getattr(args, "partition_mst_overlay", False)),
                        use_dubins=bool(getattr(args, "dubins", False)),
                        dubins_rmin=getattr(args, "dubins_rmin", None),
                        use_mpc_tracking=bool(getattr(args, "mpc_tracking", False)),
                        boundary_snap_step=getattr(args, "boundary_snap_step", None),
                        stc_grid_phase=getattr(args, "stc_grid_phase", None),
                        stc_grid_step_factor=getattr(args, "stc_grid_step_factor", None),
                        fusion_cfg=fusion_plan,
                        survey_cfg=survey,
                    )
                    results["runs"].append({"case_id": case_id, **one})
    finally:
        progress.close()

    results["total_runtime_s"] = time.perf_counter() - t0

    out_path = Path(args.out).resolve()
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[paper1] Wrote results to: {out_path}")


def _eprint(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def main() -> int:
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
