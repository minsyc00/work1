from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .baseline_metrics import run_paper1_baseline_case
from .baseline_types import Paper1BaselineRunConfig
from .config import (
    ExperimentPreset,
    ObstacleCaseConfig,
    PAPER_V_FIG5_K,
    PAPER_V_REGION_SIZES_FIG5,
    get_default_k_list,
    get_paper_like_preset,
)
from .run_progress import ProgressReporter


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Standalone paper1 baseline runner. "
            "This path keeps the original paper assumptions: square r x r sensing, "
            "Eq.(3) node weights, balanced graph partitioning, and Algorithm 3 trajectory generation, "
            "with optional USV execution evaluation layered on top."
        ),
    )
    p.add_argument("--case", type=int, default=None, help="Obstacle case id (1..4).")
    p.add_argument("--cases", type=int, nargs="*", default=None, help="Obstacle case ids to run.")
    p.add_argument("--region-size", type=float, default=250.0, help="Outer square region size in meters.")
    p.add_argument(
        "--r",
        type=float,
        default=1.0,
        help="Paper1 square sensing footprint r x r (m).",
    )
    p.add_argument("--u-des", type=float, default=1.0, help="Paper1 linear speed alpha_v (m/s).")
    p.add_argument("--yaw-rate-limit", type=float, default=0.5, help="Paper1 angular speed alpha_w (rad/s).")
    p.add_argument("--uavs", type=int, nargs="*", default=None, help="List of UAV counts to run.")
    p.add_argument("--seed", type=int, default=0, help="Random seed.")
    p.add_argument(
        "--out",
        type=str,
        default="paper1_baseline_results.json",
        help="Output JSON file for baseline results.",
    )
    p.add_argument("--no-plot", action="store_true", help="Disable baseline trajectory plots.")
    p.add_argument(
        "--plot-dir",
        type=str,
        default="paper1_baseline_plots",
        help="Directory for baseline plots and scenario JSON.",
    )
    p.add_argument("--no-map-json", action="store_true", help="Do not write baseline scenario JSON.")
    p.add_argument("--map-json", type=str, default=None, help="Optional explicit JSON path for single-run output.")
    p.add_argument("--no-partition-plot", action="store_true", help="Skip partition plot generation.")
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
            "Trajectory generator used for the standalone paper1 baseline. "
            "paper1_alg3_faithful is the Fig.4(c)/(d) STC lattice-tree baseline used by this project; "
            "paper1_alg3_stc keeps the same STC endpoint-tree implementation as an explicit named mode; "
            "paper1_alg3_global_tree_portal selects the later branch-tree implementation (Fi -> Ti -> T -> loop)."
        ),
    )
    p.add_argument(
        "--partition-mst-overlay",
        action="store_true",
        help="Overlay induced-subgraph MST edges on the partition plot.",
    )
    p.add_argument(
        "--fig5-batch",
        action="store_true",
        help=f"Paper V Fig.5 style: run k={PAPER_V_FIG5_K} on region sizes {list(PAPER_V_REGION_SIZES_FIG5)}.",
    )
    p.add_argument("--num-obstacles", type=int, default=None, help="Override obstacle count.")
    p.add_argument("--obstacle-min-size", type=float, default=None, help="Override min obstacle edge length.")
    p.add_argument("--obstacle-max-size", type=float, default=None, help="Override max obstacle edge length.")
    p.add_argument(
        "--boundary-snap-step",
        type=float,
        default=None,
        metavar="G",
        help="Snap obstacle boundaries and large-cell split cuts to multiples of G meters.",
    )
    p.add_argument(
        "--stc-grid-phase",
        type=float,
        default=None,
        metavar="PHI",
        help="Fixed STC grid phase in meters.",
    )
    p.add_argument(
        "--stc-grid-step-factor",
        type=float,
        default=2.0,
        metavar="GSF",
        help="STC macro grid step factor so step = GSF * r. Default is 2.",
    )
    p.add_argument(
        "--usv-tracking",
        action="store_true",
        help="Evaluate the planned baseline trajectory with the USV execution model after planning.",
    )
    p.add_argument(
        "--mpc-tracking",
        action="store_true",
        help="Use the MPC tracking surrogate instead of the default 6-DOF USV tracker.",
    )
    p.add_argument(
        "--dubins",
        action="store_true",
        help="Apply curvature-limited Dubins smoothing before USV tracking evaluation.",
    )
    p.add_argument(
        "--dubins-rmin",
        type=float,
        default=None,
        help="Minimum turning radius (m) used by Dubins smoothing. Default uses u_des/yaw_rate_limit.",
    )
    p.add_argument(
        "--log-file",
        type=str,
        default="paper1_baseline_run.log",
        help="Append UTF-8 progress log to this file.",
    )
    p.add_argument("--no-log-file", action="store_true", help="Disable writing a baseline log file.")
    p.add_argument(
        "--heartbeat-interval",
        type=float,
        default=10.0,
        help="Seconds between progress heartbeat lines on stderr.",
    )
    p.add_argument("--no-heartbeat", action="store_true", help="Disable periodic stderr heartbeat.")
    return p


def run() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.cases is not None and len(args.cases) > 0:
        case_list = list(args.cases)
    elif args.case is not None:
        case_list = [int(args.case)]
    else:
        case_list = [1, 2, 3, 4]

    if bool(args.fig5_batch):
        region_sizes = [float(x) for x in PAPER_V_REGION_SIZES_FIG5]
        k_list = [PAPER_V_FIG5_K]
    else:
        region_sizes = [float(args.region_size)]
        k_list = args.uavs if args.uavs is not None else get_default_k_list()

    plot = not bool(args.no_plot)
    map_json_override: Optional[str] = str(args.map_json) if args.map_json else None
    batch_runs = len(case_list) * len(region_sizes) * len(k_list)
    if map_json_override is not None and batch_runs > 1:
        _eprint("[paper1-baseline] warning: ignoring --map-json for batch run; using per-run auto paths.")
        map_json_override = None

    log_path: Optional[str] = None if args.no_log_file else str(args.log_file)
    progress = ProgressReporter(
        log_path=log_path,
        heartbeat_interval_s=float(args.heartbeat_interval),
        heartbeat_enabled=not bool(args.no_heartbeat),
        run_label="",
    )

    results: Dict[str, Any] = {
        "config": {
            "mode": "paper1_baseline",
            "evaluation_mode": (
                "usv_mpc_tracking"
                if bool(args.mpc_tracking)
                else ("usv_6dof_tracking" if bool(args.usv_tracking) else "planned_path_length_plus_turn_angle")
            ),
            "region_size": args.region_size,
            "r": args.r,
            "u_des": args.u_des,
            "yaw_rate_limit": args.yaw_rate_limit,
            "k_list": k_list,
            "traj_mode": args.traj_mode,
            "usv_tracking": bool(args.usv_tracking),
            "mpc_tracking": bool(args.mpc_tracking),
            "dubins": bool(args.dubins),
            "dubins_rmin": args.dubins_rmin,
            "fig5_batch": bool(args.fig5_batch),
            "num_obstacles_override": args.num_obstacles,
            "obstacle_min_size_override": args.obstacle_min_size,
            "obstacle_max_size_override": args.obstacle_max_size,
            "boundary_snap_step": args.boundary_snap_step,
            "stc_grid_phase": args.stc_grid_phase,
            "stc_grid_step_factor": args.stc_grid_step_factor,
        },
        "cases": case_list,
        "seed": args.seed,
        "timestamp": time.time(),
        "log_file": log_path,
        "heartbeat_interval_s": float(args.heartbeat_interval),
        "heartbeat_disabled": bool(args.no_heartbeat),
        "runs": [],
    }

    _eprint(
        "[paper1-baseline] run start | "
        f"log={log_path!r} | "
        f"heartbeat={float(args.heartbeat_interval)}s"
        f"{' (off)' if args.no_heartbeat else ''} | "
        f"cases={case_list} | region_sizes={region_sizes} | k_list={k_list}"
    )

    t0 = time.perf_counter()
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
                for k in preset.k_list:
                    progress.configure(run_label=f"baseline case={case_id} region={region_size} k={k} seed={args.seed}")
                    run_cfg = Paper1BaselineRunConfig(
                        plot=plot,
                        plot_dir=str(args.plot_dir),
                        save_map_json=not bool(args.no_map_json),
                        map_json_path=map_json_override,
                        partition_plot=not bool(args.no_partition_plot),
                        partition_mst_overlay=bool(args.partition_mst_overlay),
                        traj_mode=str(args.traj_mode),
                        boundary_snap_step=args.boundary_snap_step,
                        stc_grid_phase=args.stc_grid_phase,
                        stc_grid_step_factor=float(args.stc_grid_step_factor),
                        use_usv_tracking=bool(args.usv_tracking) or bool(args.mpc_tracking),
                        use_mpc_tracking=bool(args.mpc_tracking),
                        use_dubins=bool(args.dubins),
                        dubins_rmin=args.dubins_rmin,
                    )
                    one = run_paper1_baseline_case(
                        preset=preset,
                        k=k,
                        seed=args.seed,
                        run_cfg=run_cfg,
                        progress=progress,
                        case_id=int(case_id),
                    )
                    results["runs"].append({"case_id": case_id, **one})
    finally:
        progress.close()

    results["total_runtime_s"] = time.perf_counter() - t0

    out_path = Path(args.out).resolve()
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[paper1-baseline] Wrote results to: {out_path}")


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


def _eprint(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def main() -> int:
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
