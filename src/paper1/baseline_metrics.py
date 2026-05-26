from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np

from .baseline_types import (
    Paper1BaselineArtifacts,
    Paper1BaselineCaseResult,
    Paper1BaselineRunConfig,
    Paper1BaselineUAVMetrics,
)
from .baseline_plot_fallback import (
    save_markers_plot_fallback,
    save_partition_plot_fallback,
    save_trajectory_plot_fallback,
)
from .config import ExperimentPreset
from .io_viz import (
    plot_coverage_start_end_markers,
    plot_fig4_b_branches,
    plot_fig4_c_tree,
    plot_fig4_d_trajectories_combined,
    plot_fig4_d_trajectory,
    plot_partition,
    serialize_scenario,
    write_scenario_json,
)
from .map_generation import generate_map_2d
from .cell_decomposition import decompose_region
from .graph_builder import build_graph
from .partitioning import partition_graph
from .run_progress import RunPhase
from .dubins_smoothing import DubinsSmoothingConfig, smooth_closed_polyline_dubins
from .mpc_tracking import simulate_tracking_mpc
from .tracking6dof import simulate_tracking
from .trajectory_generation import Trajectory2D, generate_trajectories

if TYPE_CHECKING:
    from .run_progress import ProgressReporter


def run_paper1_baseline_case(
    *,
    preset: ExperimentPreset,
    k: int,
    seed: int,
    run_cfg: Paper1BaselineRunConfig,
    progress: Optional["ProgressReporter"] = None,
    case_id: int = 0,
) -> Dict[str, Any]:
    """Run the paper1 baseline with optional USV execution evaluation layered on top."""

    region = preset.region
    obs_cfg = preset.obstacle_case
    out_plot_dir = Path(run_cfg.plot_dir).resolve()
    out_plot_dir.mkdir(parents=True, exist_ok=True)

    t_plan0 = time.perf_counter()

    if progress is not None:
        progress.set_phase(RunPhase.MAP_GEN, f"baseline obstacles={obs_cfg.num_obstacles} region={region.region_size}m")
    map2d = generate_map_2d(
        region_size=region.region_size,
        num_obstacles=obs_cfg.num_obstacles,
        min_size=obs_cfg.min_size,
        max_size=obs_cfg.max_size,
        seed=seed,
        boundary_snap_step=run_cfg.boundary_snap_step,
    )

    if progress is not None:
        progress.set_phase(RunPhase.II_A_DECOMPOSE, f"baseline r={region.r} k={k}")
    subregions = decompose_region(
        map2d=map2d,
        r=region.r,
        k_uav=k,
        boundary_snap_step=run_cfg.boundary_snap_step,
    )
    if not subregions:
        raise RuntimeError("Baseline decomposition returned empty subregions.")

    if progress is not None:
        progress.set_phase(RunPhase.GRAPH_BUILD, "baseline adjacency + Eq.(3) node weight")
    graph = build_graph(
        subregions=subregions,
        r=region.r,
        u_des=region.u_des,
        yaw_rate_limit=region.yaw_rate_limit,
        keep_largest_component=True,
        progress=progress,
        swath_b=None,
        overlap_gamma=0.0,
        omega_alpha_v=region.u_des,
        omega_alpha_w=region.yaw_rate_limit,
        omega_use_6dof=False,
    )
    if len(graph.subregions) == 0:
        raise RuntimeError("Baseline graph is empty after largest component filtering.")

    if progress is not None:
        progress.set_phase(RunPhase.PARTITION, "baseline Algorithm 1 + Algorithm 2")
    partition = partition_graph(graph, k=k, seed=seed)

    case_label = preset.obstacle_case.name
    map_json_written: Optional[str] = None
    if run_cfg.save_map_json:
        json_path = run_cfg.map_json_path
        if json_path is None:
            json_path = str(out_plot_dir / f"paper1_baseline_map_{case_label}_case{case_id}_k{k}_seed{seed}.json")
        scenario = serialize_scenario(
            map2d=map2d,
            graph=graph,
            partition=partition,
            case_id=case_id,
            k=k,
            seed=seed,
            preset_name=f"{case_label}_baseline",
            coverage_r=region.r,
            swath_b=None,
            overlap_gamma=0.0,
            omega_alpha_v=region.u_des,
            omega_alpha_w=region.yaw_rate_limit,
        )
        write_scenario_json(json_path, scenario)
        map_json_written = str(Path(json_path).resolve())

    partition_png_written: Optional[str] = None
    if run_cfg.partition_plot:
        try:
            part_path = out_plot_dir / f"paper1_baseline_partition_{case_label}_case{case_id}_k{k}_seed{seed}.png"
            plot_partition(
                map2d=map2d,
                graph=graph,
                partition=partition,
                k=k,
                seed=seed,
                case_label=f"{case_label}_baseline",
                out_path=part_path,
                show_tree=True,
                show_mst_overlay=run_cfg.partition_mst_overlay,
            )
            partition_png_written = str(part_path.resolve())
        except Exception as exc:
            if progress is not None:
                progress.info(f"Baseline partition plot matplotlib path failed, using PIL fallback: {exc}")
            try:
                part_path = out_plot_dir / f"paper1_baseline_partition_{case_label}_case{case_id}_k{k}_seed{seed}.png"
                partition_png_written = save_partition_plot_fallback(
                    map2d=map2d,
                    graph=graph,
                    partition=partition,
                    k=k,
                    seed=seed,
                    case_label=f"{case_label}_baseline",
                    out_path=part_path,
                )
            except Exception as fallback_exc:
                if progress is not None:
                    progress.info(f"Baseline partition plot skipped: {fallback_exc}")

    if progress is not None:
        progress.set_phase(RunPhase.TRAJ_ALG3, f"baseline {run_cfg.traj_mode}")
    trajectories = generate_trajectories(
        graph,
        partition,
        r=region.r,
        obstacles=map2d.obstacles,
        mode=run_cfg.traj_mode,
        grid_phase=run_cfg.stc_grid_phase,
        grid_step_factor=run_cfg.stc_grid_step_factor,
        region_size=float(map2d.region_size),
    )
    planning_runtime_s = time.perf_counter() - t_plan0

    trajectories_eval: List[Trajectory2D] = [
        Trajectory2D(
            points=np.asarray(tr.points, dtype=float).copy(),
            turn_count_alg3=tr.turn_count_alg3,
            traj_version=tr.traj_version,
        )
        for tr in trajectories
    ]
    dubins_rmin_used: Optional[float] = None
    if run_cfg.use_dubins:
        dubins_rmin_used = float(run_cfg.dubins_rmin) if run_cfg.dubins_rmin is not None else float(
            max(region.u_des / max(region.yaw_rate_limit, 1e-6), 0.1)
        )
        dubins_cfg = DubinsSmoothingConfig(
            r_min=dubins_rmin_used,
            sample_ds=max(region.r * 0.5, 0.25),
        )
        for sid, tr in enumerate(trajectories_eval):
            smoothed = smooth_closed_polyline_dubins(np.asarray(tr.points, dtype=float), dubins_cfg)
            trajectories_eval[sid] = Trajectory2D(
                points=smoothed,
                turn_count_alg3=tr.turn_count_alg3,
                traj_version=(tr.traj_version + "_dubins") if tr.traj_version else "dubins_smoothed_v1",
            )

    uav_metrics: List[Paper1BaselineUAVMetrics] = []
    tracking_results: Optional[List[Dict[str, Any]]] = [] if (run_cfg.use_usv_tracking or run_cfg.use_mpc_tracking) else None
    tracked_completion_times: List[float] = []
    tracked_reached_flags: List[bool] = []
    for sid, tr in enumerate(trajectories):
        path_length_m, turn_count, turn_angle_total = _trajectory_turn_profile(tr.points)
        planned_completion_time_s = _planned_completion_time(
            path_length_m=path_length_m,
            turn_angle_total_rad=turn_angle_total,
            alpha_v=region.u_des,
            alpha_w=region.yaw_rate_limit,
        )
        tracked_completion_time_s: Optional[float] = None
        tracked_reached_goal: Optional[bool] = None
        terminal_position_error_m: Optional[float] = None
        terminal_heading_error_rad: Optional[float] = None
        if tracking_results is not None:
            if progress is not None:
                phase_label = "baseline MPC tracking" if run_cfg.use_mpc_tracking else "baseline 6-DOF tracking"
                progress.set_phase(RunPhase.TRACK_UAV, f"{phase_label} sid={sid} (k={k})")
                progress.set_subprogress(sid + 1, k, tail="")
            tr_eval = trajectories_eval[sid]
            if run_cfg.use_mpc_tracking:
                tracking = simulate_tracking_mpc(
                    tr_eval,
                    r=region.r,
                    u_des=region.u_des,
                    yaw_rate_limit=region.yaw_rate_limit,
                    dt=0.05,
                    disturbance_std=0.0,
                )
            else:
                tracking = simulate_tracking(
                    tr_eval,
                    r=region.r,
                    u_des=region.u_des,
                    yaw_rate_limit=region.yaw_rate_limit,
                    dt=0.05,
                    disturbance_std=0.0,
                    method="rk4",
                )
            tracked_completion_time_s = float(tracking.completion_time_s)
            tracked_reached_goal = bool(tracking.reached_goal)
            terminal_position_error_m = float(tracking.terminal_position_error_m)
            terminal_heading_error_rad = float(tracking.terminal_heading_error_rad)
            tracked_completion_times.append(tracked_completion_time_s)
            tracked_reached_flags.append(tracked_reached_goal)
            tracking_results.append(
                {
                    "sid": sid,
                    "completion_time_s": tracked_completion_time_s,
                    "reached_goal": tracked_reached_goal,
                    "terminal_position_error_m": terminal_position_error_m,
                    "terminal_heading_error_rad": terminal_heading_error_rad,
                    "trajectory_version": getattr(tr_eval, "traj_version", ""),
                }
            )
        uav_metrics.append(
            Paper1BaselineUAVMetrics(
                sid=sid,
                path_length_m=float(path_length_m),
                turn_count=int(turn_count),
                turn_angle_total_rad=float(turn_angle_total),
                completion_time_s=float(planned_completion_time_s),
                tracked_completion_time_s=tracked_completion_time_s,
                tracked_reached_goal=tracked_reached_goal,
                terminal_position_error_m=terminal_position_error_m,
                terminal_heading_error_rad=terminal_heading_error_rad,
            )
        )

    planned_completion_times = [m.completion_time_s for m in uav_metrics]
    turn_counts = [m.turn_count for m in uav_metrics]
    planned_completion_time = float(np.max(planned_completion_times)) if planned_completion_times else 0.0
    planned_avg_completion_time = float(np.mean(planned_completion_times)) if planned_completion_times else 0.0
    total_turns = int(np.sum(turn_counts)) if turn_counts else 0
    avg_turns = float(np.mean(turn_counts)) if turn_counts else 0.0
    if tracked_completion_times:
        completion_time = float(np.max(tracked_completion_times))
        avg_completion_time = float(np.mean(tracked_completion_times))
        evaluation_mode = "usv_mpc_tracking" if run_cfg.use_mpc_tracking else "usv_6dof_tracking"
        all_tracking_reached_goal: Optional[bool] = bool(all(tracked_reached_flags))
    else:
        completion_time = planned_completion_time
        avg_completion_time = planned_avg_completion_time
        evaluation_mode = "planned_path_length_plus_turn_angle"
        all_tracking_reached_goal = None

    weights = partition.subgraph_weights
    weight_mean = float(np.mean(weights))
    weight_std = float(np.std(weights))
    max_weight = float(np.max(weights))
    min_weight = float(np.min(weights))
    load_balance = {
        "weights": [float(x) for x in weights],
        "mean": weight_mean,
        "std": weight_std,
        "max": max_weight,
        "min": min_weight,
        "imbalance_ratio_max_over_min": (max_weight / min_weight) if min_weight > 1e-12 else None,
    }

    trajectory_plot_written: Optional[str] = None
    markers_plot_written: Optional[str] = None
    if run_cfg.plot:
        if progress is not None:
            progress.set_phase(RunPhase.PLOT, run_cfg.plot_dir)
        trajectory_plot_written, markers_plot_written = _plot_baseline_case(
            plot_dir=run_cfg.plot_dir,
            preset=preset,
            case_seed=seed,
            k=k,
            map2d=map2d,
            graph=graph,
            partition=partition,
            trajectories=trajectories,
            progress=progress,
            stc_gsf=run_cfg.stc_grid_step_factor,
            stc_grid_phase=run_cfg.stc_grid_phase,
            traj_mode=run_cfg.traj_mode,
        )

    if progress is not None:
        progress.set_phase(RunPhase.DONE, "paper1 baseline complete")

    result = Paper1BaselineCaseResult(
        k=k,
        seed=seed,
        case_id=case_id,
        region_size=float(region.region_size),
        traj_mode=str(run_cfg.traj_mode),
        coverage_model="paper1_square_fov_rxr",
        evaluation_mode=evaluation_mode,
        use_dubins=bool(run_cfg.use_dubins),
        dubins_rmin=dubins_rmin_used,
        planning_runtime_s=float(planning_runtime_s),
        planned_completion_time_s=float(planned_completion_time),
        planned_avg_completion_time_s=float(planned_avg_completion_time),
        planned_total_turns=int(total_turns),
        planned_avg_turns=float(avg_turns),
        completion_time_s=float(completion_time),
        avg_completion_time_s=float(avg_completion_time),
        total_turns=int(total_turns),
        avg_turns=float(avg_turns),
        all_tracking_reached_goal=all_tracking_reached_goal,
        load_balance=load_balance,
        uav_metrics=uav_metrics,
        tracking_results=tracking_results,
        artifacts=Paper1BaselineArtifacts(
            map_json_path=map_json_written,
            partition_plot_path=partition_png_written,
            trajectory_plot_path=trajectory_plot_written,
            markers_plot_path=markers_plot_written,
        ),
    )
    return asdict(result)


def _trajectory_turn_profile(points: np.ndarray, *, pos_tol: float = 1e-9, angle_tol: float = 1e-9) -> Tuple[float, int, float]:
    pts = [np.asarray(p, dtype=float).reshape(2) for p in np.asarray(points, dtype=float)]
    if not pts:
        return 0.0, 0, 0.0

    deduped: List[np.ndarray] = [pts[0]]
    for p in pts[1:]:
        if float(np.linalg.norm(p - deduped[-1])) > pos_tol:
            deduped.append(p)
    if len(deduped) < 2:
        return 0.0, 0, 0.0

    is_closed = float(np.linalg.norm(deduped[0] - deduped[-1])) <= pos_tol
    if is_closed:
        loop_pts = deduped[:-1]
    else:
        loop_pts = deduped
    if len(loop_pts) < 2:
        return 0.0, 0, 0.0

    segments: List[np.ndarray] = []
    path_length = 0.0
    n_vertices = len(loop_pts)
    seg_count = n_vertices if is_closed else n_vertices - 1
    for i in range(seg_count):
        a = loop_pts[i]
        b = loop_pts[(i + 1) % n_vertices] if is_closed else loop_pts[i + 1]
        d = b - a
        seg_len = float(np.linalg.norm(d))
        if seg_len <= pos_tol:
            continue
        segments.append(d / seg_len)
        path_length += seg_len

    if len(segments) < 2:
        return float(path_length), 0, 0.0

    turn_count = 0
    turn_angle_total = 0.0
    turn_iters = len(segments) if is_closed else len(segments) - 1
    for i in range(turn_iters):
        prev_idx = (i - 1) % len(segments) if is_closed else i
        curr_idx = i if is_closed else i + 1
        h_prev = math.atan2(float(segments[prev_idx][1]), float(segments[prev_idx][0]))
        h_curr = math.atan2(float(segments[curr_idx][1]), float(segments[curr_idx][0]))
        delta = _wrap_to_pi(h_curr - h_prev)
        angle = abs(delta)
        if angle > angle_tol:
            turn_count += 1
            turn_angle_total += angle

    return float(path_length), int(turn_count), float(turn_angle_total)


def _planned_completion_time(*, path_length_m: float, turn_angle_total_rad: float, alpha_v: float, alpha_w: float) -> float:
    if alpha_v <= 0.0 or alpha_w <= 0.0:
        return float("inf")
    return float(path_length_m / alpha_v + turn_angle_total_rad / alpha_w)


def _wrap_to_pi(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _plot_baseline_case(
    *,
    plot_dir: str,
    preset: ExperimentPreset,
    case_seed: int,
    k: int,
    map2d,
    graph,
    partition,
    trajectories: List[Trajectory2D],
    progress: Optional["ProgressReporter"] = None,
    stc_gsf: float = 2.0,
    stc_grid_phase: Optional[float] = None,
    traj_mode: str = "paper1_alg3_faithful",
) -> tuple[Optional[str], Optional[str]]:
    mode_tag = str(traj_mode).replace("\\", "_").replace("/", "_").replace(" ", "_")
    title_mode = f" [{traj_mode}]"
    try:
        import matplotlib.pyplot as plt
    except Exception:
        if progress is not None:
            progress.info("matplotlib not available; using PIL fallback for baseline plots.")
        out_dir = Path(plot_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"paper1_baseline_{preset.obstacle_case.name}_{mode_tag}_k{k}_seed{case_seed}.png"
        markers_path = out_dir / f"paper1_baseline_{preset.obstacle_case.name}_{mode_tag}_k{k}_seed{case_seed}_markers.png"
        traj_written = save_trajectory_plot_fallback(
            map2d=map2d,
            trajectories=trajectories,
            k=k,
            seed=case_seed,
            case_label=preset.obstacle_case.name,
            out_path=out_path,
            title_prefix=f"paper1 baseline [{traj_mode}]",
        )
        markers_written = save_markers_plot_fallback(
            map2d=map2d,
            graph=graph,
            partition=partition,
            trajectories=trajectories,
            k=k,
            seed=case_seed,
            case_label=preset.obstacle_case.name,
            out_path=markers_path,
        )
        return traj_written, markers_written

    out_dir = Path(plot_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(1, 1, 1)
    L = float(map2d.region_size)
    ax.set_title(f"paper1 baseline{title_mode} case={preset.obstacle_case.name}, k={k}, seed={case_seed}")
    ax.set_xlim(-5, L + 5)
    ax.set_ylim(-5, L + 5)
    ax.set_aspect("equal", "box")

    for o in map2d.obstacles:
        rect = plt.Rectangle(
            (o.x_min, o.y_min),
            o.width,
            o.height,
            color="gray",
            alpha=0.5,
            linewidth=0,
        )
        ax.add_patch(rect)

    for sid, tr in enumerate(trajectories):
        pts = np.asarray(tr.points, dtype=float)
        if pts.size == 0:
            continue
        ax.plot(pts[:, 0], pts[:, 1], linewidth=1.5, label=f"UAV{sid}")

    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(handles, labels, loc="upper right", fontsize=8)
    out_path = out_dir / f"paper1_baseline_{preset.obstacle_case.name}_{mode_tag}_k{k}_seed{case_seed}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    markers_path: Optional[str] = None
    try:
        mpath = out_dir / f"paper1_baseline_{preset.obstacle_case.name}_{mode_tag}_k{k}_seed{case_seed}_markers.png"
        plot_coverage_start_end_markers(
            map2d=map2d,
            graph=graph,
            partition=partition,
            trajectories=trajectories,
            k=k,
            seed=case_seed,
            case_label=f"{preset.obstacle_case.name}_baseline_{mode_tag}",
            out_path=mpath,
        )
        markers_path = str(mpath.resolve())
    except Exception as exc:
        if progress is not None:
            progress.info(f"Baseline markers plot skipped: {exc}")

    if traj_mode not in ("paper1_alg3_faithful", "paper1_alg3", "paper1_alg3_stc", "paper1_alg3_global_tree_portal"):
        return str(out_path.resolve()), markers_path

    try:
        fig4a = out_dir / f"paper1_baseline_fig4a_partition_case{preset.obstacle_case.name}_{mode_tag}_k{k}_seed{case_seed}.png"
        plot_partition(
            map2d=map2d,
            graph=graph,
            partition=partition,
            k=k,
            seed=case_seed,
            case_label=f"{preset.obstacle_case.name}_baseline",
            out_path=fig4a,
            show_tree=True,
            show_mst_overlay=False,
        )

        fig4d_layers: List[Tuple[int, np.ndarray]] = []
        use_stc_fig4 = traj_mode in ("paper1_alg3_faithful", "paper1_alg3", "paper1_alg3_stc")

        if use_stc_fig4:
            from .stc_endpoint_tree import build_stc_closed_trajectory_for_subgraph
        else:
            from .algorithm3_global_tree import compute_branch_tree_trajectory_debug

        for sid in range(k):
            bpath = out_dir / f"paper1_baseline_fig4b_branches_case{preset.obstacle_case.name}_{mode_tag}_k{k}_seed{case_seed}_sid{sid}.png"
            cpath = out_dir / f"paper1_baseline_fig4c_tree_case{preset.obstacle_case.name}_{mode_tag}_k{k}_seed{case_seed}_sid{sid}.png"
            dpath = out_dir / f"paper1_baseline_fig4d_traj_case{preset.obstacle_case.name}_{mode_tag}_k{k}_seed{case_seed}_sid{sid}.png"

            if use_stc_fig4:
                pts, dbg = build_stc_closed_trajectory_for_subgraph(
                    graph,
                    partition,
                    sid,
                    r=float(preset.region.r),
                    grid_step_factor=stc_gsf,
                    grid_phase=stc_grid_phase,
                    connect_tol=1e-4,
                    obstacles=getattr(map2d, "obstacles", None),
                    region_size=float(map2d.region_size),
                )
                cell_branches = dbg.cell_branches
                tree_edges_geom = dbg.edges_geom
                tree_vertices = dbg.vertices
                portal_points = dbg.portal_points
                mst_edges = dbg.mst_edges_cells
                fig4_grid_step = float(getattr(dbg, "macro_grid_step_factor", stc_gsf))
                fig4_grid_phase = float(dbg.grid_phase_used)
            else:
                pts, _turns, _portals, dbg = compute_branch_tree_trajectory_debug(
                    graph,
                    partition,
                    sid,
                    r=float(preset.region.r),
                    grid_step_factor=stc_gsf,
                    grid_phase=float(stc_grid_phase) if stc_grid_phase is not None else 0.0,
                    connect_tol=1e-4,
                    obstacles=getattr(map2d, "obstacles", None),
                )
                cell_branches = dbg.cell_branches
                tree_edges_geom = dbg.global_tree_edges_geom
                tree_vertices = None
                portal_points = dbg.portal_points
                mst_edges = dbg.mst_edges
                fig4_grid_step = float(stc_gsf)
                fig4_grid_phase = None

            fig4d_layers.append((sid, pts))

            plot_fig4_b_branches(
                map2d=map2d,
                graph=graph,
                partition=partition,
                sid=sid,
                cell_branches=cell_branches,
                out_path=bpath,
                r=float(preset.region.r),
                stc_macro_grid_step_factor=fig4_grid_step if use_stc_fig4 else None,
                stc_grid_phase_used=fig4_grid_phase,
            )
            plot_fig4_c_tree(
                map2d=map2d,
                graph=graph,
                partition=partition,
                sid=sid,
                cell_branches=cell_branches,
                global_tree_edges_geom=tree_edges_geom,
                tree_vertices=tree_vertices,
                portal_points=portal_points,
                mst_edges=mst_edges,
                out_path=cpath,
                show_mst_overlay=False,
                show_portals=False,
                show_scan_branches=False,
                r=float(preset.region.r),
                grid_step_factor=fig4_grid_step,
                show_coverage_squares=bool(use_stc_fig4),
                stc_grid_phase_used=fig4_grid_phase if use_stc_fig4 else None,
            )
            plot_fig4_d_trajectory(
                map2d=map2d,
                graph=graph,
                partition=partition,
                sid=sid,
                trajectory_points=pts,
                out_path=dpath,
                r=float(preset.region.r),
                macro_grid_step_factor=fig4_grid_step if use_stc_fig4 else None,
                grid_phase_used=fig4_grid_phase,
            )

        fig4d_combined = out_dir / f"paper1_baseline_fig4d_traj_combined_case{preset.obstacle_case.name}_{mode_tag}_k{k}_seed{case_seed}.png"
        plot_fig4_d_trajectories_combined(
            map2d=map2d,
            graph=graph,
            partition=partition,
            layers=fig4d_layers,
            out_path=fig4d_combined,
            r=float(preset.region.r),
        )
    except Exception as exc:
        if progress is not None:
            progress.info(f"Baseline Fig.4 plots skipped: {exc}")

    return str(out_path.resolve()), markers_path
