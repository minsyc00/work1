from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple

import numpy as np

from .cell_decomposition import decompose_region
from .config import ExperimentPreset
from .fusion_config import FusionPlanConfig, USVSurveyConfig
from .graph_builder import build_graph
from .graph_builder import build_graph_from_convex_cells
from .io_viz import (
    plot_fig4_b_branches,
    plot_fig4_c_tree,
    plot_fig4_d_trajectory,
    plot_fig4_d_trajectories_combined,
    plot_coverage_start_end_markers,
    plot_partition,
    serialize_scenario,
    write_scenario_json,
)
from .map_generation import generate_map_2d, load_map_2d_from_json
from .paper2_mvp_planner import optimize_partition_paths_mvp
from .partitioning import partition_graph
from .polygon_convex_decomposition import decompose_region_convex_bisect
from .run_progress import RunPhase
from .dubins_smoothing import DubinsSmoothingConfig, smooth_closed_polyline_dubins
from .mpc_tracking import simulate_tracking_mpc
from .tracking6dof import compute_turn_count_from_reference, simulate_tracking
from .trajectory_generation import generate_trajectories
from .trajectory_generation import subgraph_visit_order

if TYPE_CHECKING:
    from .run_progress import ProgressReporter


def run_and_measure_one_case(
    *,
    preset: ExperimentPreset,
    k: int,
    seed: int,
    disturbance_std: float,
    plot: bool = False,
    plot_dir: str = "paper1_plots",
    dt: float = 0.05,
    progress: Optional["ProgressReporter"] = None,
    case_id: int = 0,
    save_map_json: bool = True,
    map_json_path: Optional[str] = None,
    partition_plot: bool = True,
    partition_mst_overlay: bool = False,
    traj_mode: Literal[
        "paper1_alg3_faithful",
        "paper1_alg3_branch_merge",
        "paper1_alg3_stc",
        "paper1_alg3_global_tree_portal",
        "paper1_alg3_faithful_legacy",
        "paper1_alg3_unified",
        "paper1_alg3",
        "union_serpentine",
    ] = "paper1_alg3_faithful",
    omega_use_6dof: bool = False,
    use_dubins: bool = False,
    dubins_rmin: Optional[float] = None,
    use_mpc_tracking: bool = False,
    boundary_snap_step: Optional[float] = None,
    stc_grid_phase: Optional[float] = None,
    stc_grid_step_factor: Optional[float] = None,
    fusion_cfg: Optional[FusionPlanConfig] = None,
    survey_cfg: Optional[USVSurveyConfig] = None,
) -> Dict[str, Any]:
    """Run one (case, k) configuration: planning + 6-DOF tracking; return metrics."""
    region = preset.region
    obs_cfg = preset.obstacle_case
    stc_gsf = 2.0 if stc_grid_step_factor is None else float(stc_grid_step_factor)

    t_plan0 = time.perf_counter()

    # --- Map generation ---
    if progress is not None:
        progress.set_phase(RunPhase.MAP_GEN, f"obstacles={obs_cfg.num_obstacles} region={region.region_size}m")
    if map_json_path is not None and Path(map_json_path).is_file():
        map2d = load_map_2d_from_json(map_json_path)
        if progress is not None:
            progress.info(f"Loaded map from JSON: {Path(map_json_path).resolve()}")
    else:
        map2d = generate_map_2d(
            region_size=region.region_size,
            num_obstacles=obs_cfg.num_obstacles,
            min_size=obs_cfg.min_size,
            max_size=obs_cfg.max_size,
            seed=seed,
            boundary_snap_step=boundary_snap_step,
        )

    # --- Region decomposition (sweep-like) ---
    if progress is not None:
        progress.set_phase(RunPhase.II_A_DECOMPOSE, f"r={region.r} k_uav={k}")
    fusion_active = fusion_cfg is not None and survey_cfg is not None
    convex_cells = None
    if fusion_active and fusion_cfg.decomposition_mode == "paper2_convex_bisect":
        subregions = []
        decomp = decompose_region_convex_bisect(
            map2d=map2d,
            r=region.r,
            k_uav=k,
            boundary_snap_step=boundary_snap_step,
        )
        convex_cells = decomp.cells
        if not convex_cells:
            raise RuntimeError("Convex decomposition returned empty cells.")
    else:
        subregions = decompose_region(
            map2d=map2d,
            r=region.r,
            k_uav=k,
            boundary_snap_step=boundary_snap_step,
        )
        if not subregions:
            raise RuntimeError("Decomposition returned empty subregions.")

    # --- Graph construction ---
    if fusion_active:
        omega_mode = f"fused {fusion_cfg.weight_mode}"
    elif region.swath_b is not None:
        omega_mode = "multibeam closed-form"
    elif omega_use_6dof:
        omega_mode = "6-DOF tracking per node"
    else:
        omega_mode = "Paper 1 Eq.(3)"
    if progress is not None:
        progress.set_phase(RunPhase.GRAPH_BUILD, f"adjacency + omega ({omega_mode})")
    if fusion_active and convex_cells is not None:
        graph = build_graph_from_convex_cells(
            cells=convex_cells,
            survey_cfg=survey_cfg,
            keep_largest_component=True,
            progress=progress,
        )
    else:
        graph = build_graph(
            subregions=subregions,
            r=region.r,
            u_des=region.u_des,
            yaw_rate_limit=region.yaw_rate_limit,
            dt_omega=dt,
            keep_largest_component=True,
            progress=progress,
            swath_b=region.swath_b,
            overlap_gamma=region.overlap_gamma,
            omega_alpha_v=region.omega_alpha_v,
            omega_alpha_w=region.omega_alpha_w,
            omega_use_6dof=omega_use_6dof,
        )
    if len(graph.subregions) == 0:
        raise RuntimeError("Graph is empty after largest component filtering.")

    # --- Partitioning (Alg.1 + Alg.2 heuristic) ---
    if progress is not None:
        progress.set_phase(RunPhase.PARTITION, "Alg.1 init + Alg.2 balance")
    partition = partition_graph(graph, k=k, seed=seed)

    case_label = preset.obstacle_case.name
    out_plot_dir = Path(plot_dir).resolve()
    out_plot_dir.mkdir(parents=True, exist_ok=True)

    map_json_written: Optional[str] = None
    partition_png_written: Optional[str] = None
    if save_map_json and not fusion_active:
        json_path = map_json_path
        if json_path is None:
            json_path = str(out_plot_dir / f"paper1_map_{case_label}_case{case_id}_k{k}_seed{seed}.json")
        scenario = serialize_scenario(
            map2d=map2d,
            graph=graph,
            partition=partition,
            case_id=case_id,
            k=k,
            seed=seed,
            preset_name=case_label,
            coverage_r=region.r,
            swath_b=region.swath_b,
            overlap_gamma=region.overlap_gamma,
            omega_alpha_v=region.omega_alpha_v if region.omega_alpha_v is not None else region.u_des,
            omega_alpha_w=region.omega_alpha_w if region.omega_alpha_w is not None else region.yaw_rate_limit,
        )
        write_scenario_json(json_path, scenario)
        map_json_written = str(Path(json_path).resolve())

    if partition_plot and not fusion_active:
        try:
            part_path = out_plot_dir / f"paper1_partition_{case_label}_case{case_id}_k{k}_seed{seed}.png"
            plot_partition(
                map2d=map2d,
                graph=graph,
                partition=partition,
                k=k,
                seed=seed,
                case_label=case_label,
                out_path=part_path,
                show_tree=True,
                show_mst_overlay=partition_mst_overlay,
            )
            partition_png_written = str(part_path.resolve())
            if progress is not None:
                progress.info(f"Partition plot saved to: {partition_png_written}")
        except Exception as exc:
            if progress is not None:
                progress.info(f"Partition plot skipped: {exc}")

    # --- Trajectory generation (Paper IV / Alg.3-style stitch, or union serpentine) ---
    if fusion_active:
        tr_msg = "Paper2 MVP: vertex-edge convex cells + nearest-neighbor + macro 2-opt + pattern-DP + SE(2) guide + CBF+MPC transfer + 6-DOF validation"
    elif traj_mode == "union_serpentine":
        tr_msg = "union serpentine (2r)"
    elif traj_mode == "paper1_alg3_unified":
        tr_msg = "Paper IV DFS + subgraph-unified strip axis (legacy)"
    elif traj_mode == "paper1_alg3_stc":
        tr_msg = (
            "STC comparison mode: macro lattice-tree surrogate for Fig.4(c)(d)"
        )
    elif traj_mode == "paper1_alg3_global_tree_portal":
        tr_msg = (
            "paper1 branch-tree baseline (compat alias): Eq.(3) branches + local Ti + merged global T + loop"
        )
    elif traj_mode == "paper1_alg3_branch_merge":
        tr_msg = (
            "Paper IV Algorithm 3 intracell branch merge + portal/MST stitching (baseline reproduction)"
        )
    elif traj_mode == "paper1_alg3_faithful_legacy":
        tr_msg = (
            "Paper IV Eq.(3) branches + MST DFS + legacy end-to-start bridges (no portal-on-MST-edge stitch)"
        )
    else:
        tr_msg = (
            "Paper1 Fig.4(c)(d) baseline: STC lattice-tree coverage loop"
        )
    if progress is not None:
        progress.set_phase(RunPhase.TRAJ_ALG3, tr_msg)
    if fusion_active and convex_cells is not None and survey_cfg is not None and fusion_cfg is not None:
        plans = optimize_partition_paths_mvp(
            list(graph.subregions),
            partition,
            survey_cfg,
            fusion_cfg,
            obstacles=map2d.obstacles,
        )
        trajectories = [p.trajectory for p in plans]
        fusion_solution_metadata = [dict(p.solution.metadata) for p in plans]
        trajectories_ref = None
    else:
        trajectories = generate_trajectories(
            graph,
            partition,
            r=region.r,
            obstacles=map2d.obstacles,
            mode=traj_mode,
            grid_phase=stc_grid_phase,
            grid_step_factor=stc_gsf,
            region_size=float(map2d.region_size),
        )
        trajectories_ref = [type(tr)(points=np.asarray(tr.points, dtype=float).copy(), turn_count_alg3=tr.turn_count_alg3, traj_version=tr.traj_version) for tr in trajectories]
        fusion_solution_metadata = None
    if use_dubins and not fusion_active:
        # Default Dubins radius from v/omega bound.
        r_min = float(dubins_rmin) if dubins_rmin is not None else float(max(region.u_des / max(region.yaw_rate_limit, 1e-6), 0.1))
        cfg = DubinsSmoothingConfig(r_min=r_min, sample_ds=max(region.r * 0.5, 0.25))
        for i, tr in enumerate(trajectories):
            sm = smooth_closed_polyline_dubins(np.asarray(tr.points, dtype=float), cfg)
            trajectories[i] = type(tr)(
                points=sm,
                turn_count_alg3=tr.turn_count_alg3,
                traj_version=(tr.traj_version + "_dubins") if tr.traj_version else "dubins_smoothed_v1",
            )

    planning_runtime_s = time.perf_counter() - t_plan0

    # --- Tracking simulation ---
    turn_counts: List[int] = []
    completion_times: List[float] = []
    reached_flags: List[bool] = []

    tracking_results: List[Dict[str, Any]] = []
    t_track0 = time.perf_counter()
    for sid in range(k):
        if progress is not None:
            progress.set_phase(RunPhase.TRACK_UAV, f"6-DOF tracking sid={sid} (k={k})")
            progress.set_subprogress(sid + 1, k, tail="")
        tr = trajectories[sid]

        turns = getattr(tr, "turn_count_alg3", None)
        if turns is None:
            turns = compute_turn_count_from_reference(tr)
        turn_counts.append(turns)

        if use_mpc_tracking:
            tracking = simulate_tracking_mpc(
                tr,
                r=region.r,
                u_des=region.u_des,
                yaw_rate_limit=region.yaw_rate_limit,
                dt=dt,
                disturbance_std=disturbance_std,
            )
        else:
            tracking = simulate_tracking(
                tr,
                r=region.r,
                u_des=region.u_des,
                yaw_rate_limit=region.yaw_rate_limit,
                dt=dt,
                disturbance_std=disturbance_std,
                method="rk4",
            )
        completion_times.append(float(tracking.completion_time_s))
        reached_flags.append(bool(tracking.reached_goal))

        tracking_results.append(
            {
                "sid": sid,
                "completion_time_s": float(tracking.completion_time_s),
                "reached_goal": bool(tracking.reached_goal),
                "turn_count_ref": turns,
                "terminal_position_error_m": float(tracking.terminal_position_error_m),
                "terminal_heading_error_rad": float(tracking.terminal_heading_error_rad),
            }
        )

    tracking_runtime_s = time.perf_counter() - t_track0

    completion_time = float(np.max(completion_times)) if completion_times else 0.0
    avg_completion_time = float(np.mean(completion_times)) if completion_times else 0.0
    total_turns = int(np.sum(turn_counts))
    avg_turns = float(np.mean(turn_counts)) if turn_counts else 0.0
    all_tracking_reached_goal = bool(all(reached_flags)) if reached_flags else True

    # Load balance metrics from partition node weights.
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

    markers_plot_written: Optional[str] = None
    if plot and not fusion_active:
        if progress is not None:
            progress.set_phase(RunPhase.PLOT, plot_dir)
        _, markers_plot_written = _try_plot_case(
            plot_dir=plot_dir,
            preset=preset,
            case_seed=seed,
            k=k,
            map2d=map2d,
            graph=graph,
            partition=partition,
            trajectories=trajectories,
            trajectories_ref=trajectories_ref if use_dubins else None,
            progress=progress,
            stc_gsf=stc_gsf,
            stc_grid_phase=stc_grid_phase,
            traj_mode=traj_mode,
        )
    elif plot and fusion_active:
        if progress is not None:
            progress.set_phase(RunPhase.PLOT, plot_dir)
        fusion_plot_written, markers_plot_written, partition_png_written = _try_plot_case_fusion(
            plot_dir=plot_dir,
            preset=preset,
            case_seed=seed,
            k=k,
            map2d=map2d,
            graph=graph,
            partition=partition,
            trajectories=trajectories,
            survey_cfg=survey_cfg,
            progress=progress,
        )

    if progress is not None:
        progress.set_phase(RunPhase.DONE, "run_and_measure_one_case complete")

    traj_pipeline_version = ""
    for tr in trajectories:
        tv = getattr(tr, "traj_version", "") or ""
        if tv:
            traj_pipeline_version = tv
            break

    return {
        "k": k,
        "seed": seed,
        "case_id": case_id,
        "region_size": float(preset.region.region_size),
        "traj_mode": traj_mode,
        "traj_pipeline_version": traj_pipeline_version,
        "fusion_active": bool(fusion_active),
        "fusion_planner_mode": fusion_cfg.single_usv_planner_mode if fusion_active and fusion_cfg is not None else None,
        "fusion_solution_metadata": fusion_solution_metadata,
        "omega_use_6dof": omega_use_6dof,
        "use_dubins": bool(use_dubins),
        "dubins_rmin": float(dubins_rmin) if dubins_rmin is not None else None,
        "use_mpc_tracking": bool(use_mpc_tracking),
        "boundary_snap_step": float(boundary_snap_step) if boundary_snap_step is not None else None,
        "planning_runtime_s": float(planning_runtime_s),
        "tracking_runtime_s": float(tracking_runtime_s),
        "completion_time_s": completion_time,
        "avg_completion_time_s": avg_completion_time,
        "turn_counts_ref": turn_counts,
        "total_turns_ref": total_turns,
        "avg_turns_ref": avg_turns,
        "all_tracking_reached_goal": all_tracking_reached_goal,
        "load_balance": load_balance,
        "tracking_results": tracking_results,
        "map_json_path": map_json_written,
        "partition_plot_path": partition_png_written,
        "markers_plot_path": markers_plot_written,
    }


def _try_plot_case(
    *,
    plot_dir: str,
    preset: ExperimentPreset,
    case_seed: int,
    k: int,
    map2d,
    graph,
    partition,
    trajectories,
    trajectories_ref=None,
    progress: Optional["ProgressReporter"] = None,
    stc_gsf: float = 2.0,
    stc_grid_phase: Optional[float] = None,
    traj_mode: str = "paper1_alg3_faithful",
) -> tuple[Optional[str], Optional[str]]:
    # Best-effort plotting (optional dependency).
    try:
        import matplotlib.pyplot as plt
    except Exception:
        msg = "matplotlib not available; skipping plot."
        if progress is not None:
            progress.info(msg)
        else:
            print("[paper1] matplotlib not available; skipping plot.")
        return None, None

    from pathlib import Path

    out_dir = Path(plot_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(1, 1, 1)
    L = float(map2d.region_size)
    ax.set_title(f"paper1 case={preset.obstacle_case.name}, k={k}, seed={case_seed}")
    ax.set_xlim(-5, L + 5)
    ax.set_ylim(-5, L + 5)
    ax.set_aspect("equal", "box")

    # Obstacles.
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

    # Trajectories.
    for sid, tr in enumerate(trajectories):
        pts = np.asarray(tr.points)
        if pts.size == 0:
            continue
        if trajectories_ref is not None and sid < len(trajectories_ref):
            pref = np.asarray(trajectories_ref[sid].points)
            if pref.size > 0:
                ax.plot(pref[:, 0], pref[:, 1], linewidth=0.9, linestyle="--", alpha=0.7, label=f"UAV{sid} ref")
        ax.plot(pts[:, 0], pts[:, 1], linewidth=1.5, label=f"UAV{sid}")

    _handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(loc="upper right", fontsize=8)
    out_path = out_dir / f"paper1_{preset.obstacle_case.name}_k{k}_seed{case_seed}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    if progress is not None:
        progress.info(f"Plot saved to: {out_path}")
    else:
        print(f"[paper1] Plot saved to: {out_path}")

    markers_path: Optional[str] = None
    try:
        mpath = out_dir / f"paper1_{preset.obstacle_case.name}_k{k}_seed{case_seed}_markers.png"
        plot_coverage_start_end_markers(
            map2d=map2d,
            graph=graph,
            partition=partition,
            trajectories=trajectories,
            k=k,
            seed=case_seed,
            case_label=preset.obstacle_case.name,
            out_path=mpath,
        )
        markers_path = str(mpath.resolve())
        if progress is not None:
            progress.info(f"Markers plot saved to: {markers_path}")
        else:
            print(f"[paper1] Markers plot saved to: {markers_path}")
    except Exception as exc:
        if progress is not None:
            progress.info(f"Markers plot skipped: {exc}")

    if traj_mode not in (
        "paper1_alg3_faithful",
        "paper1_alg3_branch_merge",
        "paper1_alg3",
        "paper1_alg3_stc",
        "paper1_alg3_global_tree_portal",
    ):
        return str(out_path.resolve()), markers_path

    # --- Fig.4 step-by-step exports (paper-faithful branch merge by default; STC kept as explicit comparison). ---
    try:
        fig4a = out_dir / f"paper1_fig4a_partition_case{preset.obstacle_case.name}_k{k}_seed{case_seed}.png"
        plot_partition(
            map2d=map2d,
            graph=graph,
            partition=partition,
            k=k,
            seed=case_seed,
            case_label=preset.obstacle_case.name,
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
            bpath = out_dir / f"paper1_fig4b_branches_case{preset.obstacle_case.name}_k{k}_seed{case_seed}_sid{sid}.png"
            cpath = out_dir / f"paper1_fig4c_tree_case{preset.obstacle_case.name}_k{k}_seed{case_seed}_sid{sid}.png"
            dpath = out_dir / f"paper1_fig4d_traj_case{preset.obstacle_case.name}_k{k}_seed{case_seed}_sid{sid}.png"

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
                    intracell="algorithm3" if traj_mode == "paper1_alg3_branch_merge" else "serpentine",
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

        fig4d_combined = (
            out_dir / f"paper1_fig4d_traj_combined_case{preset.obstacle_case.name}_k{k}_seed{case_seed}.png"
        )
        plot_fig4_d_trajectories_combined(
            map2d=map2d,
            graph=graph,
            partition=partition,
            layers=fig4d_layers,
            out_path=fig4d_combined,
            r=float(preset.region.r),
        )
        if progress is not None:
            progress.info(f"Fig.4(d) combined saved to: {fig4d_combined.resolve()}")
    except Exception as exc:
        if progress is not None:
            progress.info(f"Fig.4 step plots skipped: {exc}")

    return str(out_path.resolve()), markers_path


def _try_plot_case_fusion(
    *,
    plot_dir: str,
    preset: ExperimentPreset,
    case_seed: int,
    k: int,
    map2d,
    graph,
    partition,
    trajectories,
    survey_cfg: Optional[USVSurveyConfig] = None,
    progress: Optional["ProgressReporter"] = None,
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Polygon
    except Exception:
        msg = "matplotlib not available; skipping fused plots."
        if progress is not None:
            progress.info(msg)
        else:
            print(f"[paper1] {msg}")
        return None, None, None

    from pathlib import Path

    out_dir = Path(plot_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("tab10")
    L = float(map2d.region_size)
    case_label = preset.obstacle_case.name
    survey_note = None
    if survey_cfg is not None:
        survey_note = (
            f"Rectangular sensing window: l={float(survey_cfg.window_length_l):g} m, "
            f"b={float(survey_cfg.swath_width_b):g} m"
        )

    def _draw_obstacles(ax: Any) -> None:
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

    # Main fused overview.
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(1, 1, 1)
    title = f"paper1 fusion MVP | rectangular sensing | case={case_label}, k={k}, seed={case_seed}"
    ax.set_title(title)
    ax.set_xlim(-5, L + 5)
    ax.set_ylim(-5, L + 5)
    ax.set_aspect("equal", "box")
    _draw_obstacles(ax)
    if survey_note is not None:
        ax.text(
            0.01,
            0.01,
            survey_note,
            transform=ax.transAxes,
            fontsize=8,
            color="0.25",
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.75", "boxstyle": "round,pad=0.25"},
        )
    for i, cell in enumerate(graph.subregions):
        sid = int(partition.phi[i])
        poly = Polygon(np.asarray(cell.vertices, dtype=float), closed=True, facecolor=cmap(sid % 10), edgecolor="black", linewidth=0.8, alpha=0.20)
        ax.add_patch(poly)
    for sid, tr in enumerate(trajectories):
        pts = np.asarray(tr.points, dtype=float)
        if pts.size == 0:
            continue
        ax.plot(pts[:, 0], pts[:, 1], linewidth=1.5, color=cmap(sid % 10), label=f"USV{sid}")
    _handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(loc="upper right", fontsize=8)
    out_path = out_dir / f"paper1_{case_label}_k{k}_seed{case_seed}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    # Partition plot.
    part_fig = plt.figure(figsize=(8, 8))
    pax = part_fig.add_subplot(1, 1, 1)
    pax.set_title(f"paper1 fusion partition | rectangular sensing | case={case_label}, k={k}, seed={case_seed}")
    pax.set_xlim(-5, L + 5)
    pax.set_ylim(-5, L + 5)
    pax.set_aspect("equal", "box")
    _draw_obstacles(pax)
    if survey_note is not None:
        pax.text(
            0.01,
            0.01,
            survey_note,
            transform=pax.transAxes,
            fontsize=8,
            color="0.25",
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.75", "boxstyle": "round,pad=0.25"},
        )
    for i, cell in enumerate(graph.subregions):
        sid = int(partition.phi[i])
        poly = Polygon(np.asarray(cell.vertices, dtype=float), closed=True, facecolor=cmap(sid % 10), edgecolor="black", linewidth=0.8, alpha=0.25)
        pax.add_patch(poly)
        cx, cy = np.asarray(cell.centroid, dtype=float)
        pax.text(cx, cy, f"n{i}", ha="center", va="center", fontsize=6, color="0.2")
    centers = graph.centers
    for sid in range(k):
        for u, v in partition.tree_edges[sid]:
            p0 = centers[u]
            p1 = centers[v]
            pax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=cmap(sid % 10), linewidth=1.0, alpha=0.85)
    partition_path = out_dir / f"paper1_partition_{case_label}_k{k}_seed{case_seed}.png"
    part_fig.savefig(partition_path, dpi=150)
    plt.close(part_fig)

    # Start/end markers plot.
    mfig = plt.figure(figsize=(8, 8))
    maxis = mfig.add_subplot(1, 1, 1)
    maxis.set_title(f"paper1 fusion start/end | rectangular sensing | case={case_label}, k={k}, seed={case_seed}")
    maxis.set_xlim(-5, L + 5)
    maxis.set_ylim(-5, L + 5)
    maxis.set_aspect("equal", "box")
    _draw_obstacles(maxis)
    if survey_note is not None:
        maxis.text(
            0.01,
            0.01,
            survey_note,
            transform=maxis.transAxes,
            fontsize=8,
            color="0.25",
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.75", "boxstyle": "round,pad=0.25"},
        )
    path_handles: List[Any] = []
    for sid, tr in enumerate(trajectories):
        pts = np.asarray(tr.points, dtype=float)
        if pts.size == 0:
            continue
        c = cmap(sid % 10)
        maxis.plot(pts[:, 0], pts[:, 1], linewidth=1.2, color=c, alpha=0.75)
        path_handles.append(Line2D([0], [0], color=c, lw=2, label=f"USV{sid} path"))
        p0 = pts[0]
        pend = pts[-1] if pts.shape[0] < 2 else pts[-1]
        maxis.scatter([p0[0]], [p0[1]], s=120, marker="^", c=[c], edgecolors="k", linewidths=1.0, zorder=5)
        maxis.scatter([pend[0]], [pend[1]], s=120, marker="v", c=[c], edgecolors="k", linewidths=1.0, zorder=5)
        visit = subgraph_visit_order(partition, sid)
        if visit:
            rc = centers[visit[0]]
            lc = centers[visit[-1]]
            maxis.scatter([rc[0]], [rc[1]], s=180, marker="*", c=[c], edgecolors="k", linewidths=0.8, zorder=6)
            maxis.scatter([lc[0]], [lc[1]], s=90, marker="D", c=[c], edgecolors="k", linewidths=0.8, zorder=6)
    sym = [
        Line2D([0], [0], marker="^", linestyle="None", color="gray", markersize=10, label="USV start"),
        Line2D([0], [0], marker="v", linestyle="None", color="gray", markersize=10, label="USV end"),
        Line2D([0], [0], marker="*", linestyle="None", color="gray", markersize=12, label="Tree root"),
        Line2D([0], [0], marker="D", linestyle="None", color="gray", markersize=8, label="Tree DFS-last"),
    ]
    maxis.legend(handles=path_handles + sym, loc="upper left", fontsize=7, framealpha=0.92)
    markers_path = out_dir / f"paper1_{case_label}_k{k}_seed{case_seed}_markers.png"
    mfig.savefig(markers_path, dpi=150)
    plt.close(mfig)

    if progress is not None:
        progress.info(f"Fusion overview plot saved to: {out_path.resolve()}")
        progress.info(f"Fusion partition plot saved to: {partition_path.resolve()}")
        progress.info(f"Fusion markers plot saved to: {markers_path.resolve()}")

    return str(out_path.resolve()), str(markers_path.resolve()), str(partition_path.resolve())
