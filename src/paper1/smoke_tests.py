from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np

from .cell_decomposition import SubregionRect, decompose_region
from .graph_builder import build_graph
from .map_generation import generate_map_2d
from .io_viz import serialize_scenario, write_scenario_json
from .node_weight_paper1 import omega_and_strategy_eq3
from .paper1_alg3 import build_scan_branches_for_cell, polyline_from_scan_branches_serpentine
from .partitioning import partition_graph
from .run_progress import ProgressReporter, RunPhase
from .tracking6dof import simulate_tracking
from .trajectory_generation import generate_trajectories, subregion_lawnmower_path


def _is_connected(nodes: set[int], adj: list[list[int]]) -> bool:
    if not nodes:
        return False
    start = next(iter(nodes))
    visited = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v in nodes and v not in visited:
                visited.add(v)
                stack.append(v)
    return visited == nodes


def _assert_segments_axis_aligned(pts: np.ndarray, *, tol: float = 1e-3) -> None:
    p = np.asarray(pts, dtype=float)
    if p.shape[0] < 2:
        return
    for i in range(p.shape[0] - 1):
        dx = abs(float(p[i + 1, 0] - p[i, 0]))
        dy = abs(float(p[i + 1, 1] - p[i, 1]))
        assert dx <= tol or dy <= tol, f"non axis-aligned segment at {i}: dx={dx}, dy={dy}"


def run_smoke_tests() -> None:
    w, s = omega_and_strategy_eq3(6.0, 4.0, r=1.0, alpha_v=1.0, alpha_w=0.5)
    assert math.isfinite(w) and s in ("horizontal", "vertical")
    sub = SubregionRect(0.0, 0.0, 6.0, 4.0)
    br = build_scan_branches_for_cell(sub, 0, strategy=s, r=1.0)
    assert len(br) >= 1
    pb = polyline_from_scan_branches_serpentine(br)
    pl = subregion_lawnmower_path(sub, strategy=s, r=1.0, grid_step_factor=2.0)
    assert pb.shape == pl.shape and np.allclose(pb, pl, atol=1e-9)

    # Small configuration to keep runtime low.
    region_size = 120.0
    r = 1.0
    u_des = 1.0
    yaw_rate_limit = 0.5
    k = 3

    # Place obstacles with a deterministic seed.
    map2d = generate_map_2d(
        region_size=region_size,
        num_obstacles=8,
        min_size=8.0,
        max_size=18.0,
        seed=0,
    )

    subregions = decompose_region(map2d=map2d, r=r, k_uav=k)
    assert subregions, "Decomposition returned empty subregions."

    graph = build_graph(
        subregions=subregions,
        r=r,
        u_des=u_des,
        yaw_rate_limit=yaw_rate_limit,
        dt_omega=0.05,
        keep_largest_component=True,
    )
    assert len(graph.subregions) >= k, "Graph has too few nodes for requested k."
    assert len(graph.edges) > 0, "Graph edges are empty."

    partition = partition_graph(graph, k=k, seed=0)
    assert len(partition.node_sets) == k
    # Connectedness check for each subgraph.
    adj = graph.adjacency_list()
    for sid, nodes in enumerate(partition.node_sets):
        assert nodes, f"Subgraph {sid} is empty."
        assert _is_connected(nodes, adj), f"Subgraph {sid} is not connected."

    scenario = serialize_scenario(
        map2d=map2d,
        graph=graph,
        partition=partition,
        case_id=1,
        k=k,
        seed=0,
        preset_name="smoke",
        coverage_r=r,
        omega_alpha_v=u_des,
        omega_alpha_w=yaw_rate_limit,
    )
    assert "phi" in scenario["partition"] and len(scenario["partition"]["phi"]) == len(graph.subregions)
    assert scenario["obstacles"]
    jpath = Path(tempfile.gettempdir()) / "paper1_smoke_scenario.json"
    write_scenario_json(jpath, scenario)
    assert jpath.stat().st_size > 0

    trajectories = generate_trajectories(
        graph,
        partition,
        r=r,
        obstacles=map2d.obstacles,
        mode="paper1_alg3_faithful",
        region_size=float(map2d.region_size),
    )
    assert trajectories[0].traj_version == "paper1_alg3_stc_endpoint_tree_v1"
    for sid, tr in enumerate(trajectories):
        pts = np.asarray(tr.points)
        assert pts.shape[0] >= 2, f"Trajectory {sid} has too few points."
        # Closed loop: last point should be near the first.
        assert np.linalg.norm(pts[-1] - pts[0]) < 1e-6, f"Trajectory {sid} is not closed."
        _assert_segments_axis_aligned(pts, tol=1e-2)

    tr_stc = generate_trajectories(
        graph,
        partition,
        r=r,
        obstacles=map2d.obstacles,
        mode="paper1_alg3_stc",
        region_size=float(map2d.region_size),
    )
    assert tr_stc[0].traj_version == "paper1_alg3_stc_endpoint_tree_v1"

    tr_portal = generate_trajectories(
        graph,
        partition,
        r=r,
        obstacles=map2d.obstacles,
        mode="paper1_alg3_global_tree_portal",
        region_size=float(map2d.region_size),
    )
    assert tr_portal[0].traj_version == "paper1_alg3_global_tree_portal_v1"

    tr_legacy = generate_trajectories(
        graph,
        partition,
        r=r,
        obstacles=map2d.obstacles,
        mode="paper1_alg3_faithful_legacy",
        region_size=float(map2d.region_size),
    )
    assert tr_legacy[0].traj_version == "paper1_alg3_faithful_legacy_concat_v1"
    for sid, tr in enumerate(tr_legacy):
        pts = np.asarray(tr.points)
        assert pts.shape[0] >= 2, f"Legacy trajectory {sid} has too few points."
        assert np.linalg.norm(pts[-1] - pts[0]) < 1e-6, f"Legacy trajectory {sid} is not closed."
        _assert_segments_axis_aligned(pts, tol=1e-2)

    tr_union = generate_trajectories(
        graph, partition, r=r, obstacles=map2d.obstacles, mode="union_serpentine"
    )
    assert len(tr_union) == k
    for sid, tr in enumerate(tr_union):
        pts = np.asarray(tr.points)
        assert pts.shape[0] >= 2, f"Union trajectory {sid} has too few points."
        assert np.linalg.norm(pts[-1] - pts[0]) < 1e-6, f"Union trajectory {sid} is not closed."
        _assert_segments_axis_aligned(pts, tol=1e-2)

    # 6-DOF tracking sanity: no NaNs / stable output.
    for sid in range(k):
        tracking = simulate_tracking(
            trajectories[sid],
            r=r,
            u_des=u_des,
            yaw_rate_limit=yaw_rate_limit,
            dt=0.05,
            disturbance_std=0.0,
            method="rk4",
        )
        xs = tracking.xs
        assert xs.size > 0, f"Tracking {sid} produced empty states."
        assert np.all(np.isfinite(xs)), f"Tracking {sid} produced non-finite values."
        assert tracking.reached_goal, f"Tracking {sid} did not converge to the end of the path."
        assert tracking.terminal_position_error_m <= max(1.0, r), f"Tracking {sid} position error too large."

    # ProgressReporter + log file (minimal integration).
    log_path = Path(tempfile.gettempdir()) / "paper1_smoke_progress.log"
    try:
        log_path.unlink()
    except OSError:
        pass
    rep = ProgressReporter(log_path=str(log_path), heartbeat_interval_s=60.0, heartbeat_enabled=False)
    rep.start()
    try:
        rep.configure(run_label="case=1 k=2 seed=0")
        rep.set_phase(RunPhase.MAP_GEN, "smoke")
        rep.set_phase(RunPhase.DONE, "smoke reporter ok")
    finally:
        rep.close()
    text = log_path.read_text(encoding="utf-8")
    assert "MAP_GEN" in text and "run_start" in text, "progress log missing expected events"

    print("[paper1] smoke_tests passed.")


if __name__ == "__main__":
    run_smoke_tests()
