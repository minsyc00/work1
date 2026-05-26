"""Paper 1 Section IV: scanning branches, Algorithm 3-style spanning path, stitched polylines.

* **faithful** (default): each subregion’s parallel branches follow **Eq. (3)** via ``graph.scan_strategy``
  (Sec. IV: “according to (3)”). Intracellular route is boustrophedon on those branches (path tree on
  strip endpoints + connectors). Cells are visited in partition-tree DFS order; inter-cell links use
  Manhattan / obstacle-aware bridges; then loop closure.
* **unified**: legacy option — one horizontal vs vertical strip family per UAV (area-weighted vote),
  not per-cell Eq. (3), for comparison only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np

from .cell_decomposition import SubregionRect
from .map_generation import ObstacleRect
from .partitioning import PartitionResult

if TYPE_CHECKING:
    from .graph_builder import GraphData

from .algorithm3_tree import intracell_polyline_tree_stats
from .trajectory_generation import (
    Trajectory2D,
    _append_sweep_segment,
    _bridge_free_space,
    _dedupe_consecutive,
    _global_grid_strip_coords,
    _manhattan_bridge,
    _points_close,
    _union_primary_horizontal_from_graph,
    subgraph_visit_order_mst,
)


@dataclass(frozen=True)
class ScanBranch:
    """One parallel coverage segment (paper: scanning branch as start/end pair)."""

    cell_id: int
    strip_index: int  # index in enumerated strips (0..) for serpentine parity
    horizontal: bool  # True if segment is constant y (varies x)
    a: np.ndarray  # (2,) endpoint
    b: np.ndarray  # (2,)


def build_scan_branches_for_cell(
    sub: SubregionRect,
    cell_id: int,
    *,
    strategy: str,
    r: float,
    grid_step_factor: float = 2.0,
    grid_phase: float = 0.0,
    eps: float = 1e-9,
) -> List[ScanBranch]:
    """Enumerate axis-aligned scan branches for one rectangle on the world-fixed grid (step = grid_step_factor * r)."""
    w = sub.width()
    h = sub.height()
    if w <= eps or h <= eps:
        return []
    step = float(grid_step_factor * r)
    if step <= eps:
        return []

    x0, y0, x1, y1 = sub.x_min, sub.y_min, sub.x_max, sub.y_max
    branches: List[ScanBranch] = []

    if strategy == "vertical":
        if w >= h:
            strips = _global_grid_strip_coords(y0, y1, step, phase=grid_phase)
            for j, y in enumerate(strips):
                branches.append(
                    ScanBranch(
                        cell_id=cell_id,
                        strip_index=j,
                        horizontal=True,
                        a=np.array([x0, y], dtype=float),
                        b=np.array([x1, y], dtype=float),
                    )
                )
        else:
            strips = _global_grid_strip_coords(x0, x1, step, phase=grid_phase)
            for j, x in enumerate(strips):
                branches.append(
                    ScanBranch(
                        cell_id=cell_id,
                        strip_index=j,
                        horizontal=False,
                        a=np.array([x, y0], dtype=float),
                        b=np.array([x, y1], dtype=float),
                    )
                )
    else:
        if w >= h:
            strips = _global_grid_strip_coords(x0, x1, step, phase=grid_phase)
            for j, x in enumerate(strips):
                branches.append(
                    ScanBranch(
                        cell_id=cell_id,
                        strip_index=j,
                        horizontal=False,
                        a=np.array([x, y0], dtype=float),
                        b=np.array([x, y1], dtype=float),
                    )
                )
        else:
            strips = _global_grid_strip_coords(y0, y1, step, phase=grid_phase)
            for j, y in enumerate(strips):
                branches.append(
                    ScanBranch(
                        cell_id=cell_id,
                        strip_index=j,
                        horizontal=True,
                        a=np.array([x0, y], dtype=float),
                        b=np.array([x1, y], dtype=float),
                    )
                )

    return branches


def build_scan_branches_for_cell_unified_axis(
    sub: SubregionRect,
    cell_id: int,
    *,
    horizontal_strips: bool,
    r: float,
    grid_step_factor: float = 2.0,
    grid_phase: float = 0.0,
    eps: float = 1e-9,
) -> List[ScanBranch]:
    """Legacy: one strip orientation for all cells in a UAV (ignores per-cell Eq. (3) for geometry)."""
    w = sub.width()
    h = sub.height()
    if w <= eps or h <= eps:
        return []
    step = float(grid_step_factor * r)
    if step <= eps:
        return []
    x0, y0, x1, y1 = sub.x_min, sub.y_min, sub.x_max, sub.y_max
    branches: List[ScanBranch] = []
    if horizontal_strips:
        strips = _global_grid_strip_coords(y0, y1, step, phase=grid_phase)
        for j, y in enumerate(strips):
            branches.append(
                ScanBranch(
                    cell_id=cell_id,
                    strip_index=j,
                    horizontal=True,
                    a=np.array([x0, y], dtype=float),
                    b=np.array([x1, y], dtype=float),
                )
            )
    else:
        strips = _global_grid_strip_coords(x0, x1, step, phase=grid_phase)
        for j, x in enumerate(strips):
            branches.append(
                ScanBranch(
                    cell_id=cell_id,
                    strip_index=j,
                    horizontal=False,
                    a=np.array([x, y0], dtype=float),
                    b=np.array([x, y1], dtype=float),
                )
            )
    return branches


def polyline_from_scan_branches_serpentine(
    branches: Sequence[ScanBranch],
    *,
    tol: float = 1e-7,
    turn_counter: Optional[List[int]] = None,
) -> np.ndarray:
    """Boustrophedon traversal over enumerated branches (same order/connectors as `subregion_lawnmower_path`)."""
    if not branches:
        return np.zeros((0, 2), dtype=float)
    points: List[np.ndarray] = []
    for j, br in enumerate(branches):
        if j % 2 == 0:
            seg = np.array([br.a, br.b], dtype=float)
        else:
            seg = np.array([br.b, br.a], dtype=float)
        _append_sweep_segment(points, seg, tol=tol, turn_counter=turn_counter)
    return np.array(points, dtype=float)


def _append_polyline_to_chain(
    chain: List[np.ndarray],
    poly: np.ndarray,
    *,
    graph: GraphData,
    node_ids: Set[int],
    obstacles: Optional[Sequence[ObstacleRect]],
    tol: float,
    turn_counter: List[int],
) -> None:
    """Append polyline points, bridging from chain end to poly[0] when needed."""
    poly = np.asarray(poly, dtype=float)
    if poly.shape[0] == 0:
        return
    use_avoid = obstacles is not None and len(obstacles) > 0
    if not chain:
        chain.append(poly[0].copy())
        for i in range(1, poly.shape[0]):
            chain.append(poly[i].copy())
        return
    prev = chain[-1]
    # If poly[0] coincides with chain tail (e.g. segment [tail, portal]), bridge to poly[1], not poly[0],
    # or we would append portal with no orthogonal chain from tail.
    if poly.shape[0] >= 2 and _points_close(poly[0], prev, tol):
        if use_avoid:
            wpts, ex = _bridge_free_space(prev, poly[1], graph, node_ids, obstacles, tol)
        else:
            wpts, ex = _manhattan_bridge(prev, poly[1], tol=tol)
        turn_counter[0] += ex
        for q in wpts:
            if not _points_close(q, chain[-1], tol):
                chain.append(np.asarray(q, dtype=float).reshape(2))
        for i in range(1, poly.shape[0]):
            p = poly[i]
            if not _points_close(p, chain[-1], tol):
                chain.append(p.copy())
        return
    if poly.shape[0] >= 1 and _points_close(poly[0], prev, tol):
        return
    if use_avoid:
        wpts, ex = _bridge_free_space(prev, poly[0], graph, node_ids, obstacles, tol)
    else:
        wpts, ex = _manhattan_bridge(prev, poly[0], tol=tol)
    turn_counter[0] += ex
    for q in wpts:
        if not _points_close(q, chain[-1], tol):
            chain.append(np.asarray(q, dtype=float).reshape(2))
    for i in range(poly.shape[0]):
        p = poly[i]
        if not _points_close(p, chain[-1], tol):
            chain.append(p.copy())


def subgraph_paper1_alg3_faithful(
    graph: GraphData,
    partition: PartitionResult,
    sid: int,
    *,
    r: float,
    grid_step_factor: float = 2.0,
    grid_phase: Optional[float] = None,
    connect_tol: float = 1e-4,
    obstacles: Optional[Sequence[ObstacleRect]] = None,
    verify_intracell_tree: bool = False,
    region_size: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """Project-faithful baseline: restore the older Fig.4(c)/(d) STC lattice-tree output."""
    return subgraph_paper1_alg3_stc(
        graph,
        partition,
        sid,
        r=r,
        grid_step_factor=grid_step_factor,
        grid_phase=grid_phase,
        connect_tol=connect_tol,
        obstacles=obstacles,
        region_size=region_size,
    )


def subgraph_paper1_alg3_branch_merge(
    graph: GraphData,
    partition: PartitionResult,
    sid: int,
    *,
    r: float,
    grid_step_factor: float = 2.0,
    grid_phase: Optional[float] = None,
    connect_tol: float = 1e-4,
    obstacles: Optional[Sequence[ObstacleRect]] = None,
    region_size: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """Paper1 baseline with Sec. IV Algorithm 3 intracellular branch merge (see :mod:`paper_alg3_intracell_merge`)."""
    from .algorithm3_global_tree import compute_branch_tree_trajectory

    pts, turns, _ = compute_branch_tree_trajectory(
        graph,
        partition,
        sid,
        r=r,
        grid_step_factor=grid_step_factor,
        grid_phase=float(grid_phase) if grid_phase is not None else 0.0,
        connect_tol=connect_tol,
        obstacles=obstacles,
        intracell="algorithm3",
    )
    return pts, int(turns)


def subgraph_paper1_alg3_global_tree_portal(
    graph: GraphData,
    partition: PartitionResult,
    sid: int,
    *,
    r: float,
    grid_step_factor: float = 2.0,
    grid_phase: Optional[float] = None,
    connect_tol: float = 1e-4,
    obstacles: Optional[Sequence[ObstacleRect]] = None,
    verify_intracell_tree: bool = False,
    region_size: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """Branch-tree implementation based on ``F_i -> T_i -> T -> loop`` stitching."""
    from .algorithm3_global_tree import compute_branch_tree_trajectory

    pts, turns, _ = compute_branch_tree_trajectory(
        graph,
        partition,
        sid,
        r=r,
        grid_step_factor=grid_step_factor,
        grid_phase=float(grid_phase) if grid_phase is not None else 0.0,
        connect_tol=connect_tol,
        obstacles=obstacles,
    )
    return pts, int(turns)


def subgraph_paper1_alg3_stc(
    graph: GraphData,
    partition: PartitionResult,
    sid: int,
    *,
    r: float,
    grid_step_factor: float = 2.0,
    grid_phase: Optional[float] = None,
    connect_tol: float = 1e-4,
    obstacles: Optional[Sequence[ObstacleRect]] = None,
    region_size: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """Explicit STC surrogate retained as a comparison mode."""
    from .stc_endpoint_tree import build_stc_closed_trajectory_for_subgraph

    pts, _dbg = build_stc_closed_trajectory_for_subgraph(
        graph,
        partition,
        sid,
        r=r,
        grid_step_factor=grid_step_factor,
        grid_phase=grid_phase,
        connect_tol=connect_tol,
        obstacles=obstacles,
        region_size=region_size,
    )
    turns = 0
    p = np.asarray(pts, dtype=float)
    if p.shape[0] >= 3:
        for i in range(1, p.shape[0] - 1):
            a = p[i] - p[i - 1]
            b = p[i + 1] - p[i]
            if abs(float(a[0])) <= 1e-9 and abs(float(b[1])) <= 1e-9:
                turns += 1
            elif abs(float(a[1])) <= 1e-9 and abs(float(b[0])) <= 1e-9:
                turns += 1
    return pts, int(turns)


def subgraph_paper1_alg3_faithful_legacy_concat(
    graph: GraphData,
    partition: PartitionResult,
    sid: int,
    *,
    r: float,
    grid_step_factor: float = 2.0,
    grid_phase: float = 0.0,
    connect_tol: float = 1e-4,
    obstacles: Optional[Sequence[ObstacleRect]] = None,
    verify_intracell_tree: bool = False,
) -> Tuple[np.ndarray, int]:
    """Legacy: chain end to next poly start (no explicit portal decomposition)."""
    nodes_raw = partition.node_sets[sid]
    if not nodes_raw:
        return np.zeros((0, 2)), 0
    node_ids: Set[int] = set(nodes_raw)
    visit = subgraph_visit_order_mst(graph, partition, sid)
    if not visit:
        return np.zeros((0, 2)), 0

    turn_wrap: List[int] = [0]
    chain: List[np.ndarray] = []

    for nid in visit:
        if nid not in node_ids:
            continue
        sub = graph.subregions[nid]
        strat = graph.scan_strategy[nid]
        branches = build_scan_branches_for_cell(
            sub,
            nid,
            strategy=strat,
            r=r,
            grid_step_factor=grid_step_factor,
            grid_phase=grid_phase,
        )
        cell_turns: List[int] = [0]
        cell_pts = polyline_from_scan_branches_serpentine(
            branches,
            tol=1e-7,
            turn_counter=cell_turns,
        )
        if verify_intracell_tree and cell_pts.shape[0] >= 2:
            _nv, _ne, ok = intracell_polyline_tree_stats(cell_pts, tol=connect_tol)
            if not ok:
                raise RuntimeError(
                    f"intracell polyline failed tree-path check: n_v={_nv} n_e={_ne} cell={nid}"
                )
        turn_wrap[0] += int(cell_turns[0])
        if cell_pts.shape[0] == 0:
            continue
        _append_polyline_to_chain(
            chain,
            cell_pts,
            graph=graph,
            node_ids=node_ids,
            obstacles=obstacles,
            tol=connect_tol,
            turn_counter=turn_wrap,
        )

    chain = _dedupe_consecutive(chain, connect_tol)
    if len(chain) < 2:
        return np.zeros((0, 2)), int(turn_wrap[0])

    points = np.vstack(chain)
    if points.shape[0] >= 2 and np.linalg.norm(points[-1] - points[0]) > 1e-6:
        use_avoid = obstacles is not None and len(obstacles) > 0
        if use_avoid:
            bridge, extra = _bridge_free_space(
                points[-1],
                points[0],
                graph,
                node_ids,
                obstacles,
                connect_tol,
            )
        else:
            bridge, extra = _manhattan_bridge(points[-1], points[0], tol=connect_tol)
        turn_wrap[0] += extra
        for q in bridge:
            if not _points_close(q, points[-1], connect_tol):
                points = np.vstack([points, q.reshape(1, 2)])
        if np.linalg.norm(points[-1] - points[0]) > 1e-6:
            points = np.vstack([points, points[0].reshape(1, 2)])

    return points, int(turn_wrap[0])


def subgraph_paper1_alg3_unified(
    graph: GraphData,
    partition: PartitionResult,
    sid: int,
    *,
    r: float,
    grid_step_factor: float = 2.0,
    grid_phase: float = 0.0,
    connect_tol: float = 1e-4,
    obstacles: Optional[Sequence[ObstacleRect]] = None,
) -> Tuple[np.ndarray, int]:
    """Legacy: subgraph-global strip axis (area-weighted), not per-cell Eq. (3)."""
    nodes_raw = partition.node_sets[sid]
    if not nodes_raw:
        return np.zeros((0, 2)), 0
    node_ids: Set[int] = set(nodes_raw)
    visit = subgraph_visit_order_mst(graph, partition, sid)
    if not visit:
        return np.zeros((0, 2)), 0

    horizontal_strips = _union_primary_horizontal_from_graph(graph, node_ids)
    turn_wrap: List[int] = [0]
    chain: List[np.ndarray] = []

    for nid in visit:
        if nid not in node_ids:
            continue
        sub = graph.subregions[nid]
        branches = build_scan_branches_for_cell_unified_axis(
            sub,
            nid,
            horizontal_strips=horizontal_strips,
            r=r,
            grid_step_factor=grid_step_factor,
            grid_phase=grid_phase,
        )
        cell_turns: List[int] = [0]
        cell_pts = polyline_from_scan_branches_serpentine(
            branches,
            tol=1e-7,
            turn_counter=cell_turns,
        )
        turn_wrap[0] += int(cell_turns[0])
        if cell_pts.shape[0] == 0:
            continue
        _append_polyline_to_chain(
            chain,
            cell_pts,
            graph=graph,
            node_ids=node_ids,
            obstacles=obstacles,
            tol=connect_tol,
            turn_counter=turn_wrap,
        )

    chain = _dedupe_consecutive(chain, connect_tol)
    if len(chain) < 2:
        return np.zeros((0, 2)), int(turn_wrap[0])

    points = np.vstack(chain)
    if points.shape[0] >= 2 and np.linalg.norm(points[-1] - points[0]) > 1e-6:
        use_avoid = obstacles is not None and len(obstacles) > 0
        if use_avoid:
            bridge, extra = _bridge_free_space(
                points[-1],
                points[0],
                graph,
                node_ids,
                obstacles,
                connect_tol,
            )
        else:
            bridge, extra = _manhattan_bridge(points[-1], points[0], tol=connect_tol)
        turn_wrap[0] += extra
        for q in bridge:
            if not _points_close(q, points[-1], connect_tol):
                points = np.vstack([points, q.reshape(1, 2)])
        if np.linalg.norm(points[-1] - points[0]) > 1e-6:
            points = np.vstack([points, points[0].reshape(1, 2)])

    return points, int(turn_wrap[0])


def generate_trajectories_paper1_alg3(
    graph: GraphData,
    partition: PartitionResult,
    *,
    r: float,
    grid_step_factor: Optional[float] = None,
    connect_tol: float = 1e-4,
    obstacles: Optional[Sequence[ObstacleRect]] = None,
    variant: Literal[
        "faithful",
        "stc",
        "global_tree_portal",
        "unified",
        "faithful_legacy_concat",
        "branch_merge",
    ] = "faithful",
    grid_phase: Optional[float] = None,
    region_size: Optional[float] = None,
) -> List[Trajectory2D]:
    gsf = float(grid_step_factor) if grid_step_factor is not None else 2.0
    k = len(partition.node_sets)
    out: List[Trajectory2D] = []
    for sid in range(k):
        if variant == "unified":
            pts, turns = subgraph_paper1_alg3_unified(
                graph,
                partition,
                sid,
                r=r,
                grid_step_factor=gsf,
                connect_tol=connect_tol,
                obstacles=obstacles,
            )
            tv = ""
        elif variant == "faithful_legacy_concat":
            pts, turns = subgraph_paper1_alg3_faithful_legacy_concat(
                graph,
                partition,
                sid,
                r=r,
                grid_step_factor=gsf,
                connect_tol=connect_tol,
                obstacles=obstacles,
            )
            tv = "paper1_alg3_faithful_legacy_concat_v1"
        elif variant == "stc":
            pts, turns = subgraph_paper1_alg3_stc(
                graph,
                partition,
                sid,
                r=r,
                grid_step_factor=gsf,
                grid_phase=grid_phase,
                connect_tol=connect_tol,
                obstacles=obstacles,
                region_size=region_size,
            )
            tv = "paper1_alg3_stc_endpoint_tree_v1"
        elif variant == "global_tree_portal":
            pts, turns = subgraph_paper1_alg3_global_tree_portal(
                graph,
                partition,
                sid,
                r=r,
                grid_step_factor=gsf,
                grid_phase=grid_phase,
                connect_tol=connect_tol,
                obstacles=obstacles,
                region_size=region_size,
            )
            tv = "paper1_alg3_global_tree_portal_v1"
        elif variant == "branch_merge":
            pts, turns = subgraph_paper1_alg3_branch_merge(
                graph,
                partition,
                sid,
                r=r,
                grid_step_factor=gsf,
                grid_phase=grid_phase,
                connect_tol=connect_tol,
                obstacles=obstacles,
                region_size=region_size,
            )
            tv = "paper1_alg3_branch_merge_intracell_v1"
        else:
            pts, turns = subgraph_paper1_alg3_faithful(
                graph,
                partition,
                sid,
                r=r,
                grid_step_factor=gsf,
                grid_phase=grid_phase,
                connect_tol=connect_tol,
                obstacles=obstacles,
                region_size=region_size,
            )
            tv = "paper1_alg3_stc_endpoint_tree_v1"
        out.append(Trajectory2D(points=pts, turn_count_alg3=turns, traj_version=tv))
    return out
