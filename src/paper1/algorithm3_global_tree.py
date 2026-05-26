"""Paper IV / Algorithm 3 branch tree: ``F_i -> T_i -> T -> loop``.

PDF has no full pseudocode. We use:
* **Intracellular**: ``serpentine`` — boustrophedon on Eq. (3) branches; or ``algorithm3`` —
  :mod:`paper_alg3_intracell_merge` (minimum-turn connectors along the strip chain).
* **Intercell**: for transitions that **coincide with an MST edge** (parent/child in DFS preorder when
  consecutive nodes are adjacent on the MST), bridge via ``_portal_midpoint`` and orient polylines.
  Otherwise fall back to direct Manhattan / obstacle bridges (legacy ``_append_polyline_to_chain``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np

from .cell_decomposition import SubregionRect
from .graph_builder import GraphData
from .map_generation import ObstacleRect
from .partitioning import PartitionResult

from .trajectory_generation import (
    _bridge_free_space,
    _dedupe_consecutive,
    _manhattan_bridge,
    _mst_edges_induced_subgraph,
    _points_close,
    _portal_midpoint,
    subgraph_visit_order_mst,
)

IntracellularMode = Literal["serpentine", "algorithm3"]


def _intracell_polyline_from_branches(
    branches: List[object],
    *,
    intracell: IntracellularMode,
    cell_turns: List[int],
    cell: Optional[SubregionRect] = None,
    r: float = 1.0,
    grid_step_factor: float = 2.0,
) -> np.ndarray:
    from .paper_alg3_intracell_merge import polyline_from_scan_branches_algorithm3
    from .paper1_alg3 import polyline_from_scan_branches_serpentine

    if intracell == "algorithm3":
        return polyline_from_scan_branches_algorithm3(
            branches,
            tol=1e-7,
            turn_counter=cell_turns,
            cell=cell,
            r=float(r),
            grid_step_factor=float(grid_step_factor),
        )
    return polyline_from_scan_branches_serpentine(branches, tol=1e-7, turn_counter=cell_turns)


def _mst_edge_key(u: int, v: int) -> Tuple[int, int]:
    return (u, v) if u <= v else (v, u)


def _edges_from_polyline_points(points: np.ndarray, tol: float) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Axis-aligned polyline segments for Fig.4(c): one edge per consecutive vertex pair (skip degenerate)."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return []
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(pts.shape[0] - 1):
        a = pts[i]
        b = pts[i + 1]
        if not _points_close(a, b, tol):
            out.append((np.asarray(a, dtype=float).reshape(2).copy(), np.asarray(b, dtype=float).reshape(2).copy()))
    return out


def _dedupe_portal_points(portals: List[Tuple[float, float]], tol: float) -> List[Tuple[float, float]]:
    """One logical portal per shared boundary; orientation pass and bridge pass may record the same point."""
    out: List[Tuple[float, float]] = []
    for px, py in portals:
        if any(abs(px - qx) <= tol and abs(py - qy) <= tol for qx, qy in out):
            continue
        out.append((px, py))
    return out


@dataclass(frozen=True)
class Algorithm3GlobalTreeDebug:
    """Debug payload for Fig.4(b)(c)(d) style plots."""

    sid: int
    node_ids: Set[int]
    mst_edges: List[Tuple[int, int]]
    portal_points: List[np.ndarray]  # (P,2) points, one per MST edge (deduped)
    cell_branches: Dict[int, List[object]]  # ScanBranch list per cell (kept as objects to avoid import cycles)
    intracell_path_polyline: Dict[int, np.ndarray]  # cell_id -> polyline points (N,2)
    global_tree_edges_geom: List[Tuple[np.ndarray, np.ndarray]]  # list of axis-aligned segments (a,b)


def _orient_polyline_exit_near_portal(poly: np.ndarray, portal: np.ndarray, *, tol: float) -> np.ndarray:
    """Reverse so ``poly[-1]`` is closer to ``portal`` (leave cell toward shared boundary)."""
    if poly.shape[0] < 2:
        return poly
    d0 = float(np.linalg.norm(poly[0] - portal))
    d1 = float(np.linalg.norm(poly[-1] - portal))
    if d0 < d1 - tol:
        return np.flip(poly, axis=0)
    return poly


def _orient_polyline_entry_near_portal(poly: np.ndarray, portal: np.ndarray, *, tol: float) -> np.ndarray:
    """Reverse so ``poly[0]`` is closer to ``portal`` (enter cell from shared boundary)."""
    if poly.shape[0] < 2:
        return poly
    d0 = float(np.linalg.norm(poly[0] - portal))
    d1 = float(np.linalg.norm(poly[-1] - portal))
    if d1 < d0 - tol:
        return np.flip(poly, axis=0)
    return poly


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


def _bridge_append(
    chain: List[np.ndarray],
    a: np.ndarray,
    b: np.ndarray,
    *,
    graph: GraphData,
    node_ids: Set[int],
    obstacles: Optional[Sequence[ObstacleRect]],
    tol: float,
    turn_counter: List[int],
) -> None:
    seg = np.array([a, b], dtype=float)
    _append_polyline_to_chain(chain, seg, graph=graph, node_ids=node_ids, obstacles=obstacles, tol=tol, turn_counter=turn_counter)


def _bridge_waypoints(
    a: np.ndarray,
    b: np.ndarray,
    *,
    graph: GraphData,
    node_ids: Set[int],
    obstacles: Optional[Sequence[ObstacleRect]],
    tol: float,
) -> Tuple[List[np.ndarray], int]:
    """Return axis-aligned waypoints to reach b from a (excluding a, including b)."""
    use_avoid = obstacles is not None and len(obstacles) > 0
    if use_avoid:
        return _bridge_free_space(a, b, graph, node_ids, obstacles, tol)
    return _manhattan_bridge(a, b, tol=tol)


def _append_bridge_and_record(
    chain: List[np.ndarray],
    a: np.ndarray,
    b: np.ndarray,
    *,
    graph: GraphData,
    node_ids: Set[int],
    obstacles: Optional[Sequence[ObstacleRect]],
    tol: float,
    turn_counter: List[int],
    edges_out: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
) -> None:
    """Append bridge a->b, recording each axis-aligned segment into edges_out."""
    wpts, ex = _bridge_waypoints(a, b, graph=graph, node_ids=node_ids, obstacles=obstacles, tol=tol)
    turn_counter[0] += ex
    prev = np.asarray(a, dtype=float).reshape(2)
    for q in wpts:
        q = np.asarray(q, dtype=float).reshape(2)
        if edges_out is not None and not _points_close(prev, q, tol):
            edges_out.append((prev.copy(), q.copy()))
        if not chain:
            chain.append(prev.copy())
        if not _points_close(q, chain[-1], tol):
            chain.append(q.copy())
        prev = q


def compute_global_tree_portal_trajectory(
    graph: GraphData,
    partition: PartitionResult,
    sid: int,
    *,
    r: float,
    grid_step_factor: float = 2.0,
    grid_phase: float = 0.0,
    connect_tol: float = 1e-4,
    obstacles: Optional[Sequence[ObstacleRect]] = None,
    intracell: IntracellularMode = "serpentine",
) -> Tuple[np.ndarray, int, List[Tuple[float, float]]]:
    """Construct the paper1 branch-tree trajectory as a closed polyline."""
    from .paper1_alg3 import build_scan_branches_for_cell

    nodes_raw = partition.node_sets[sid]
    if not nodes_raw:
        return np.zeros((0, 2)), 0, []
    node_ids: Set[int] = set(nodes_raw)
    visit = subgraph_visit_order_mst(graph, partition, sid)
    if not visit:
        return np.zeros((0, 2)), 0, []

    mst_edges = _mst_edges_induced_subgraph(graph, node_ids)
    mst_set = {_mst_edge_key(u, v) for u, v in mst_edges}

    turn_wrap: List[int] = [0]
    chain: List[np.ndarray] = []
    portal_points: List[Tuple[float, float]] = []

    for i, nid in enumerate(visit):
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
        cell_pts = _intracell_polyline_from_branches(
            branches,
            intracell=intracell,
            cell_turns=cell_turns,
            cell=sub,
            r=r,
            grid_step_factor=grid_step_factor,
        )
        turn_wrap[0] += int(cell_turns[0])
        if cell_pts.shape[0] == 0:
            continue

        poly = np.asarray(cell_pts, dtype=float)

        if i == 0:
            if len(visit) > 1 and _mst_edge_key(visit[0], visit[1]) in mst_set:
                try:
                    portal_next = _portal_midpoint(
                        graph.subregions[visit[0]],
                        graph.subregions[visit[1]],
                        connect_tol,
                    )
                    portal_points.append((float(portal_next[0]), float(portal_next[1])))
                    poly = _orient_polyline_exit_near_portal(poly, portal_next, tol=connect_tol)
                except ValueError:
                    pass
            for j in range(poly.shape[0]):
                chain.append(poly[j].copy())
            continue

        prev_id = visit[i - 1]
        if _mst_edge_key(prev_id, nid) in mst_set:
            try:
                portal = _portal_midpoint(
                    graph.subregions[prev_id],
                    graph.subregions[nid],
                    connect_tol,
                )
                portal_points.append((float(portal[0]), float(portal[1])))
                poly = _orient_polyline_entry_near_portal(poly, portal, tol=connect_tol)
                if chain:
                    _bridge_append(
                        chain,
                        chain[-1],
                        portal,
                        graph=graph,
                        node_ids=node_ids,
                        obstacles=obstacles,
                        tol=connect_tol,
                        turn_counter=turn_wrap,
                    )
                    _bridge_append(
                        chain,
                        chain[-1],
                        poly[0],
                        graph=graph,
                        node_ids=node_ids,
                        obstacles=obstacles,
                        tol=connect_tol,
                        turn_counter=turn_wrap,
                    )
                for j in range(poly.shape[0]):
                    p = poly[j]
                    if not _points_close(p, chain[-1], connect_tol):
                        chain.append(p.copy())
            except ValueError:
                _append_polyline_to_chain(
                    chain,
                    poly,
                    graph=graph,
                    node_ids=node_ids,
                    obstacles=obstacles,
                    tol=connect_tol,
                    turn_counter=turn_wrap,
                )
        else:
            _append_polyline_to_chain(
                chain,
                poly,
                graph=graph,
                node_ids=node_ids,
                obstacles=obstacles,
                tol=connect_tol,
                turn_counter=turn_wrap,
            )

    chain = _dedupe_consecutive(chain, connect_tol)
    if len(chain) < 2:
        return np.zeros((0, 2)), int(turn_wrap[0]), _dedupe_portal_points(portal_points, connect_tol)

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

    return points, int(turn_wrap[0]), _dedupe_portal_points(portal_points, connect_tol)


def compute_global_tree_portal_trajectory_debug(
    graph: GraphData,
    partition: PartitionResult,
    sid: int,
    *,
    r: float,
    grid_step_factor: float = 2.0,
    grid_phase: float = 0.0,
    connect_tol: float = 1e-4,
    obstacles: Optional[Sequence[ObstacleRect]] = None,
    intracell: IntracellularMode = "serpentine",
) -> Tuple[np.ndarray, int, List[Tuple[float, float]], Algorithm3GlobalTreeDebug]:
    """Like :func:`compute_global_tree_portal_trajectory`, plus Fig.4 debug geometry."""
    from .paper1_alg3 import build_scan_branches_for_cell

    nodes_raw = partition.node_sets[sid]
    if not nodes_raw:
        empty_dbg = Algorithm3GlobalTreeDebug(
            sid=sid,
            node_ids=set(),
            mst_edges=[],
            portal_points=[],
            cell_branches={},
            intracell_path_polyline={},
            global_tree_edges_geom=[],
        )
        return np.zeros((0, 2)), 0, [], empty_dbg
    node_ids: Set[int] = set(nodes_raw)
    visit = subgraph_visit_order_mst(graph, partition, sid)
    if not visit:
        empty_dbg = Algorithm3GlobalTreeDebug(
            sid=sid,
            node_ids=node_ids,
            mst_edges=[],
            portal_points=[],
            cell_branches={},
            intracell_path_polyline={},
            global_tree_edges_geom=[],
        )
        return np.zeros((0, 2)), 0, [], empty_dbg

    mst_edges = _mst_edges_induced_subgraph(graph, node_ids)
    mst_set = {_mst_edge_key(u, v) for u, v in mst_edges}

    turn_wrap: List[int] = [0]
    chain: List[np.ndarray] = []
    portal_points: List[Tuple[float, float]] = []

    cell_branches_dbg: Dict[int, List[object]] = {}
    intracell_poly_dbg: Dict[int, np.ndarray] = {}
    tree_edges_geom: List[Tuple[np.ndarray, np.ndarray]] = []

    for i, nid in enumerate(visit):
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
        cell_branches_dbg[int(nid)] = list(branches)
        cell_turns: List[int] = [0]
        cell_pts = _intracell_polyline_from_branches(
            branches,
            intracell=intracell,
            cell_turns=cell_turns,
            cell=sub,
            r=r,
            grid_step_factor=grid_step_factor,
        )
        turn_wrap[0] += int(cell_turns[0])
        if cell_pts.shape[0] == 0:
            continue

        poly = np.asarray(cell_pts, dtype=float)
        intracell_poly_dbg[int(nid)] = poly.copy()

        if i == 0:
            if len(visit) > 1 and _mst_edge_key(visit[0], visit[1]) in mst_set:
                try:
                    portal_next = _portal_midpoint(
                        graph.subregions[visit[0]],
                        graph.subregions[visit[1]],
                        connect_tol,
                    )
                    portal_points.append((float(portal_next[0]), float(portal_next[1])))
                    poly = _orient_polyline_exit_near_portal(poly, portal_next, tol=connect_tol)
                except ValueError:
                    pass
            for j in range(poly.shape[0]):
                chain.append(poly[j].copy())
            continue

        prev_id = visit[i - 1]
        if _mst_edge_key(prev_id, nid) in mst_set:
            try:
                portal = _portal_midpoint(
                    graph.subregions[prev_id],
                    graph.subregions[nid],
                    connect_tol,
                )
                portal_points.append((float(portal[0]), float(portal[1])))
                poly = _orient_polyline_entry_near_portal(poly, portal, tol=connect_tol)
                if chain:
                    _append_bridge_and_record(
                        chain,
                        chain[-1],
                        portal,
                        graph=graph,
                        node_ids=node_ids,
                        obstacles=obstacles,
                        tol=connect_tol,
                        turn_counter=turn_wrap,
                        edges_out=None,
                    )
                    _append_bridge_and_record(
                        chain,
                        chain[-1],
                        poly[0],
                        graph=graph,
                        node_ids=node_ids,
                        obstacles=obstacles,
                        tol=connect_tol,
                        turn_counter=turn_wrap,
                        edges_out=None,
                    )
                for j in range(poly.shape[0]):
                    p = poly[j]
                    if not _points_close(p, chain[-1], connect_tol):
                        chain.append(p.copy())
            except ValueError:
                _append_polyline_to_chain(
                    chain,
                    poly,
                    graph=graph,
                    node_ids=node_ids,
                    obstacles=obstacles,
                    tol=connect_tol,
                    turn_counter=turn_wrap,
                )
        else:
            _append_polyline_to_chain(
                chain,
                poly,
                graph=graph,
                node_ids=node_ids,
                obstacles=obstacles,
                tol=connect_tol,
                turn_counter=turn_wrap,
            )

    chain = _dedupe_consecutive(chain, connect_tol)
    portal_dedup = _dedupe_portal_points(portal_points, connect_tol)
    portal_np = [np.array([x, y], dtype=float) for x, y in portal_dedup]

    if len(chain) < 2:
        dbg = Algorithm3GlobalTreeDebug(
            sid=sid,
            node_ids=node_ids,
            mst_edges=mst_edges,
            portal_points=portal_np,
            cell_branches=cell_branches_dbg,
            intracell_path_polyline=intracell_poly_dbg,
            global_tree_edges_geom=tree_edges_geom,
        )
        return np.zeros((0, 2)), int(turn_wrap[0]), portal_dedup, dbg

    points = np.vstack(chain)
    if points.shape[0] >= 2 and np.linalg.norm(points[-1] - points[0]) > 1e-6:
        # Close the loop with the same bridge logic.
        _append_bridge_and_record(
            chain,
            chain[-1],
            chain[0],
            graph=graph,
            node_ids=node_ids,
            obstacles=obstacles,
            tol=connect_tol,
            turn_counter=turn_wrap,
            edges_out=None,
        )
        chain = _dedupe_consecutive(chain, connect_tol)
        points = np.vstack(chain)
        if np.linalg.norm(points[-1] - points[0]) > 1e-6:
            points = np.vstack([points, points[0].reshape(1, 2)])

    # Fig.4(c): blue edges must match the actual closed trajectory (includes all bridge segments).
    tree_edges_geom = _edges_from_polyline_points(points, connect_tol)

    dbg = Algorithm3GlobalTreeDebug(
        sid=sid,
        node_ids=node_ids,
        mst_edges=mst_edges,
        portal_points=portal_np,
        cell_branches=cell_branches_dbg,
        intracell_path_polyline=intracell_poly_dbg,
        global_tree_edges_geom=tree_edges_geom,
    )
    return points, int(turn_wrap[0]), portal_dedup, dbg


def compute_branch_tree_trajectory(
    graph: GraphData,
    partition: PartitionResult,
    sid: int,
    *,
    r: float,
    grid_step_factor: float = 2.0,
    grid_phase: float = 0.0,
    connect_tol: float = 1e-4,
    obstacles: Optional[Sequence[ObstacleRect]] = None,
    intracell: IntracellularMode = "serpentine",
) -> Tuple[np.ndarray, int, List[Tuple[float, float]]]:
    """Public alias for the paper1 branch-tree baseline."""
    return compute_global_tree_portal_trajectory(
        graph,
        partition,
        sid,
        r=r,
        grid_step_factor=grid_step_factor,
        grid_phase=grid_phase,
        connect_tol=connect_tol,
        obstacles=obstacles,
        intracell=intracell,
    )


def compute_branch_tree_trajectory_debug(
    graph: GraphData,
    partition: PartitionResult,
    sid: int,
    *,
    r: float,
    grid_step_factor: float = 2.0,
    grid_phase: float = 0.0,
    connect_tol: float = 1e-4,
    obstacles: Optional[Sequence[ObstacleRect]] = None,
    intracell: IntracellularMode = "serpentine",
) -> Tuple[np.ndarray, int, List[Tuple[float, float]], Algorithm3GlobalTreeDebug]:
    """Debug alias for the paper1 branch-tree baseline."""
    return compute_global_tree_portal_trajectory_debug(
        graph,
        partition,
        sid,
        r=r,
        grid_step_factor=grid_step_factor,
        grid_phase=grid_phase,
        connect_tol=connect_tol,
        obstacles=obstacles,
        intracell=intracell,
    )
