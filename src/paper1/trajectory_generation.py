from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np

from .map_generation import ObstacleRect
from .cell_decomposition import SubregionRect
from .partitioning import PartitionResult

if TYPE_CHECKING:
    from .graph_builder import GraphData


@dataclass(frozen=True)
class Trajectory2D:
    points: np.ndarray  # (N,2), closed loop
    turn_count_alg3: int = 0
    traj_version: str = ""  # e.g. paper1_alg3_branch_tree_v1


def _points_close(a: np.ndarray, b: np.ndarray, tol: float) -> bool:
    return float(np.linalg.norm(a - b)) <= tol


def _manhattan_bridge(a: np.ndarray, b: np.ndarray, *, tol: float) -> Tuple[List[np.ndarray], int]:
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    if abs(ax - bx) <= tol and abs(ay - by) <= tol:
        return [], 0
    if abs(ax - bx) <= tol or abs(ay - by) <= tol:
        return [np.array([bx, by], dtype=float)], 0
    if abs(bx - ax) <= abs(by - ay):
        mid = np.array([bx, ay], dtype=float)
    else:
        mid = np.array([ax, by], dtype=float)
    out: List[np.ndarray] = []
    if abs(mid[0] - ax) > tol or abs(mid[1] - ay) > tol:
        out.append(mid)
    if not out:
        out.append(np.array([bx, by], dtype=float))
        return out, 1
    if abs(bx - out[-1][0]) > tol or abs(by - out[-1][1]) > tol:
        out.append(np.array([bx, by], dtype=float))
    return out, 1


def _append_sweep_segment(
    points: List[np.ndarray],
    seg: np.ndarray,
    *,
    tol: float,
    turn_counter: Optional[List[int]] = None,
) -> None:
    if not points:
        points.append(seg[0].copy())
        points.append(seg[1].copy())
        return
    prev = points[-1]
    bridge_pts, extra = _manhattan_bridge(prev, seg[0], tol=tol)
    if turn_counter is not None:
        turn_counter[0] += extra
    for q in bridge_pts:
        if not _points_close(q, points[-1], tol):
            points.append(np.asarray(q, dtype=float).reshape(2))
    if not _points_close(seg[1], points[-1], tol):
        points.append(seg[1].copy())


def _merge_1d_intervals(intervals: List[Tuple[float, float]], *, eps: float) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda t: t[0])
    out: List[List[float]] = [[float(intervals[0][0]), float(intervals[0][1])]]
    for a, b in intervals[1:]:
        a = float(a)
        b = float(b)
        if a <= out[-1][1] + eps:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(float(x), float(y)) for x, y in out]


def _dedupe_consecutive(pts: List[np.ndarray], tol: float) -> List[np.ndarray]:
    if not pts:
        return []
    result = [pts[0]]
    for p in pts[1:]:
        if not _points_close(p, result[-1], tol):
            result.append(p)
    return result


def _orth_segment_hits_obstacle(
    p0: np.ndarray,
    p1: np.ndarray,
    obstacles: Sequence[ObstacleRect],
    *,
    eps: float,
) -> bool:
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    xmin, xmax = min(x0, x1), max(x0, x1)
    ymin, ymax = min(y0, y1), max(y0, y1)
    for r in obstacles:
        if xmax < r.x_min - eps or xmin > r.x_max + eps or ymax < r.y_min - eps or ymin > r.y_max + eps:
            continue
        if abs(y0 - y1) <= eps:
            y = y0
            if y < r.y_min - eps or y > r.y_max + eps:
                continue
            if xmax >= r.x_min - eps and xmin <= r.x_max + eps:
                return True
        elif abs(x0 - x1) <= eps:
            x = x0
            if x < r.x_min - eps or x > r.x_max + eps:
                continue
            if ymax >= r.y_min - eps and ymin <= r.y_max + eps:
                return True
        else:
            return True
    return False


def _manhattan_safe_waypoints(
    a: np.ndarray,
    b: np.ndarray,
    obstacles: Sequence[ObstacleRect],
    tol: float,
) -> Optional[Tuple[List[np.ndarray], int]]:
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    if abs(ax - bx) <= tol and abs(ay - by) <= tol:
        return [], 0
    if abs(ax - bx) <= tol or abs(ay - by) <= tol:
        if _orth_segment_hits_obstacle(a, b, obstacles, eps=tol):
            return None
        return [np.array([bx, by], dtype=float)], 0

    def try_mid(mid: np.ndarray) -> Optional[Tuple[List[np.ndarray], int]]:
        segs: List[Tuple[np.ndarray, np.ndarray]] = []
        if abs(ax - float(mid[0])) > tol or abs(ay - float(mid[1])) > tol:
            segs.append((a, mid))
        if abs(float(mid[0]) - bx) > tol or abs(float(mid[1]) - by) > tol:
            segs.append((mid, b))
        if not segs:
            return [], 0
        if any(_orth_segment_hits_obstacle(p, q, obstacles, eps=tol) for p, q in segs):
            return None
        if len(segs) == 1:
            return [np.array([bx, by], dtype=float)], 0
        wpts: List[np.ndarray] = [mid.copy()]
        if abs(float(mid[0]) - bx) > tol or abs(float(mid[1]) - by) > tol:
            wpts.append(np.array([bx, by], dtype=float))
        return wpts, 1

    mid_hv = np.array([bx, ay], dtype=float)
    mid_vh = np.array([ax, by], dtype=float)
    order = (mid_hv, mid_vh) if abs(bx - ax) <= abs(by - ay) else (mid_vh, mid_hv)
    for mid in order:
        hit = try_mid(mid)
        if hit is not None:
            return hit
    return None


def _cells_containing_point(
    p: np.ndarray,
    graph: GraphData,
    node_ids: Set[int],
    eps: float,
) -> List[int]:
    x, y = float(p[0]), float(p[1])
    out: List[int] = []
    for i in sorted(node_ids):
        s = graph.subregions[i]
        if s.x_min - eps <= x <= s.x_max + eps and s.y_min - eps <= y <= s.y_max + eps:
            out.append(i)
    return out


def _portal_midpoint(A: SubregionRect, B: SubregionRect, eps: float) -> np.ndarray:
    if abs(A.x_max - B.x_min) <= eps:
        x = 0.5 * (A.x_max + B.x_min)
        y0 = max(A.y_min, B.y_min)
        y1 = min(A.y_max, B.y_max)
        return np.array([x, 0.5 * (y0 + y1)], dtype=float)
    if abs(B.x_max - A.x_min) <= eps:
        x = 0.5 * (B.x_max + A.x_min)
        y0 = max(A.y_min, B.y_min)
        y1 = min(A.y_max, B.y_max)
        return np.array([x, 0.5 * (y0 + y1)], dtype=float)
    if abs(A.y_max - B.y_min) <= eps:
        y = 0.5 * (A.y_max + B.y_min)
        x0 = max(A.x_min, B.x_min)
        x1 = min(A.x_max, B.x_max)
        return np.array([0.5 * (x0 + x1), y], dtype=float)
    if abs(B.y_max - A.y_min) <= eps:
        y = 0.5 * (B.y_max + A.y_min)
        x0 = max(A.x_min, B.x_min)
        x1 = min(A.x_max, B.x_max)
        return np.array([0.5 * (x0 + x1), y], dtype=float)
    raise ValueError("Subregions are not grid-adjacent (no shared boundary segment).")


def _bfs_subgraph_path(
    adj: List[List[int]],
    node_ids: Set[int],
    starts: List[int],
    goals: Set[int],
) -> Optional[List[int]]:
    if not starts or not goals:
        return None
    parent: dict[int, Optional[int]] = {}
    q: deque[int] = deque()
    for s in starts:
        if s in node_ids and s not in parent:
            parent[s] = None
            q.append(s)
    while q:
        u = q.popleft()
        if u in goals:
            path: List[int] = []
            cur: Optional[int] = u
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            return path
        for v in adj[u]:
            if v in node_ids and v not in parent:
                parent[v] = u
                q.append(v)
    return None


def _bridge_free_space(
    a: np.ndarray,
    b: np.ndarray,
    graph: GraphData,
    node_ids: Set[int],
    obstacles: Sequence[ObstacleRect],
    tol: float,
) -> Tuple[List[np.ndarray], int]:
    direct = _manhattan_safe_waypoints(a, b, obstacles, tol)
    if direct is not None:
        return direct
    adj = graph.adjacency_list()
    starts = _cells_containing_point(a, graph, node_ids, tol)
    goals = set(_cells_containing_point(b, graph, node_ids, tol))
    path_nodes = _bfs_subgraph_path(adj, node_ids, starts, goals)
    if path_nodes is None:
        return _manhattan_bridge(a, b, tol=tol)

    portals: List[np.ndarray] = []
    for k in range(len(path_nodes) - 1):
        portals.append(
            _portal_midpoint(
                graph.subregions[path_nodes[k]],
                graph.subregions[path_nodes[k + 1]],
                tol,
            )
        )
    bridge_pts: List[np.ndarray] = []
    turns = 0
    cur = np.asarray(a, dtype=float)
    for p in portals:
        p = np.asarray(p, dtype=float)
        seg = _manhattan_safe_waypoints(cur, p, obstacles, tol)
        if seg is None:
            w, e = _manhattan_bridge(cur, p, tol=tol)
            bridge_pts.extend(w)
            turns += e
        else:
            w, e = seg
            bridge_pts.extend(w)
            turns += e
        cur = p
    seg = _manhattan_safe_waypoints(cur, b, obstacles, tol)
    if seg is None:
        w, e = _manhattan_bridge(cur, b, tol=tol)
        bridge_pts.extend(w)
        turns += e
    else:
        w, e = seg
        bridge_pts.extend(w)
        turns += e
    return bridge_pts, turns


def _append_sweep_segment_avoid_obstacles(
    points: List[np.ndarray],
    seg: np.ndarray,
    *,
    graph: GraphData,
    node_ids: Set[int],
    obstacles: Sequence[ObstacleRect],
    tol: float,
    turn_counter: Optional[List[int]] = None,
) -> None:
    if not points:
        points.append(seg[0].copy())
        points.append(seg[1].copy())
        return
    prev = points[-1]
    bridge_pts, extra = _bridge_free_space(prev, seg[0], graph, node_ids, obstacles, tol)
    if turn_counter is not None:
        turn_counter[0] += extra
    for q in bridge_pts:
        if not _points_close(q, points[-1], tol):
            points.append(np.asarray(q, dtype=float).reshape(2))
    if not _points_close(seg[1], points[-1], tol):
        points.append(seg[1].copy())


def subgraph_visit_order(partition: PartitionResult, sid: int) -> List[int]:
    """Legacy visit order: DFS on the spanning tree stored in ``partition.tree_edges`` (BFS parent tree from partitioning)."""
    nodes_raw = partition.node_sets[sid]
    if not nodes_raw:
        return []
    nodes: Set[int] = set(nodes_raw)
    root = min(nodes)
    return _dfs_preorder_node_list(nodes, partition.tree_edges[sid], root)


def _mst_edges_induced_subgraph(graph: GraphData, node_ids: Set[int]) -> List[Tuple[int, int]]:
    """Kruskal MST on the subgraph induced by ``node_ids`` using ``graph.edge_weights`` (Paper II-B Eq. (2) ``d_ij``)."""
    ids = sorted(node_ids)
    if len(ids) <= 1:
        return []
    parent: Dict[int, int] = {i: i for i in ids}
    rank: Dict[int, int] = {i: 0 for i in ids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1
        return True

    edges: List[Tuple[float, int, int]] = []
    for k, (u, v) in enumerate(graph.edges):
        if u in node_ids and v in node_ids:
            w = float(graph.edge_weights[k])
            a, b = (u, v) if u <= v else (v, u)
            edges.append((w, a, b))
    edges.sort(key=lambda t: (t[0], t[1], t[2]))

    mst: List[Tuple[int, int]] = []
    for w, u, v in edges:
        if union(u, v):
            mst.append((u, v))
    return mst


def subgraph_visit_order_mst(graph: GraphData, partition: PartitionResult, sid: int) -> List[int]:
    """Subregion visit order: DFS preorder on the **minimum** spanning tree of the assigned subgraph.

    This matches the Paper IV narrative: the inter-region “skeleton” connects all assigned cells with minimum
    total edge length (``d_ij``) and no cycles. If Kruskal cannot connect all nodes (disconnected induced
    subgraph), falls back to ``partition.tree_edges`` from the partitioner.
    """
    nodes_raw = partition.node_sets[sid]
    if not nodes_raw:
        return []
    nodes: Set[int] = set(nodes_raw)
    mst_edges = _mst_edges_induced_subgraph(graph, nodes)
    if len(nodes) > 1 and len(mst_edges) < len(nodes) - 1:
        return subgraph_visit_order(partition, sid)
    root = min(nodes)
    return _dfs_preorder_node_list(nodes, mst_edges, root)


def _dfs_preorder_node_list(
    nodes: Set[int],
    tree_edges: List[Tuple[int, int]],
    root: int,
) -> List[int]:
    adj: dict[int, List[int]] = {n: [] for n in nodes}
    for u, v in tree_edges:
        if u in nodes and v in nodes:
            adj[u].append(v)
            adj[v].append(u)
    for n in adj:
        adj[n].sort()
    order: List[int] = []
    visited: Set[int] = set()

    def dfs(u: int) -> None:
        visited.add(u)
        order.append(u)
        for v in adj[u]:
            if v not in visited:
                dfs(v)

    dfs(root)
    for n in sorted(nodes):
        if n not in visited:
            dfs(n)
    return order


def _cell_prefers_horizontal_sweep_segments(sub: SubregionRect, scan_strategy: str) -> bool:
    """True if optimal strips are horizontal segments (varying x, fixed y) for this rectangle.

    Matches ``subregion_lawnmower_path`` layout: ``vertical`` + w>=h sweeps along x at each y;
    ``horizontal`` + w<h does the same.
    """
    w, h = sub.width(), sub.height()
    if scan_strategy == "vertical":
        return w >= h
    return w < h


def _union_primary_horizontal_from_graph(graph: GraphData, node_ids: Set[int]) -> bool:
    """Choose primary sweep axis like Paper~1 scan-direction choice: area-weighted vote over node strategies."""
    w_h = 0.0
    w_v = 0.0
    for i in node_ids:
        sub = graph.subregions[i]
        strat = graph.scan_strategy[i]
        a = sub.area()
        if _cell_prefers_horizontal_sweep_segments(sub, strat):
            w_h += a
        else:
            w_v += a
    return w_h >= w_v


def subgraph_union_serpentine(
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
    """Boustrophedon on the union of assigned rectangles at fixed world spacing ``step``.

    **Paper alignment:** Strip coordinates are a **full** world-fixed arithmetic progression
    ``phase + k * step`` over the subgraph bounding box (spacing always ``step``, typically ``2r``).
    We do **not** drop grid lines that miss the union for ``j`` indexing — that renumbered only
    non-empty rows and broke uniform spacing / alternation seen in the paper's figures.
    Empty strips are simply skipped (no segments). Primary axis follows area-weighted
    ``scan_strategy`` (per-cell optimum) instead of bbox aspect ratio alone.
    """
    nodes_raw = partition.node_sets[sid]
    if not nodes_raw:
        return np.zeros((0, 2)), 0
    node_ids: Set[int] = set(nodes_raw)
    subs = [graph.subregions[i] for i in nodes_raw]
    use_avoid = obstacles is not None and len(obstacles) > 0
    bx0 = min(s.x_min for s in subs)
    bx1 = max(s.x_max for s in subs)
    by0 = min(s.y_min for s in subs)
    by1 = max(s.y_max for s in subs)
    wbx, hbx = bx1 - bx0, by1 - by0
    if wbx <= 0 or hbx <= 0:
        return np.zeros((0, 2)), 0

    step = grid_step_factor * r
    horizontal_primary = _union_primary_horizontal_from_graph(graph, node_ids)

    turn_wrap: List[int] = [0]
    chain: List[np.ndarray] = []

    if horizontal_primary:
        y_levels = _global_grid_strip_coords(by0, by1, step, phase=grid_phase)
        for j, y in enumerate(y_levels):
            intervals: List[Tuple[float, float]] = []
            for s in subs:
                if s.y_min - connect_tol <= y <= s.y_max + connect_tol:
                    intervals.append((float(s.x_min), float(s.x_max)))
            merged = _merge_1d_intervals(intervals, eps=connect_tol)
            if not merged:
                continue
            runs = sorted(merged, key=lambda t: t[0])
            if j % 2 == 1:
                runs.reverse()
            for xa, xb in runs:
                if j % 2 == 0:
                    seg = np.array([[xa, y], [xb, y]], dtype=float)
                else:
                    seg = np.array([[xb, y], [xa, y]], dtype=float)
                if use_avoid:
                    _append_sweep_segment_avoid_obstacles(
                        chain,
                        seg,
                        graph=graph,
                        node_ids=node_ids,
                        obstacles=obstacles,
                        tol=connect_tol,
                        turn_counter=turn_wrap,
                    )
                else:
                    _append_sweep_segment(chain, seg, tol=connect_tol, turn_counter=turn_wrap)
    else:
        x_levels = _global_grid_strip_coords(bx0, bx1, step, phase=grid_phase)
        for j, x in enumerate(x_levels):
            intervals: List[Tuple[float, float]] = []
            for s in subs:
                if s.x_min - connect_tol <= x <= s.x_max + connect_tol:
                    intervals.append((float(s.y_min), float(s.y_max)))
            merged = _merge_1d_intervals(intervals, eps=connect_tol)
            if not merged:
                continue
            runs = sorted(merged, key=lambda t: t[0])
            if j % 2 == 1:
                runs.reverse()
            for ya, yb in runs:
                if j % 2 == 0:
                    seg = np.array([[x, ya], [x, yb]], dtype=float)
                else:
                    seg = np.array([[x, yb], [x, ya]], dtype=float)
                if use_avoid:
                    _append_sweep_segment_avoid_obstacles(
                        chain,
                        seg,
                        graph=graph,
                        node_ids=node_ids,
                        obstacles=obstacles,
                        tol=connect_tol,
                        turn_counter=turn_wrap,
                    )
                else:
                    _append_sweep_segment(chain, seg, tol=connect_tol, turn_counter=turn_wrap)

    chain = _dedupe_consecutive(chain, connect_tol)
    if not chain:
        return np.zeros((0, 2)), int(turn_wrap[0])

    points = np.vstack(chain)
    if points.shape[0] >= 2 and np.linalg.norm(points[-1] - points[0]) > 1e-6:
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


def generate_trajectories(
    graph: GraphData,
    partition: PartitionResult,
    *,
    r: float,
    grid_step_factor: Optional[float] = None,
    connect_tol: float = 1e-4,
    obstacles: Optional[Sequence[ObstacleRect]] = None,
    mode: Literal[
        "paper1_alg3_faithful",
        "paper1_alg3_branch_merge",
        "paper1_alg3_stc",
        "paper1_alg3_global_tree_portal",
        "paper1_alg3_faithful_legacy",
        "paper1_alg3_unified",
        "paper1_alg3",
        "union_serpentine",
    ] = "paper1_alg3_faithful",
    grid_phase: Optional[float] = None,
    region_size: Optional[float] = None,
) -> List[Trajectory2D]:
    # Back-compat: ``paper1_alg3`` == faithful paper1 baseline.
    eff = "paper1_alg3_faithful" if mode == "paper1_alg3" else mode
    gsf = float(grid_step_factor) if grid_step_factor is not None else 2.0
    if eff in ("paper1_alg3_faithful",):
        from .paper1_alg3 import generate_trajectories_paper1_alg3

        return generate_trajectories_paper1_alg3(
            graph,
            partition,
            r=r,
            grid_step_factor=gsf,
            connect_tol=connect_tol,
            obstacles=obstacles,
            variant="faithful",
            grid_phase=grid_phase,
            region_size=region_size,
        )
    if eff == "paper1_alg3_branch_merge":
        from .paper1_alg3 import generate_trajectories_paper1_alg3

        return generate_trajectories_paper1_alg3(
            graph,
            partition,
            r=r,
            grid_step_factor=gsf,
            connect_tol=connect_tol,
            obstacles=obstacles,
            variant="branch_merge",
            grid_phase=grid_phase,
            region_size=region_size,
        )
    if eff == "paper1_alg3_stc":
        from .paper1_alg3 import generate_trajectories_paper1_alg3

        return generate_trajectories_paper1_alg3(
            graph,
            partition,
            r=r,
            grid_step_factor=gsf,
            connect_tol=connect_tol,
            obstacles=obstacles,
            variant="stc",
            grid_phase=grid_phase,
            region_size=region_size,
        )
    if eff == "paper1_alg3_global_tree_portal":
        from .paper1_alg3 import generate_trajectories_paper1_alg3

        return generate_trajectories_paper1_alg3(
            graph,
            partition,
            r=r,
            grid_step_factor=gsf,
            connect_tol=connect_tol,
            obstacles=obstacles,
            variant="global_tree_portal",
            grid_phase=grid_phase,
            region_size=region_size,
        )
    if eff == "paper1_alg3_faithful_legacy":
        from .paper1_alg3 import generate_trajectories_paper1_alg3

        return generate_trajectories_paper1_alg3(
            graph,
            partition,
            r=r,
            grid_step_factor=gsf,
            connect_tol=connect_tol,
            obstacles=obstacles,
            variant="faithful_legacy_concat",
            grid_phase=grid_phase,
            region_size=region_size,
        )
    if eff == "paper1_alg3_unified":
        from .paper1_alg3 import generate_trajectories_paper1_alg3

        return generate_trajectories_paper1_alg3(
            graph,
            partition,
            r=r,
            grid_step_factor=gsf,
            connect_tol=connect_tol,
            obstacles=obstacles,
            variant="unified",
            grid_phase=grid_phase,
            region_size=region_size,
        )
    k = len(partition.node_sets)
    out: List[Trajectory2D] = []
    for sid in range(k):
        pts, turns = subgraph_union_serpentine(
            graph,
            partition,
            sid,
            r=r,
            grid_step_factor=gsf,
            grid_phase=0.0,
            connect_tol=connect_tol,
            obstacles=obstacles,
        )
        out.append(Trajectory2D(points=pts, turn_count_alg3=turns, traj_version="union_serpentine_v1"))
    return out


def subregion_lawnmower_path(
    sub: SubregionRect,
    *,
    strategy: str,
    r: float,
    grid_step_factor: float,
    grid_phase: float = 0.0,
) -> np.ndarray:
    x0, y0, x1, y1 = sub.x_min, sub.y_min, sub.x_max, sub.y_max
    w = sub.width()
    h = sub.height()
    step = grid_step_factor * r

    if w <= 0 or h <= 0:
        return np.zeros((0, 2))

    if step <= 1e-9:
        return np.array([[x0, y0], [x1, y1]], dtype=float)

    if strategy == "vertical":
        if w >= h:
            points: List[np.ndarray] = []
            for j, y in enumerate(_global_grid_strip_coords(y0, y1, step, phase=grid_phase)):
                if j % 2 == 0:
                    seg = np.array([[x0, y], [x1, y]], dtype=float)
                else:
                    seg = np.array([[x1, y], [x0, y]], dtype=float)
                _append_sweep_segment(points, seg, tol=1e-7)
            return np.array(points, dtype=float)
        else:
            points = []
            for j, x in enumerate(_global_grid_strip_coords(x0, x1, step, phase=grid_phase)):
                if j % 2 == 0:
                    seg = np.array([[x, y0], [x, y1]], dtype=float)
                else:
                    seg = np.array([[x, y1], [x, y0]], dtype=float)
                _append_sweep_segment(points, seg, tol=1e-7)
            return np.array(points, dtype=float)
    else:
        if w >= h:
            points = []
            for j, x in enumerate(_global_grid_strip_coords(x0, x1, step, phase=grid_phase)):
                if j % 2 == 0:
                    seg = np.array([[x, y0], [x, y1]], dtype=float)
                else:
                    seg = np.array([[x, y1], [x, y0]], dtype=float)
                _append_sweep_segment(points, seg, tol=1e-7)
            return np.array(points, dtype=float)
        else:
            points = []
            for j, y in enumerate(_global_grid_strip_coords(y0, y1, step, phase=grid_phase)):
                if j % 2 == 0:
                    seg = np.array([[x0, y], [x1, y]], dtype=float)
                else:
                    seg = np.array([[x1, y], [x0, y]], dtype=float)
                _append_sweep_segment(points, seg, tol=1e-7)
            return np.array(points, dtype=float)


def _global_grid_strip_coords(lo: float, hi: float, step: float, *, phase: float = 0.0, eps: float = 1e-9) -> List[float]:
    length = hi - lo
    if length <= eps:
        return []
    if step <= eps:
        return [0.5 * (lo + hi)]

    k_lo = int(np.ceil((lo - phase - eps) / step))
    k_hi = int(np.floor((hi - phase + eps) / step))
    ys: List[float] = []
    for k in range(k_lo, k_hi + 1):
        y = phase + k * step
        if y >= lo - eps and y <= hi + eps:
            ys.append(float(y))
    if not ys:
        return [0.5 * (lo + hi)]
    ys = sorted(set(ys))
    return ys
