"""Paper 1 Sec. IV / Fig.4(c)(d): Spanning Tree Coverage (STC) on an axis-aligned lattice.

**Fig.4(c) — coverage spanning tree.** The workspace is discretized into *macro* coverage cells of
side ``D = grid_step_factor * r`` (default ``2r``). Lattice points at cell centers are vertices;
4-neighbor adjacency inside the subgraph union yields edges. A spanning tree ``T`` (Kruskal on unit
grid tree, plus bridges from partition MST) is the STC *skeleton*.

**Fig.4(d) — STC closure.** Fine grid of pitch ``D/2`` (``step/2``) fills each macro cell; a
**right-hand wall-following** tour with passages only along spanning-tree edges between macro
cells is implemented in :func:`_stc_fine_wall_follow_path` (Gabriely–Rimon style). If that tour
cannot be closed, the code falls back to the doubled-tree DFS Euler walk in
:func:`stc_boundary_walk_from_tree` (CPP on ``T`` at macro centers).

This module implements that lattice STC variant used for faithful Fig.4(d) / Alg.3 trajectories.
Some paper prose describes merging *scan-branch endpoints* into a tree; here the skeleton is the
STC cell-center graph (same STC principle: tree + doubled-edge Euler closure).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .cell_decomposition import SubregionRect
from .graph_builder import GraphData
from .map_generation import ObstacleRect
from .paper1_alg3 import ScanBranch, build_scan_branches_for_cell
from .partitioning import PartitionResult
from .trajectory_generation import _mst_edges_induced_subgraph, _portal_midpoint


@dataclass(frozen=True)
class EndpointTreeDebug:
    sid: int
    node_ids: Set[int]
    cell_branches: Dict[int, List[ScanBranch]]
    # (V,2): STC cell centers; each cell is axis-aligned with side length step = grid_step_factor*r (see build_endpoint_tree_T).
    vertices: np.ndarray
    edges: List[Tuple[int, int]]  # tree edges over vertices
    edges_geom: List[Tuple[np.ndarray, np.ndarray]]  # geometric segments
    mst_edges_cells: List[Tuple[int, int]]
    portal_points: List[np.ndarray]
    stc_path: np.ndarray  # closed loop
    grid_phase_used: float = 0.0  # resolved phase (``grid_phase`` arg or auto-picked)
    # Macro STC lattice pitch multiplier: side = ``macro_grid_step_factor * r`` (paper default 2).
    macro_grid_step_factor: float = 2.0


def _grid_key(p: np.ndarray, *, step: float, origin: float) -> Tuple[int, int]:
    x = float(p[0])
    y = float(p[1])
    return (int(np.round((x - origin) / step)), int(np.round((y - origin) / step)))


def _grid_point(k: Tuple[int, int], *, step: float, origin: float) -> np.ndarray:
    return np.array([origin + k[0] * step, origin + k[1] * step], dtype=float)


def _cell_overlaps_rect(x0: float, x1: float, y0: float, y1: float, s: SubregionRect, eps: float) -> bool:
    return not (
        x1 <= s.x_min - eps
        or x0 >= s.x_max + eps
        or y1 <= s.y_min - eps
        or y0 >= s.y_max + eps
    )


def _square_hits_obstacles(x0: float, x1: float, y0: float, y1: float, obstacles: Optional[Sequence[ObstacleRect]]) -> bool:
    if not obstacles:
        return False
    for o in obstacles:
        if not (x1 <= o.x_min or x0 >= o.x_max or y1 <= o.y_min or y0 >= o.y_max):
            return True
    return False


def _point_in_sub_closed(p: np.ndarray, s: SubregionRect, eps: float) -> bool:
    x, y = float(p[0]), float(p[1])
    return bool(
        (s.x_min - eps <= x <= s.x_max + eps) and (s.y_min - eps <= y <= s.y_max + eps),
    )


def _point_inside_obstacles(p: np.ndarray, obstacles: Optional[Sequence[ObstacleRect]], eps: float) -> bool:
    if not obstacles:
        return False
    x, y = float(p[0]), float(p[1])
    for o in obstacles:
        if (o.x_min - eps <= x <= o.x_max + eps) and (o.y_min - eps <= y <= o.y_max + eps):
            return True
    return False


def _union_bbox_subregion(node_ids: Set[int], graph: GraphData) -> SubregionRect:
    xs0 = [graph.subregions[n].x_min for n in node_ids]
    ys0 = [graph.subregions[n].y_min for n in node_ids]
    xs1 = [graph.subregions[n].x_max for n in node_ids]
    ys1 = [graph.subregions[n].y_max for n in node_ids]
    return SubregionRect(min(xs0), min(ys0), max(xs1), max(ys1))


def _min_home_cell_fully_inside(
    center: np.ndarray,
    node_ids: Set[int],
    graph: GraphData,
    half: float,
) -> int:
    x, y = float(center[0]), float(center[1])
    x0, x1 = x - half, x + half
    y0, y1 = y - half, y + half
    best: Optional[int] = None
    for nid in sorted(node_ids):
        s = graph.subregions[nid]
        if s.x_min - 1e-9 <= x0 and x1 <= s.x_max + 1e-9 and s.y_min - 1e-9 <= y0 and y1 <= s.y_max + 1e-9:
            if best is None or nid < best:
                best = int(nid)
    assert best is not None
    return best


def _coverage_square_inside_map(p: np.ndarray, L: float, half: float, eps: float) -> bool:
    """True iff the axis-aligned square of side 2*half centered at ``p`` lies in ``[0,L]×[0,L]``."""
    x, y = float(p[0]), float(p[1])
    return bool(
        (half - eps <= x <= L - half + eps) and (half - eps <= y <= L - half + eps),
    )


def _phase_score_sample_points(
    graph: GraphData,
    node_ids: Set[int],
    eps: float,
    *,
    L_map: Optional[float],
    rng: np.random.Generator,
    n: int = 640,
) -> Tuple[np.ndarray, np.ndarray]:
    """Shared sample points in subgraph bbox (for fair phase comparison); returns (pts, in_any_sub)."""
    x_min = min(graph.subregions[n].x_min for n in node_ids)
    y_min = min(graph.subregions[n].y_min for n in node_ids)
    x_max = max(graph.subregions[n].x_max for n in node_ids)
    y_max = max(graph.subregions[n].y_max for n in node_ids)
    if L_map is not None:
        Lm = float(L_map)
        x_min = max(0.0, float(x_min))
        y_min = max(0.0, float(y_min))
        x_max = min(Lm, float(x_max))
        y_max = min(Lm, float(y_max))
    if x_max <= x_min + eps or y_max <= y_min + eps:
        return np.zeros((0, 2), dtype=float), np.zeros(0, dtype=bool)
    pts = np.stack(
        [rng.uniform(x_min, x_max, size=n), rng.uniform(y_min, y_max, size=n)],
        axis=1,
    )
    in_any_sub = np.zeros(n, dtype=bool)
    for nid in node_ids:
        s = graph.subregions[nid]
        in_any_sub |= (
            (pts[:, 0] >= s.x_min - eps)
            & (pts[:, 0] <= s.x_max + eps)
            & (pts[:, 1] >= s.y_min - eps)
            & (pts[:, 1] <= s.y_max + eps)
        )
    return pts, in_any_sub


def _coverage_fraction_given_samples(
    vertices_list: List[np.ndarray],
    half: float,
    eps: float,
    pts: np.ndarray,
    in_any_sub: np.ndarray,
) -> float:
    if pts.shape[0] == 0 or not vertices_list:
        return 0.0
    n_sub = int(np.count_nonzero(in_any_sub))
    if n_sub == 0:
        return 0.0
    vx = np.array([float(v[0]) for v in vertices_list])
    vy = np.array([float(v[1]) for v in vertices_list])
    dx = np.abs(pts[:, None, 0] - vx[None, :])
    dy = np.abs(pts[:, None, 1] - vy[None, :])
    in_cell = np.any((dx <= half + eps) & (dy <= half + eps), axis=1)
    return float(np.count_nonzero(in_any_sub & in_cell)) / float(n_sub)


def _bridge_waypoint_ok(
    p: np.ndarray,
    *,
    union_bbox: SubregionRect,
    obstacles: Optional[Sequence[ObstacleRect]],
    half: float,
    eps: float,
    region_size: Optional[float] = None,
) -> bool:
    x, y = float(p[0]), float(p[1])
    x0, x1 = x - half, x + half
    y0, y1 = y - half, y + half
    if _square_hits_obstacles(x0, x1, y0, y1, obstacles):
        return False
    if not _cell_overlaps_rect(x0, x1, y0, y1, union_bbox, eps):
        return False
    if region_size is not None:
        L = float(region_size)
        if not _coverage_square_inside_map(p, L, half, eps):
            return False
    return True


def _manhattan_key_path(ka: Tuple[int, int], kb: Tuple[int, int], *, horizontal_first: bool) -> List[Tuple[int, int]]:
    x0, y0 = ka
    x1, y1 = kb
    out: List[Tuple[int, int]] = []
    x, y = x0, y0
    out.append((x, y))
    if horizontal_first:
        while x != x1:
            x += 1 if x1 > x else -1
            out.append((x, y))
        while y != y1:
            y += 1 if y1 > y else -1
            out.append((x, y))
    else:
        while y != y1:
            y += 1 if y1 > y else -1
            out.append((x, y))
        while x != x1:
            x += 1 if x1 > x else -1
            out.append((x, y))
    return out


def _vertex_indices_overlapping_cell(
    graph: GraphData,
    cu: int,
    vertices_np: np.ndarray,
    *,
    half: float,
    eps: float,
) -> List[int]:
    s = graph.subregions[cu]
    idxs: List[int] = []
    for i in range(vertices_np.shape[0]):
        p = vertices_np[i]
        x0, x1 = float(p[0]) - half, float(p[0]) + half
        y0, y1 = float(p[1]) - half, float(p[1]) + half
        if _cell_overlaps_rect(x0, x1, y0, y1, s, eps):
            idxs.append(i)
    return idxs


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))
        self.r = [0] * n

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.r[ra] < self.r[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]:
            self.r[ra] += 1
        return True


def _kruskal_unit_grid_tree(
    key_to_vid: Dict[Tuple[int, int], int],
    vertices_np: np.ndarray,
) -> Tuple[List[Tuple[int, int]], List[Tuple[np.ndarray, np.ndarray]]]:
    n = int(vertices_np.shape[0])
    if n <= 1:
        return [], []
    edges_set: Set[Tuple[int, int]] = set()
    for k, u in key_to_vid.items():
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nk = (k[0] + dx, k[1] + dy)
            v = key_to_vid.get(nk)
            if v is None:
                continue
            a, b = (u, v) if u < v else (v, u)
            edges_set.add((a, b))
    edges_sorted = sorted(edges_set, key=lambda t: (t[0], t[1]))
    uf = _UnionFind(n)
    tree_edges: List[Tuple[int, int]] = []
    edges_geom: List[Tuple[np.ndarray, np.ndarray]] = []
    for a, b in edges_sorted:
        if uf.union(a, b):
            tree_edges.append((a, b))
            edges_geom.append((vertices_np[a].copy(), vertices_np[b].copy()))
            if len(tree_edges) == n - 1:
                break
    return tree_edges, edges_geom


def _components_4neigh(key_to_vid: Dict[Tuple[int, int], int], n: int) -> Tuple[List[int], int]:
    adj: List[List[int]] = [[] for _ in range(n)]
    for k, u in key_to_vid.items():
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            v = key_to_vid.get((k[0] + dx, k[1] + dy))
            if v is not None and v != u:
                adj[u].append(v)
    comp = [-1] * n
    cid = 0
    for i in range(n):
        if comp[i] >= 0:
            continue
        stack = [i]
        comp[i] = cid
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if comp[v] < 0:
                    comp[v] = cid
                    stack.append(v)
        cid += 1
    return comp, cid


def _collect_cell_branches(
    graph: GraphData,
    node_ids: Set[int],
    *,
    r: float,
    grid_step_factor: float,
    grid_phase: float,
) -> Dict[int, List[ScanBranch]]:
    out: Dict[int, List[ScanBranch]] = {}
    for nid in sorted(node_ids):
        sub = graph.subregions[nid]
        strat = graph.scan_strategy[nid]
        out[int(nid)] = build_scan_branches_for_cell(
            sub,
            nid,
            strategy=strat,
            r=r,
            grid_step_factor=grid_step_factor,
            grid_phase=grid_phase,
        )
    return out


def _build_initial_stc_lattice(
    *,
    graph: GraphData,
    node_ids: Set[int],
    step: float,
    grid_phase: float,
    connect_tol: float,
    obstacles: Optional[Sequence[ObstacleRect]],
    region_size: Optional[float] = None,
) -> Tuple[Dict[Tuple[int, int], int], List[np.ndarray], List[Tuple[int, int]]]:
    """First two passes of STC vertex placement: full cells inside one subregion, then thin-strip centers.

    If ``region_size`` is ``L``, drop any center whose ``step×step`` cell is not fully inside ``[0,L]²``.
    """
    x_min = min(graph.subregions[n].x_min for n in node_ids)
    y_min = min(graph.subregions[n].y_min for n in node_ids)
    x_max = max(graph.subregions[n].x_max for n in node_ids)
    y_max = max(graph.subregions[n].y_max for n in node_ids)

    half = 0.5 * step
    origin = 0.5 * step + float(grid_phase)

    def center_cell_fully_inside_subregion(center: np.ndarray) -> bool:
        x0, x1 = float(center[0]) - half, float(center[0]) + half
        y0, y1 = float(center[1]) - half, float(center[1]) + half
        for nid in node_ids:
            s = graph.subregions[nid]
            if s.x_min - 1e-9 <= x0 and x1 <= s.x_max + 1e-9 and s.y_min - 1e-9 <= y0 and y1 <= s.y_max + 1e-9:
                return True
        return False

    def center_cell_hits_obstacle(center: np.ndarray) -> bool:
        if not obstacles:
            return False
        x0, x1 = float(center[0]) - half, float(center[0]) + half
        y0, y1 = float(center[1]) - half, float(center[1]) + half
        for o in obstacles:
            if not (x1 <= o.x_min or x0 >= o.x_max or y1 <= o.y_min or y0 >= o.y_max):
                return True
        return False

    kx0 = int(np.floor((x_min - origin) / step)) - 1
    ky0 = int(np.floor((y_min - origin) / step)) - 1
    kx1 = int(np.ceil((x_max - origin) / step)) + 1
    ky1 = int(np.ceil((y_max - origin) / step)) + 1

    key_to_vid: Dict[Tuple[int, int], int] = {}
    vertices_list: List[np.ndarray] = []
    keys_by_vid: List[Tuple[int, int]] = []
    for kx in range(kx0, kx1 + 1):
        for ky in range(ky0, ky1 + 1):
            p = _grid_point((kx, ky), step=step, origin=origin)
            if not center_cell_fully_inside_subregion(p):
                continue
            if center_cell_hits_obstacle(p):
                continue
            if region_size is not None and not _coverage_square_inside_map(p, float(region_size), half, connect_tol):
                continue
            _ = _min_home_cell_fully_inside(p, node_ids, graph, half)
            key_to_vid[(kx, ky)] = len(vertices_list)
            vertices_list.append(p.copy())
            keys_by_vid.append((kx, ky))

    for nid in sorted(node_ids):
        sub = graph.subregions[nid]
        sx0, sy0, sx1, sy1 = sub.x_min, sub.y_min, sub.x_max, sub.y_max
        skx0 = int(np.floor((sx0 - origin) / step)) - 1
        sky0 = int(np.floor((sy0 - origin) / step)) - 1
        skx1 = int(np.ceil((sx1 - origin) / step)) + 1
        sky1 = int(np.ceil((sy1 - origin) / step)) + 1
        for kx in range(skx0, skx1 + 1):
            for ky in range(sky0, sky1 + 1):
                kk = (kx, ky)
                if kk in key_to_vid:
                    continue
                p = _grid_point(kk, step=step, origin=origin)
                if not _point_in_sub_closed(p, sub, connect_tol):
                    continue
                x0, x1 = float(p[0]) - half, float(p[0]) + half
                y0, y1 = float(p[1]) - half, float(p[1]) + half
                # Thin-strip补点也必须保证对应覆盖格不与障碍重叠。仅检查中心点会把
                # “中心在障碍外，但 r×r / step×step 覆盖格压进障碍边界”的点重新放回树里。
                if _square_hits_obstacles(x0, x1, y0, y1, obstacles):
                    continue
                if region_size is not None and not _coverage_square_inside_map(p, float(region_size), half, connect_tol):
                    continue
                key_to_vid[kk] = len(vertices_list)
                vertices_list.append(p.copy())
                keys_by_vid.append(kk)

    return key_to_vid, vertices_list, keys_by_vid


def pick_grid_phase_for_subgraph(
    graph: GraphData,
    partition: PartitionResult,
    sid: int,
    *,
    r: float,
    grid_step_factor: float = 2.0,
    connect_tol: float = 1e-4,
    obstacles: Optional[Sequence[ObstacleRect]] = None,
    num_candidates: int = 32,
    region_size: Optional[float] = None,
) -> float:
    """Choose ``grid_phase`` in ``[0, step)`` maximizing initial lattice vertex count (full cells + thin strips).

    On equal counts, prefer phases that cover more of the subgraph's union (Monte Carlo), then smaller ``phi``.
    """
    node_ids: Set[int] = set(partition.node_sets[sid]) if partition.node_sets[sid] else set()
    if not node_ids:
        return 0.0
    step = float(grid_step_factor * r)
    if step <= 0.0:
        return 0.0
    half = 0.5 * step
    n_c = max(1, int(num_candidates))
    best_phi = 0.0
    best_count = -1
    best_score = -1.0
    rng = np.random.default_rng(0)
    score_pts, score_in_sub = _phase_score_sample_points(
        graph, node_ids, connect_tol, L_map=region_size, rng=rng
    )
    for i in range(n_c):
        phi = (float(i) / float(n_c)) * step
        _, vertices_list, _ = _build_initial_stc_lattice(
            graph=graph,
            node_ids=node_ids,
            step=step,
            grid_phase=phi,
            connect_tol=connect_tol,
            obstacles=obstacles,
            region_size=region_size,
        )
        c = len(vertices_list)
        score = 0.0
        if c > 0:
            score = _coverage_fraction_given_samples(
                vertices_list, half, connect_tol, score_pts, score_in_sub
            )
        if c > best_count:
            best_count = c
            best_score = score
            best_phi = phi
        elif c == best_count:
            if score > best_score + 1e-9:
                best_score = score
                best_phi = phi
            elif abs(score - best_score) <= 1e-9 and phi < best_phi:
                best_phi = phi
    return best_phi


def build_endpoint_tree_T(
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
) -> Tuple[EndpointTreeDebug, np.ndarray]:
    """Fig.4(c): STC *skeleton* — spanning tree ``T`` on macro coverage cells.

    Macro cell side ``D = step = grid_step_factor * r`` (default ``2r``). Vertices are cell centers
    on a 4-neighbor grid inside the subgraph union; ``T`` is built (Kruskal + MST portal bridges).
    This is the tree used by :func:`stc_boundary_walk_from_tree` for Fig.4(d).

    Returned ``vertices`` are cell centers; each STC cell is axis-aligned with side length ``step``.
    If ``region_size`` is ``L``, every such cell lies fully inside ``[0,L]×[0,L]`` (map boundary inset).

    If ``grid_phase`` is ``None``, picks a phase in ``[0, step)`` that maximizes the initial
    lattice vertex count (before MST bridges), then uses that phase for branches and boundary walk.
    """
    node_ids: Set[int] = set(partition.node_sets[sid]) if partition.node_sets[sid] else set()
    step = float(grid_step_factor * r)

    if not node_ids:
        dbg = EndpointTreeDebug(
            sid=sid,
            node_ids=node_ids,
            cell_branches={},
            vertices=np.zeros((0, 2), dtype=float),
            edges=[],
            edges_geom=[],
            mst_edges_cells=[],
            portal_points=[],
            stc_path=np.zeros((0, 2), dtype=float),
            grid_phase_used=0.0,
            macro_grid_step_factor=float(grid_step_factor),
        )
        return dbg, dbg.vertices

    if grid_phase is None:
        phi = pick_grid_phase_for_subgraph(
            graph,
            partition,
            sid,
            r=r,
            grid_step_factor=grid_step_factor,
            connect_tol=connect_tol,
            obstacles=obstacles,
            region_size=region_size,
        )
    else:
        phi = float(grid_phase)

    origin = 0.5 * step + phi

    cell_branches = _collect_cell_branches(
        graph,
        node_ids,
        r=r,
        grid_step_factor=grid_step_factor,
        grid_phase=phi,
    )
    mst_edges_cells = _mst_edges_induced_subgraph(graph, node_ids) if len(node_ids) >= 2 else []
    portal_points: List[np.ndarray] = []
    for u, v in mst_edges_cells:
        try:
            portal_points.append(_portal_midpoint(graph.subregions[u], graph.subregions[v], connect_tol))
        except ValueError:
            pass

    half = 0.5 * step
    key_to_vid, vertices_list, keys_by_vid = _build_initial_stc_lattice(
        graph=graph,
        node_ids=node_ids,
        step=step,
        grid_phase=phi,
        connect_tol=connect_tol,
        obstacles=obstacles,
        region_size=region_size,
    )

    union_bbox = _union_bbox_subregion(node_ids, graph)

    if vertices_list:
        mst_sorted = sorted({(min(u, v), max(u, v)) for u, v in mst_edges_cells})
        for cu, cv in mst_sorted:
            try:
                P = _portal_midpoint(graph.subregions[cu], graph.subregions[cv], connect_tol)
            except ValueError:
                continue
            verts_tmp = np.array(vertices_list, dtype=float)
            ia_list = _vertex_indices_overlapping_cell(graph, cu, verts_tmp, half=half, eps=connect_tol)
            ib_list = _vertex_indices_overlapping_cell(graph, cv, verts_tmp, half=half, eps=connect_tol)
            if not ia_list or not ib_list:
                continue
            va = min(
                ia_list,
                key=lambda i: abs(float(verts_tmp[i, 0]) - float(P[0])) + abs(float(verts_tmp[i, 1]) - float(P[1])),
            )
            vb = min(
                ib_list,
                key=lambda i: abs(float(verts_tmp[i, 0]) - float(P[0])) + abs(float(verts_tmp[i, 1]) - float(P[1])),
            )
            ka, kb = keys_by_vid[va], keys_by_vid[vb]
            for hf in (True, False):
                raw = _manhattan_key_path(ka, kb, horizontal_first=hf)
                pending: List[Tuple[Tuple[int, int], np.ndarray]] = []
                ok = True
                for kk in raw:
                    if kk in key_to_vid:
                        continue
                    pt = _grid_point(kk, step=step, origin=origin)
                    if not _bridge_waypoint_ok(
                        pt,
                        union_bbox=union_bbox,
                        obstacles=obstacles,
                        half=half,
                        eps=connect_tol,
                        region_size=region_size,
                    ):
                        ok = False
                        break
                    pending.append((kk, pt.copy()))
                if ok:
                    for kk, pt in pending:
                        key_to_vid[kk] = len(vertices_list)
                        vertices_list.append(pt)
                        keys_by_vid.append(kk)
                    break

    vertices_np = np.array(vertices_list, dtype=float) if vertices_list else np.zeros((0, 2), dtype=float)

    edges: List[Tuple[int, int]] = []
    edges_geom: List[Tuple[np.ndarray, np.ndarray]] = []
    if key_to_vid:
        for _ in range(256):
            n = int(vertices_np.shape[0])
            edges, edges_geom = _kruskal_unit_grid_tree(key_to_vid, vertices_np)
            if n <= 1 or len(edges) >= n - 1:
                break
            comp, nc = _components_4neigh(key_to_vid, n)
            if nc <= 1:
                break
            groups: Dict[int, List[int]] = {}
            for vid in range(n):
                groups.setdefault(comp[vid], []).append(vid)
            cids = sorted(groups.keys())
            best_trip: Optional[Tuple[float, int, int]] = None
            for gi in range(len(cids)):
                for gj in range(gi + 1, len(cids)):
                    A = sorted(groups[cids[gi]])
                    B = sorted(groups[cids[gj]])
                    for ia in A:
                        for ib in B:
                            d = float(
                                abs(float(vertices_np[ia, 0]) - float(vertices_np[ib, 0]))
                                + abs(float(vertices_np[ia, 1]) - float(vertices_np[ib, 1]))
                            )
                            t = (d, ia, ib)
                            if best_trip is None or t < best_trip:
                                best_trip = t
            if best_trip is None:
                break
            _, ia, ib = best_trip
            ka, kb = keys_by_vid[ia], keys_by_vid[ib]
            expanded = False
            for hf in (True, False):
                raw = _manhattan_key_path(ka, kb, horizontal_first=hf)
                pending2: List[Tuple[Tuple[int, int], np.ndarray]] = []
                ok2 = True
                for kk in raw:
                    if kk in key_to_vid:
                        continue
                    pt = _grid_point(kk, step=step, origin=origin)
                    if not _bridge_waypoint_ok(
                        pt,
                        union_bbox=union_bbox,
                        obstacles=obstacles,
                        half=half,
                        eps=connect_tol,
                        region_size=region_size,
                    ):
                        ok2 = False
                        break
                    pending2.append((kk, pt.copy()))
                if ok2:
                    for kk, pt in pending2:
                        key_to_vid[kk] = len(vertices_list)
                        vertices_list.append(pt)
                        keys_by_vid.append(kk)
                    expanded = True
                    break
            if not expanded:
                break
            vertices_np = np.array(vertices_list, dtype=float)

    dbg = EndpointTreeDebug(
        sid=sid,
        node_ids=node_ids,
        cell_branches=cell_branches,
        vertices=vertices_np,
        edges=edges,
        edges_geom=edges_geom,
        mst_edges_cells=mst_edges_cells,
        portal_points=portal_points,
        stc_path=np.zeros((0, 2), dtype=float),
        grid_phase_used=float(phi),
        macro_grid_step_factor=float(grid_step_factor),
    )
    return dbg, vertices_np


def _coarse_square_contains(
    wx: float, wy: float, ik: int, jk: int, *, step: float, origin: float, eps: float
) -> bool:
    cx = origin + float(ik) * step
    cy = origin + float(jk) * step
    h = 0.5 * step
    return bool(abs(wx - cx) <= h + eps and abs(wy - cy) <= h + eps)


def _coarse_owner_key(
    wx: float, wy: float, coarse_keys: Set[Tuple[int, int]], *, step: float, origin: float, eps: float
) -> Optional[Tuple[int, int]]:
    cand: List[Tuple[int, int]] = []
    for ik, jk in coarse_keys:
        if _coarse_square_contains(wx, wy, ik, jk, step=step, origin=origin, eps=eps):
            cand.append((ik, jk))
    if not cand:
        return None
    cand.sort()
    return cand[0]


def _stc_fine_wall_follow_path(
    vertices_np: np.ndarray,
    tree_edges: Sequence[Tuple[int, int]],
    *,
    step: float,
    origin: float,
    eps: float,
    max_steps: int = 500_000,
) -> Optional[np.ndarray]:
    """Gabriely–Rimon style STC: fine cells of pitch ``step/2``, right-hand wall follow with tree as corridor.

    Returns ``None`` if no boundary start or walk fails (caller may fall back to doubled-tree).
    """
    n = int(vertices_np.shape[0])
    if n < 1 or step <= eps:
        return None
    h = 0.5 * step
    coarse_keys: Set[Tuple[int, int]] = set()
    for i in range(n):
        ik, jk = _grid_key(np.asarray(vertices_np[i], dtype=float).reshape(2), step=step, origin=origin)
        coarse_keys.add((ik, jk))
    if not coarse_keys:
        return None

    tset: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    for u, v in tree_edges:
        if u < 0 or v < 0 or u >= n or v >= n:
            continue
        ka = _grid_key(np.asarray(vertices_np[u], dtype=float).reshape(2), step=step, origin=origin)
        kb = _grid_key(np.asarray(vertices_np[v], dtype=float).reshape(2), step=step, origin=origin)
        if ka == kb:
            continue
        if abs(ka[0] - kb[0]) + abs(ka[1] - kb[1]) != 1:
            continue
        e = (ka, kb) if ka <= kb else (kb, ka)
        tset.add(e)

    xs = [origin + float(ik) * step for ik, _ in coarse_keys]
    ys = [origin + float(jk) * step for _, jk in coarse_keys]
    h2 = 0.5 * step
    qx0 = float(min(xs) - h2 - h)
    qy0 = float(min(ys) - h2 - h)
    qx1 = float(max(xs) + h2 + h)
    qy1 = float(max(ys) + h2 + h)
    # Snap bbox to fine lattice so cell centers lie on ``origin + Z * (h/2)`` when origin aligns.
    wx_min = float(np.floor(qx0 / h) * h)
    wy_min = float(np.floor(qy0 / h) * h)
    wx_max = float(np.ceil(qx1 / h) * h)
    wy_max = float(np.ceil(qy1 / h) * h)

    fr_max = int(np.ceil((wx_max - wx_min) / h)) + 2
    fc_max = int(np.ceil((wy_max - wy_min) / h)) + 2
    if fr_max <= 0 or fc_max <= 0:
        return None

    free = np.zeros((fr_max, fc_max), dtype=bool)
    for fr in range(fr_max):
        for fc in range(fc_max):
            wx = wx_min + (float(fr) + 0.5) * h
            wy = wy_min + (float(fc) + 0.5) * h
            for ik, jk in coarse_keys:
                if _coarse_square_contains(wx, wy, ik, jk, step=step, origin=origin, eps=eps):
                    free[fr, fc] = True
                    break

    def on_boundary(fr: int, fc: int) -> bool:
        for rr, cc in ((fr - 1, fc), (fr + 1, fc), (fr, fc - 1), (fr, fc + 1)):
            if rr < 0 or rr >= fr_max or cc < 0 or cc >= fc_max:
                return True
            if not free[rr, cc]:
                return True
        return False

    start: Optional[Tuple[int, int]] = None
    for fr in range(fr_max):
        for fc in range(fc_max):
            if free[fr, fc] and on_boundary(fr, fc):
                start = (fr, fc)
                break
        if start is not None:
            break
    if start is None:
        for fr in range(fr_max):
            for fc in range(fc_max):
                if free[fr, fc]:
                    start = (fr, fc)
                    break
            if start is not None:
                break
    if start is None:
        return None

    def world_xy(fr: int, fc: int) -> Tuple[float, float]:
        return wx_min + (float(fr) + 0.5) * h, wy_min + (float(fc) + 0.5) * h

    def can_go_world(fr0: int, fc0: int, fr1: int, fc1: int) -> bool:
        if not (0 <= fr1 < fr_max and 0 <= fc1 < fc_max and free[fr1, fc1]):
            return False
        wx0, wy0 = world_xy(fr0, fc0)
        wx1, wy1 = world_xy(fr1, fc1)
        k0 = _coarse_owner_key(wx0, wy0, coarse_keys, step=step, origin=origin, eps=eps)
        k1 = _coarse_owner_key(wx1, wy1, coarse_keys, step=step, origin=origin, eps=eps)
        if k0 is None or k1 is None:
            return False
        if k0 == k1:
            return True
        if abs(k0[0] - k1[0]) + abs(k0[1] - k1[1]) != 1:
            return False
        e = (k0, k1) if k0 <= k1 else (k1, k0)
        return e in tset

    # Right-hand rule in (fr,fc): heading as unit steps; y index fc increases upward in world if wy = wy_min+(fc+0.5)*h with fc+ -> wy+.
    # East = fr+1. North = fc+1. Right of East = South = fc-1.
    def turn_right(dfr: int, dfc: int) -> Tuple[int, int]:
        return dfc, -dfr

    def turn_left(dfr: int, dfc: int) -> Tuple[int, int]:
        return -dfc, dfr

    path_cells: List[Tuple[int, int]] = []
    for init_dfr, init_dfc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        cur_fr, cur_fc = start
        cur_dfr, cur_dfc = init_dfr, init_dfc
        path_cells = [(cur_fr, cur_fc)]
        steps = 0
        ok_loop = False
        while steps < max_steps:
            steps += 1
            r, c = cur_fr, cur_fc
            dfr, dfc = cur_dfr, cur_dfc
            R = turn_right(dfr, dfc)
            S = (dfr, dfc)
            L = turn_left(dfr, dfc)
            nr, nc = r + R[0], c + R[1]
            sr, sc = r + S[0], c + S[1]
            lr, lc = r + L[0], c + L[1]
            moved = False
            if can_go_world(r, c, nr, nc):
                cur_fr, cur_fc = nr, nc
                cur_dfr, cur_dfc = R[0], R[1]
                moved = True
            elif can_go_world(r, c, sr, sc):
                cur_fr, cur_fc = sr, sc
                cur_dfr, cur_dfc = S[0], S[1]
                moved = True
            elif can_go_world(r, c, lr, lc):
                cur_fr, cur_fc = lr, lc
                cur_dfr, cur_dfc = L[0], L[1]
                moved = True
            else:
                br, bc = r - dfr, c - dfc
                if can_go_world(r, c, br, bc):
                    cur_fr, cur_fc = br, bc
                    cur_dfr, cur_dfc = -dfr, -dfc
                    moved = True
            if not moved:
                break
            path_cells.append((cur_fr, cur_fc))
            if len(path_cells) > 2 and (cur_fr, cur_fc) == start:
                ok_loop = True
                break
        if ok_loop:
            break
    if not path_cells or len(path_cells) < 3 or path_cells[-1] != start:
        return None

    pts_list = [np.array([world_xy(fr, fc)[0], world_xy(fr, fc)[1]], dtype=float) for fr, fc in path_cells]
    if len(pts_list) < 3:
        return None
    out_pts: List[np.ndarray] = [pts_list[0]]
    for i in range(1, len(pts_list)):
        if np.linalg.norm(pts_list[i] - out_pts[-1]) > eps:
            out_pts.append(pts_list[i])
    pts = np.array(out_pts, dtype=float)
    if pts.shape[0] >= 2 and np.linalg.norm(pts[-1] - pts[0]) > eps:
        pts = np.vstack([pts, pts[0].reshape(1, 2)])
    return pts


def stc_boundary_walk_from_tree(
    tree_edges_geom: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    r: float,
    grid_step_factor: float = 2.0,
    grid_phase: float = 0.0,
    tol: float = 1e-6,
) -> np.ndarray:
    """STC Step *closure*: Euler / doubled-tree walk on Fig.4(c) spanning tree ``T``.

    **Spanning Tree Coverage (STC) core:** double every edge of ``T``, then walk an Euler tour.
    This is the discrete analogue of *wall-following* along a tree-shaped wall (no cycles): each
    undirected tree edge is used once outbound and once returning via DFS backtracking.

    **Lattice:** edges are snapped to integer grid keys in a cell lattice of side
    ``step = grid_step_factor * r`` with phase ``origin = 0.5*step + grid_phase``. Vertices of the
    walk are **cell centers** ``(i*step+origin, j*step+origin)``.

    **Output:** closed polyline ``(N,2)`` suitable for Fig.4(d) (first point repeated at end).
    """
    if not tree_edges_geom:
        return np.zeros((0, 2), dtype=float)

    step = float(grid_step_factor * r)
    origin = 0.5 * step + float(grid_phase)

    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for a, b in tree_edges_geom:
        ka = _grid_key(np.asarray(a, dtype=float), step=step, origin=origin)
        kb = _grid_key(np.asarray(b, dtype=float), step=step, origin=origin)
        if ka == kb:
            continue
        adj.setdefault(ka, []).append(kb)
        adj.setdefault(kb, []).append(ka)
    if not adj:
        return np.zeros((0, 2), dtype=float)
    for k in adj:
        adj[k].sort()

    start = min(adj.keys())
    visited_e: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    walk: List[Tuple[int, int]] = []

    def dfs(u: Tuple[int, int]) -> None:
        walk.append(u)
        for v in adj.get(u, []):
            e = (u, v) if u <= v else (v, u)
            if e in visited_e:
                continue
            visited_e.add(e)
            dfs(v)
            walk.append(u)  # backtrack

    dfs(start)
    if walk[-1] != start:
        walk.append(start)

    pts = np.array([_grid_point(k, step=step, origin=origin) for k in walk], dtype=float)
    # dedupe consecutive
    if pts.shape[0] == 0:
        return pts
    out: List[np.ndarray] = [pts[0]]
    for i in range(1, pts.shape[0]):
        if np.linalg.norm(pts[i] - out[-1]) > tol:
            out.append(pts[i])
    pts = np.array(out, dtype=float)
    if pts.shape[0] >= 2 and np.linalg.norm(pts[-1] - pts[0]) > tol:
        pts = np.vstack([pts, pts[0].reshape(1, 2)])
    return pts


def _stc_grid_step_factor_fallback_chain(grid_step_factor: float) -> List[float]:
    """Prefer ``grid_step_factor`` (paper default 2 → ``2r`` macro cells); halve down to 1 so a lattice can fit narrow subgraphs."""
    g0 = float(grid_step_factor)
    if not np.isfinite(g0) or g0 <= 0.0:
        return [1.0]
    out: List[float] = [g0]
    x = g0
    while x > 1.0 + 1e-9:
        x = max(1.0, x * 0.5)
        if abs(x - out[-1]) > 1e-6:
            out.append(float(x))
    return out


def build_stc_closed_trajectory_for_subgraph(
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
) -> Tuple[np.ndarray, EndpointTreeDebug]:
    """Fig.4(d): STC — build ``T`` (:func:`build_endpoint_tree_T`), then fine-grid wall-follow closure.

    Prefers :func:`_stc_fine_wall_follow_path`; falls back to :func:`stc_boundary_walk_from_tree`.

    If the requested macro pitch ``grid_step_factor * r`` yields no STC vertices (e.g. large ``r`` on a
    small / thin cell union), automatically retries with smaller ``grid_step_factor`` (halving until 1)
    so Fig.4(c)(d) and faithful Alg.3 trajectories remain well-defined.
    """
    dbg: Optional[EndpointTreeDebug] = None
    stc = np.zeros((0, 2), dtype=float)
    for gsf in _stc_grid_step_factor_fallback_chain(grid_step_factor):
        dbg_try, _ = build_endpoint_tree_T(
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
        step = float(gsf * r)
        origin = 0.5 * step + float(dbg_try.grid_phase_used)
        stc_try = _stc_fine_wall_follow_path(
            dbg_try.vertices,
            dbg_try.edges,
            step=step,
            origin=origin,
            eps=connect_tol,
        )
        if stc_try is None or stc_try.shape[0] < 4:
            stc_try = stc_boundary_walk_from_tree(
                dbg_try.edges_geom,
                r=r,
                grid_step_factor=gsf,
                grid_phase=float(dbg_try.grid_phase_used),
                tol=connect_tol,
            )
        dbg = dbg_try
        stc = stc_try
        if stc.shape[0] >= 4:
            break

    assert dbg is not None
    dbg2 = EndpointTreeDebug(
        sid=dbg.sid,
        node_ids=dbg.node_ids,
        cell_branches=dbg.cell_branches,
        vertices=dbg.vertices,
        edges=dbg.edges,
        edges_geom=dbg.edges_geom,
        mst_edges_cells=dbg.mst_edges_cells,
        portal_points=dbg.portal_points,
        stc_path=stc,
        grid_phase_used=float(dbg.grid_phase_used),
        macro_grid_step_factor=float(dbg.macro_grid_step_factor),
    )
    return stc, dbg2
