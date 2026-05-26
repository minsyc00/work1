from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from .run_progress import ProgressReporter

from .cell_decomposition import SubregionRect, build_adjacency
from .fusion_config import USVSurveyConfig
from .node_weight_paper1 import omega_and_strategy_eq3
from .node_weight_usv import omega_multibeam_axis_rect
from .polygon_cells import ConvexCell
from .run_progress import RunPhase
from .tracking6dof import simulate_tracking
from .trajectory_generation import Trajectory2D, subregion_lawnmower_path


@dataclass(frozen=True)
class GraphData:
    # Nodes correspond to subregions.
    subregions: List[object]
    centers: np.ndarray  # (n,2)
    # Undirected edges between adjacent subregions (i<j indices).
    edges: List[Tuple[int, int]]
    edge_weights: np.ndarray  # (m,)
    node_weights: np.ndarray  # (n,) = omega(v_i)
    # Best scanning strategy for each node (used later for path generation).
    scan_strategy: List[str]  # "horizontal" or "vertical"
    node_scan_headings: Optional[np.ndarray] = None

    def adjacency_list(self) -> List[List[int]]:
        n = len(self.subregions)
        adj = [[] for _ in range(n)]
        for i, j in self.edges:
            adj[i].append(j)
            adj[j].append(i)
        return adj


def build_graph(
    *,
    subregions: List[SubregionRect],
    r: float,
    u_des: float,
    yaw_rate_limit: float,
    dt_omega: float = 0.05,
    keep_largest_component: bool = True,
    eps: float = 1e-6,
    progress: Optional["ProgressReporter"] = None,
    swath_b: Optional[float] = None,
    overlap_gamma: float = 0.0,
    omega_alpha_v: Optional[float] = None,
    omega_alpha_w: Optional[float] = None,
    omega_use_6dof: bool = False,
) -> GraphData:
    if not subregions:
        return GraphData(
            subregions=[],
            centers=np.zeros((0, 2)),
            edges=[],
            edge_weights=np.zeros((0,)),
            node_weights=np.zeros((0,)),
            scan_strategy=[],
            node_scan_headings=np.zeros((0,), dtype=float),
        )

    edges = build_adjacency(subregions, eps=eps)
    centers = np.stack([s.center() for s in subregions], axis=0)

    n_sub = len(subregions)
    if progress is not None and n_sub > 0:
        progress.set_subprogress(0, n_sub, tail="nodes")

    # Node weight ω(v_i): multibeam (paper 2), Paper 1 Eq. (3), or optional 6-DOF lawnmower sim.
    node_weights = np.zeros((len(subregions),), dtype=float)
    scan_strategy: List[str] = []

    use_multibeam_omega = swath_b is not None and float(swath_b) > 0.0
    av = float(omega_alpha_v if omega_alpha_v is not None else u_des)
    aw = float(omega_alpha_w if omega_alpha_w is not None else yaw_rate_limit)
    gamma = min(max(float(overlap_gamma), 0.0), 1.0 - 1e-12)
    b_eff = float(swath_b) * (1.0 - gamma) if use_multibeam_omega else 0.0

    omega_cache: dict[tuple[float, float, str], float] = {}
    for idx, s in enumerate(subregions):
        if progress is not None:
            progress.set_subprogress(idx + 1, n_sub, tail="nodes")
        w = float(s.width())
        h = float(s.height())

        if use_multibeam_omega and b_eff > 0.0 and av > 0.0 and aw > 0.0:
            omega_t, best_strategy = omega_multibeam_axis_rect(
                w,
                h,
                b_eff=b_eff,
                alpha_v=av,
                alpha_w=aw,
            )
            node_weights[idx] = float(omega_t)
            scan_strategy.append(best_strategy)
            continue

        if not omega_use_6dof:
            omega_t, best_strategy = omega_and_strategy_eq3(w, h, r=r, alpha_v=av, alpha_w=aw)
            node_weights[idx] = float(omega_t)
            scan_strategy.append(best_strategy)
            continue

        candidates = []
        for strategy in ("horizontal", "vertical"):
            cache_key = (round(w, 3), round(h, 3), strategy)
            if cache_key in omega_cache:
                candidates.append((omega_cache[cache_key], strategy))
                continue

            pts = subregion_lawnmower_path(
                s,
                strategy=strategy,
                r=r,
                grid_step_factor=2.0,
            )
            traj = Trajectory2D(points=pts)
            tracking = simulate_tracking(
                traj,
                r=r,
                u_des=u_des,
                yaw_rate_limit=yaw_rate_limit,
                dt=dt_omega,
                disturbance_std=0.0,
                method="rk4",
            )
            omega_t = float(tracking.completion_time_s) if tracking.reached_goal else float("inf")
            omega_cache[cache_key] = omega_t
            candidates.append((omega_t, strategy))

        omega_t, best_strategy = min(candidates, key=lambda t: t[0])
        node_weights[idx] = float(omega_t)
        scan_strategy.append(best_strategy)

    # Edge weights = Euclidean distance between centers (paper Eq. (2))
    edge_weights = np.zeros((len(edges),), dtype=float)
    for k, (i, j) in enumerate(edges):
        edge_weights[k] = float(np.linalg.norm(centers[i] - centers[j]))

    graph = GraphData(
        subregions=subregions,
        centers=centers,
        edges=edges,
        edge_weights=edge_weights,
        node_weights=node_weights,
        scan_strategy=scan_strategy,
        node_scan_headings=np.zeros((len(scan_strategy),), dtype=float),
    )

    if not keep_largest_component:
        return graph

    adj = graph.adjacency_list()
    comp_ids = _connected_components(adj)
    if len(comp_ids) <= 1:
        return graph

    if progress is not None:
        progress.set_phase(RunPhase.GRAPH_COMPONENT, "keep largest connected subgraph by node weight")

    # Keep the largest component by total node weight.
    best_comp = max(comp_ids.keys(), key=lambda cid: float(np.sum(node_weights[comp_ids[cid]])))
    keep = sorted(list(comp_ids[best_comp]))

    # Reindex subgraph nodes/edges.
    old_to_new = {old: new for new, old in enumerate(keep)}
    new_subregions = [subregions[i] for i in keep]
    new_centers = centers[keep]
    new_node_weights = node_weights[keep]
    new_scan_strategy = [scan_strategy[i] for i in keep]

    new_edges: List[Tuple[int, int]] = []
    new_edge_weights: List[float] = []
    for (i, j), w in zip(edges, edge_weights):
        if i in old_to_new and j in old_to_new:
            new_edges.append((old_to_new[i], old_to_new[j]))
            new_edge_weights.append(float(w))

    return GraphData(
        subregions=new_subregions,
        centers=new_centers,
        edges=new_edges,
        edge_weights=np.asarray(new_edge_weights, dtype=float),
        node_weights=new_node_weights,
        scan_strategy=new_scan_strategy,
        node_scan_headings=np.zeros((len(new_scan_strategy),), dtype=float),
    )


def build_graph_from_convex_cells(
    *,
    cells: List[ConvexCell],
    survey_cfg: USVSurveyConfig,
    keep_largest_component: bool = True,
    progress: Optional["ProgressReporter"] = None,
) -> GraphData:
    """Build a task graph over convex cells for the fused paper1/paper2 MVP pipeline."""
    if not cells:
        return GraphData(
            subregions=[],
            centers=np.zeros((0, 2)),
            edges=[],
            edge_weights=np.zeros((0,)),
            node_weights=np.zeros((0,)),
            scan_strategy=[],
            node_scan_headings=np.zeros((0,), dtype=float),
        )

    n = len(cells)
    centers = np.stack([np.asarray(c.centroid, dtype=float) for c in cells], axis=0)
    node_weights = np.zeros((n,), dtype=float)
    scan_strategy: List[str] = []
    node_scan_headings = np.zeros((n,), dtype=float)

    eff_b = max(float(survey_cfg.effective_swath_width()), 1e-9)
    alpha_v = max(float(survey_cfg.alpha_v), 1e-9)
    alpha_w = max(float(survey_cfg.alpha_w), 1e-9)

    if progress is not None and n > 0:
        progress.set_subprogress(0, n, tail="cells")
    for idx, cell in enumerate(cells):
        if progress is not None:
            progress.set_subprogress(idx + 1, n, tail="cells")
        t_long, t_short = _omega_from_obb(
            cell.obb_long,
            cell.obb_short,
            b_eff=eff_b,
            alpha_v=alpha_v,
            alpha_w=alpha_w,
        )
        if t_long <= t_short:
            node_weights[idx] = float(t_long)
            heading = float(np.arctan2(cell.obb_axes[0, 1], cell.obb_axes[0, 0]))
            scan_strategy.append("obb_long")
        else:
            node_weights[idx] = float(t_short)
            heading = float(np.arctan2(cell.obb_axes[1, 1], cell.obb_axes[1, 0]))
            scan_strategy.append("obb_short")

        if survey_cfg.underactuated:
            fill = max(cell.shape_fill_ratio(), 1e-3)
            node_weights[idx] /= max(0.5 + 0.5 * fill, 1e-3)
        node_scan_headings[idx] = heading

    edges = _build_cell_adjacency(cells)
    edge_weights = np.zeros((len(edges),), dtype=float)
    turn_radius = float(survey_cfg.resolved_turn_radius())
    for k, (i, j) in enumerate(edges):
        dij = float(np.linalg.norm(centers[i] - centers[j]))
        heading_penalty = 0.0
        if np.isfinite(turn_radius):
            dpsi = abs(
                ((node_scan_headings[i] - node_scan_headings[j] + np.pi) % (2.0 * np.pi)) - np.pi
            )
            heading_penalty = turn_radius * dpsi
        edge_weights[k] = dij + heading_penalty

    graph = GraphData(
        subregions=list(cells),
        centers=centers,
        edges=edges,
        edge_weights=edge_weights,
        node_weights=node_weights,
        scan_strategy=scan_strategy,
        node_scan_headings=node_scan_headings,
    )
    if not keep_largest_component:
        return graph
    adj = graph.adjacency_list()
    comp_ids = _connected_components(adj)
    if len(comp_ids) <= 1:
        return graph
    best_comp = max(comp_ids.keys(), key=lambda cid: float(np.sum(node_weights[list(comp_ids[cid])])))
    keep = sorted(list(comp_ids[best_comp]))
    old_to_new = {old: new for new, old in enumerate(keep)}
    new_edges: List[Tuple[int, int]] = []
    new_edge_weights: List[float] = []
    for (i, j), w in zip(edges, edge_weights):
        if i in old_to_new and j in old_to_new:
            new_edges.append((old_to_new[i], old_to_new[j]))
            new_edge_weights.append(float(w))
    return GraphData(
        subregions=[cells[i] for i in keep],
        centers=centers[keep],
        edges=new_edges,
        edge_weights=np.asarray(new_edge_weights, dtype=float),
        node_weights=node_weights[keep],
        scan_strategy=[scan_strategy[i] for i in keep],
        node_scan_headings=node_scan_headings[keep],
    )


def _omega_from_obb(
    l_long: float,
    l_short: float,
    *,
    b_eff: float,
    alpha_v: float,
    alpha_w: float,
) -> tuple[float, float]:
    n_long = int(np.ceil(max(l_short, 0.0) / max(b_eff, 1e-9)))
    n_short = int(np.ceil(max(l_long, 0.0) / max(b_eff, 1e-9)))
    t_long = (l_long * n_long) / alpha_v + (np.pi * max(0, n_long - 1)) / alpha_w
    t_short = (l_short * n_short) / alpha_v + (np.pi * max(0, n_short - 1)) / alpha_w
    return float(t_long), float(t_short)


def _build_cell_adjacency(cells: List[ConvexCell], eps: float = 1e-6) -> List[Tuple[int, int]]:
    """MVP polygon adjacency using axis-aligned bounding boxes of current cells."""
    n = len(cells)
    bboxes = []
    for c in cells:
        pts = np.asarray(c.vertices, dtype=float)
        bboxes.append(
            (
                float(np.min(pts[:, 0])),
                float(np.min(pts[:, 1])),
                float(np.max(pts[:, 0])),
                float(np.max(pts[:, 1])),
            )
        )

    def overlap_1d(a0: float, a1: float, b0: float, b1: float) -> float:
        return max(0.0, min(a1, b1) - max(a0, b0))

    edges: List[Tuple[int, int]] = []
    for i in range(n):
        ax0, ay0, ax1, ay1 = bboxes[i]
        for j in range(i + 1, n):
            bx0, by0, bx1, by1 = bboxes[j]
            if abs(ax1 - bx0) <= eps or abs(bx1 - ax0) <= eps:
                if overlap_1d(ay0, ay1, by0, by1) > eps:
                    edges.append((i, j))
                    continue
            if abs(ay1 - by0) <= eps or abs(by1 - ay0) <= eps:
                if overlap_1d(ax0, ax1, bx0, bx1) > eps:
                    edges.append((i, j))
                    continue
    return edges


def _connected_components(adj: List[List[int]]) -> Dict[int, set[int]]:
    n = len(adj)
    visited = [False] * n
    comp: Dict[int, set[int]] = {}
    cid = 0
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        nodes: set[int] = set()
        while stack:
            u = stack.pop()
            nodes.add(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        comp[cid] = nodes
        cid += 1
    return comp
