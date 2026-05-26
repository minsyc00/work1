from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

from .trajectory_generation import Trajectory2D, subgraph_visit_order

if TYPE_CHECKING:
    from .graph_builder import GraphData
    from .map_generation import Map2D
    from .partitioning import PartitionResult


def serialize_scenario(
    *,
    map2d: Map2D,
    graph: GraphData,
    partition: PartitionResult,
    case_id: int,
    k: int,
    seed: int,
    preset_name: str = "",
    coverage_r: float = 1.0,
    swath_b: Optional[float] = None,
    overlap_gamma: float = 0.0,
    omega_alpha_v: float = 1.0,
    omega_alpha_w: float = 0.5,
) -> Dict[str, Any]:
    obstacles = [
        {"x_min": float(o.x_min), "y_min": float(o.y_min), "x_max": float(o.x_max), "y_max": float(o.y_max)}
        for o in map2d.obstacles
    ]
    subregions = []
    for i, s in enumerate(graph.subregions):
        c = s.center()
        subregions.append(
            {
                "id": i,
                "x_min": float(s.x_min),
                "y_min": float(s.y_min),
                "x_max": float(s.x_max),
                "y_max": float(s.y_max),
                "center": [float(c[0]), float(c[1])],
            }
        )
    edges = [[int(i), int(j)] for i, j in graph.edges]
    node_weights = [float(x) for x in graph.node_weights.tolist()]
    scan_strategy = list(graph.scan_strategy)
    phi = [int(x) for x in partition.phi.tolist()]
    subgraph_weights = [float(x) for x in partition.subgraph_weights.tolist()]
    tree_edges: List[List[List[int]]] = []
    for te in partition.tree_edges:
        tree_edges.append([[int(a), int(b)] for a, b in te])

    g_eff = 1.0 - float(overlap_gamma)
    b_eff = (float(swath_b) * g_eff) if swath_b is not None else None
    coverage_model: Dict[str, Any] = (
        {
            "type": "multibeam",
            "swath_b": float(swath_b),
            "overlap_gamma": float(overlap_gamma),
            "b_eff": float(b_eff) if b_eff is not None else None,
            "omega_alpha_v": float(omega_alpha_v),
            "omega_alpha_w": float(omega_alpha_w),
        }
        if swath_b is not None
        else {
            "type": "square_fov_2r_grid",
            "r": float(coverage_r),
            "omega_alpha_v": float(omega_alpha_v),
            "omega_alpha_w": float(omega_alpha_w),
        }
    )
    return {
        "version": 1,
        "case_id": int(case_id),
        "preset_name": preset_name,
        "k": int(k),
        "seed": int(seed),
        "region_size": float(map2d.region_size),
        "coverage_model": coverage_model,
        "obstacles": obstacles,
        "subregions": subregions,
        "graph": {
            "node_weights": node_weights,
            "edges": edges,
            "scan_strategy": scan_strategy,
        },
        "partition": {
            "phi": phi,
            "subgraph_weights": subgraph_weights,
            "tree_edges": tree_edges,
        },
    }


def write_scenario_json(path: str | Path, data: Dict[str, Any]) -> None:
    p = Path(path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def plot_partition(
    *,
    map2d: Map2D,
    graph: GraphData,
    partition: PartitionResult,
    k: int,
    seed: int,
    case_label: str,
    out_path: str | Path,
    show_tree: bool = True,
    show_mst_overlay: bool = False,
) -> None:
    import matplotlib.pyplot as plt

    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmap = plt.get_cmap("tab10")
    L = float(map2d.region_size)
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(1, 1, 1)
    ax.set_title(f"paper1 partition case={case_label}, k={k}, seed={seed}")
    ax.set_xlim(-5, L + 5)
    ax.set_ylim(-5, L + 5)
    ax.set_aspect("equal", "box")

    for o in map2d.obstacles:
        rect = plt.Rectangle(
            (o.x_min, o.y_min),
            o.width,
            o.height,
            color="gray",
            alpha=0.55,
            linewidth=0,
        )
        ax.add_patch(rect)

    phi = partition.phi
    for i, sub in enumerate(graph.subregions):
        sid = int(phi[i])
        color = cmap(sid % 10)
        rect = plt.Rectangle(
            (sub.x_min, sub.y_min),
            sub.width(),
            sub.height(),
            facecolor=color,
            edgecolor="black",
            linewidth=0.8,
            alpha=0.25,
        )
        ax.add_patch(rect)
        cx, cy = sub.center()
        ax.text(cx, cy, f"n{i}", ha="center", va="center", fontsize=6, color="0.2")

    centers = graph.centers
    if show_tree:
        for sid in range(k):
            ctree = cmap(sid % 10)
            for u, v in partition.tree_edges[sid]:
                p0 = centers[u]
                p1 = centers[v]
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=ctree, linewidth=1.0, alpha=0.85)

    if show_mst_overlay:
        from .trajectory_generation import _mst_edges_induced_subgraph

        for sid in range(k):
            nodes = set(partition.node_sets[sid])
            if len(nodes) < 2:
                continue
            mst = _mst_edges_induced_subgraph(graph, nodes)
            ctree = cmap(sid % 10)
            for u, v in mst:
                p0 = centers[u]
                p1 = centers[v]
                ax.plot(
                    [p0[0], p1[0]],
                    [p0[1], p1[1]],
                    color=ctree,
                    linewidth=1.4,
                    linestyle="--",
                    alpha=0.95,
                )

    if show_tree and show_mst_overlay:
        from matplotlib.lines import Line2D

        ax.legend(
            handles=[
                Line2D([0], [0], color="0.35", linewidth=1.0, label="partition tree"),
                Line2D([0], [0], color="0.35", linewidth=1.4, linestyle="--", label="MST (induced subgraph)"),
            ],
            loc="upper right",
            fontsize=8,
        )

    _fig4_style_axes(ax, L=L)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _fig4_style_axes(ax: Any, *, L: float) -> None:
    """Fig.4 / partition figures: show x,y in meters with readable ticks."""
    from matplotlib.ticker import MultipleLocator

    ax.set_axis_on()
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    tick = 5.0 if L <= 80.0 else 10.0 if L <= 200.0 else 20.0
    ax.xaxis.set_major_locator(MultipleLocator(tick))
    ax.yaxis.set_major_locator(MultipleLocator(tick))
    ax.tick_params(axis="both", which="major", labelsize=9)


def _fig4_style_axes_tight(ax: Any, *, L: float) -> None:
    """Axis labels and ticks for Fig.4(b)(c) with data limits [0, L]."""
    from matplotlib.ticker import MultipleLocator

    ax.set_axis_on()
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    if L <= 20.0:
        tick = 1.0
    elif L <= 80.0:
        tick = 5.0
    elif L <= 200.0:
        tick = 10.0
    else:
        tick = 20.0
    ax.xaxis.set_major_locator(MultipleLocator(tick))
    ax.yaxis.set_major_locator(MultipleLocator(tick))
    ax.tick_params(axis="both", which="major", labelsize=9)


def _fig4_draw_rr_grid(ax: Any, *, L: float, r: float) -> None:
    """Very light background grid with spacing r (r×r cells), zorder bottom."""
    g = float(r)
    if g <= 0.0:
        return
    col = "#f0f0f0"
    x = 0.0
    while x <= L + 1e-9:
        ax.axvline(x, color=col, linewidth=0.4, zorder=0, clip_on=True)
        x += g
    y = 0.0
    while y <= L + 1e-9:
        ax.axhline(y, color=col, linewidth=0.4, zorder=0, clip_on=True)
        y += g


def _fig4_draw_stc_fine_grid(
    ax: Any, *, L: float, r: float, macro_grid_step_factor: float, grid_phase_used: float
) -> None:
    """STC fine lattice (pitch ``macro_step/2``) aligned with ``stc_endpoint_tree`` (origin ``macro_step/2 + phi``)."""
    step = float(r) * float(macro_grid_step_factor)
    if step <= 1e-12:
        return
    origin = 0.5 * step + float(grid_phase_used)
    h = 0.5 * step
    col = "#ebebeb"
    n_min = int(np.floor((0.0 - origin) / h)) - 2
    n_max = int(np.ceil((L - origin) / h)) + 2
    for n in range(n_min, n_max + 1):
        x = origin + float(n) * h
        if -1e-9 <= x <= L + 1e-9:
            ax.axvline(x, color=col, linewidth=0.4, zorder=0, clip_on=True)
    for n in range(n_min, n_max + 1):
        y = origin + float(n) * h
        if -1e-9 <= y <= L + 1e-9:
            ax.axhline(y, color=col, linewidth=0.4, zorder=0, clip_on=True)


def _fig4_base_axes_bc(
    *,
    map2d: "Map2D",
    r: float,
    title: str = "",
    stc_macro_grid_step_factor: Optional[float] = None,
    stc_grid_phase_used: Optional[float] = None,
) -> tuple[Any, Any]:
    """Fig.4(b)(c)(d): limits [0,L], pale background grid, obstacles, then axis styling."""
    import matplotlib.pyplot as plt

    L = float(map2d.region_size)
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(1, 1, 1)
    if title:
        ax.set_title(title)
    ax.set_xlim(0.0, L)
    ax.set_ylim(0.0, L)
    ax.set_aspect("equal", "box")
    if (
        stc_macro_grid_step_factor is not None
        and stc_grid_phase_used is not None
        and float(stc_macro_grid_step_factor) > 1e-12
    ):
        _fig4_draw_stc_fine_grid(
            ax,
            L=L,
            r=float(r),
            macro_grid_step_factor=float(stc_macro_grid_step_factor),
            grid_phase_used=float(stc_grid_phase_used),
        )
    else:
        _fig4_draw_rr_grid(ax, L=L, r=float(r))
    for o in map2d.obstacles:
        rect = plt.Rectangle(
            (o.x_min, o.y_min),
            o.width,
            o.height,
            color="gray",
            alpha=0.5,
            linewidth=0,
            zorder=1,
        )
        ax.add_patch(rect)
    _fig4_style_axes_tight(ax, L=L)
    return fig, ax


def plot_coverage_start_end_markers(
    *,
    map2d: Map2D,
    graph: GraphData,
    partition: PartitionResult,
    trajectories: List[Trajectory2D],
    k: int,
    seed: int,
    case_label: str,
    out_path: str | Path,
    close_tol: float = 1e-3,
) -> None:
    """Second diagnostics figure: USV path start / end (before loop closure) and per-subgraph
    spanning-tree root / DFS-last node (subregion centers).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmap = plt.get_cmap("tab10")
    L = float(map2d.region_size)
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(1, 1, 1)
    ax.set_title(f"paper1 start/end & tree markers | case={case_label}, k={k}, seed={seed}")
    ax.set_xlim(-5, L + 5)
    ax.set_ylim(-5, L + 5)
    ax.set_aspect("equal", "box")

    for o in map2d.obstacles:
        rect = plt.Rectangle(
            (o.x_min, o.y_min),
            o.width,
            o.height,
            color="gray",
            alpha=0.45,
            linewidth=0,
        )
        ax.add_patch(rect)

    centers = graph.centers
    path_handles: List[Any] = []
    for sid, tr in enumerate(trajectories):
        if sid >= k:
            break
        c = cmap(sid % 10)
        pts = np.asarray(tr.points, dtype=float)
        if pts.size == 0:
            continue
        ax.plot(pts[:, 0], pts[:, 1], linewidth=1.2, color=c, alpha=0.7)
        path_handles.append(Line2D([0], [0], color=c, lw=2, label=f"USV{sid} path"))

        p0 = pts[0]
        if pts.shape[0] >= 3 and np.linalg.norm(pts[-1] - pts[0]) <= close_tol:
            p_end_open = pts[-2]
        elif pts.shape[0] >= 2:
            p_end_open = pts[-1]
        else:
            p_end_open = p0

        ax.scatter(
            [p0[0]],
            [p0[1]],
            s=120,
            marker="^",
            c=[c],
            edgecolors="k",
            linewidths=1.0,
            zorder=5,
        )
        ax.scatter(
            [p_end_open[0]],
            [p_end_open[1]],
            s=120,
            marker="v",
            c=[c],
            edgecolors="k",
            linewidths=1.0,
            zorder=5,
        )
        ax.annotate(
            f"{sid}",
            (float(p0[0]), float(p0[1])),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
            color="k",
        )

        visit = subgraph_visit_order(partition, sid)
        if not visit:
            continue
        root_id = visit[0]
        last_id = visit[-1]
        rc = centers[root_id]
        lc = centers[last_id]
        ax.scatter(
            [rc[0]],
            [rc[1]],
            s=180,
            marker="*",
            c=[c],
            edgecolors="k",
            linewidths=0.8,
            zorder=6,
        )
        ax.scatter(
            [lc[0]],
            [lc[1]],
            s=90,
            marker="D",
            c=[c],
            edgecolors="k",
            linewidths=0.8,
            zorder=6,
        )

    sym = [
        Line2D([0], [0], marker="^", linestyle="None", color="gray", markersize=10, label="USV start (△)"),
        Line2D([0], [0], marker="v", linestyle="None", color="gray", markersize=10, label="USV end pre-close (▽)"),
        Line2D([0], [0], marker="*", linestyle="None", color="gray", markersize=12, label="Tree root (★)"),
        Line2D([0], [0], marker="D", linestyle="None", color="gray", markersize=8, label="Tree DFS-last (◆)"),
    ]
    ax.legend(handles=path_handles + sym, loc="upper left", fontsize=7, framealpha=0.92)
    ax.text(
        0.02,
        0.02,
        "Colors follow UAV id (tab10). Number near △ is UAV index. "
        "Path: union serpentine (fixed 2r). ★ root, ◆ tree DFS-last (partition).",
        transform=ax.transAxes,
        fontsize=7,
        va="bottom",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _fig4_base_axes(*, map2d: "Map2D", title: str = "", show_axes: bool = True) -> tuple[Any, Any]:
    import matplotlib.pyplot as plt

    L = float(map2d.region_size)
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(1, 1, 1)
    if title:
        ax.set_title(title)
    ax.set_xlim(-5, L + 5)
    ax.set_ylim(-5, L + 5)
    ax.set_aspect("equal", "box")
    if show_axes:
        _fig4_style_axes(ax, L=L)
    else:
        ax.set_axis_off()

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
    return fig, ax


def _fig4_draw_sid_cells(
    *,
    ax: Any,
    graph: "GraphData",
    partition: "PartitionResult",
    sid: int,
    facecolor: Any,
    alpha: float = 0.20,
    zorder: Optional[float] = None,
) -> None:
    import matplotlib.pyplot as plt

    phi = partition.phi
    for i, sub in enumerate(graph.subregions):
        if int(phi[i]) != int(sid):
            continue
        kw: Dict[str, Any] = dict(
            facecolor=facecolor,
            edgecolor="black",
            linewidth=0.8,
            alpha=alpha,
        )
        if zorder is not None:
            kw["zorder"] = zorder
        rect = plt.Rectangle((sub.x_min, sub.y_min), sub.width(), sub.height(), **kw)
        ax.add_patch(rect)


def plot_fig4_b_branches(
    *,
    map2d: "Map2D",
    graph: "GraphData",
    partition: "PartitionResult",
    sid: int,
    cell_branches: Dict[int, List[object]],
    out_path: str | Path,
    r: float = 1.0,
    stc_macro_grid_step_factor: Optional[float] = None,
    stc_grid_phase_used: Optional[float] = None,
) -> None:
    """Fig.4(b): Subregions (partition cells) for one subgraph S_i."""
    import matplotlib.pyplot as plt

    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmap = plt.get_cmap("tab10")
    c = cmap(int(sid) % 10)
    fig, ax = _fig4_base_axes_bc(
        map2d=map2d,
        r=float(r),
        title="",
        stc_macro_grid_step_factor=stc_macro_grid_step_factor,
        stc_grid_phase_used=stc_grid_phase_used,
    )
    _fig4_draw_sid_cells(
        ax=ax,
        graph=graph,
        partition=partition,
        sid=sid,
        facecolor=c,
        alpha=0.18,
        zorder=2,
    )

    gray = "0.45"
    phi = partition.phi
    for cell_id, branches in cell_branches.items():
        if int(phi[int(cell_id)]) != int(sid):
            continue
        for br in branches:
            a = np.asarray(getattr(br, "a"), dtype=float).reshape(2)
            b = np.asarray(getattr(br, "b"), dtype=float).reshape(2)
            ax.plot(
                [a[0], b[0]],
                [a[1], b[1]],
                color=gray,
                linewidth=0.9,
                alpha=0.75,
                linestyle=":",
                zorder=4,
            )

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _fig4_coverage_squares_clipped_to_sid(
    *,
    cx: float,
    cy: float,
    half: float,
    graph: "GraphData",
    partition: "PartitionResult",
    sid: int,
    eps: float = 1e-9,
) -> List[tuple[float, float, float, float]]:
    """Intersection of one STC coverage square with each partition cell assigned to ``sid``: (x, y, w, h)."""
    ax, aX = cx - half, cx + half
    ay, aY = cy - half, cy + half
    out: List[tuple[float, float, float, float]] = []
    phi = partition.phi
    for i, sub in enumerate(graph.subregions):
        if int(phi[i]) != int(sid):
            continue
        ix0 = max(ax, float(sub.x_min))
        iy0 = max(ay, float(sub.y_min))
        ix1 = min(aX, float(sub.x_max))
        iy1 = min(aY, float(sub.y_max))
        if ix0 < ix1 - eps and iy0 < iy1 - eps:
            out.append((ix0, iy0, ix1 - ix0, iy1 - iy0))
    return out


def plot_fig4_c_tree(
    *,
    map2d: "Map2D",
    graph: "GraphData",
    partition: "PartitionResult",
    sid: int,
    cell_branches: Optional[Dict[int, List[object]]] = None,
    global_tree_edges_geom: List[tuple[np.ndarray, np.ndarray]],
    tree_vertices: Optional[np.ndarray] = None,
    portal_points: List[np.ndarray],
    mst_edges: List[tuple[int, int]],
    out_path: str | Path,
    show_mst_overlay: bool = False,
    show_portals: bool = False,
    show_scan_branches: bool = False,
    r: float = 1.0,
    grid_step_factor: float = 2.0,
    show_coverage_squares: bool = True,
    stc_grid_phase_used: Optional[float] = None,
) -> None:
    """Fig.4(c): STC spanning tree — blue tree edges, red nodes at cell centers; optional Eq.(3) scan branches.

    Red markers are STC lattice vertices (cell centers). Each vertex is the center of a coverage square of side
    ``grid_step_factor * r`` (default ``2r``, paper Fig.4(c)) when ``show_coverage_squares`` is True.
    Coverage patches are clipped to the union of partition cells for ``sid`` so the figure matches assigned
    territory (no false ``2r`` footprint into other subgraphs or free space).

    When ``stc_grid_phase_used`` is set, the background grid matches the STC fine lattice (same as Fig.4(d)).
    """
    import matplotlib.pyplot as plt

    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    blue = "tab:blue"
    red = "tab:red"

    cmap = plt.get_cmap("tab10")
    c = cmap(int(sid) % 10)
    stc_m = float(grid_step_factor) if stc_grid_phase_used is not None else None
    stc_phi = float(stc_grid_phase_used) if stc_grid_phase_used is not None else None
    fig, ax = _fig4_base_axes_bc(
        map2d=map2d,
        r=float(r),
        title="",
        stc_macro_grid_step_factor=stc_m,
        stc_grid_phase_used=stc_phi,
    )
    _fig4_draw_sid_cells(
        ax=ax,
        graph=graph,
        partition=partition,
        sid=sid,
        facecolor=c,
        alpha=0.12,
        zorder=2,
    )

    # Per-subregion outlines: multiple partition cells, one spanning tree.
    phi = partition.phi
    for i, sub in enumerate(graph.subregions):
        if int(phi[i]) != int(sid):
            continue
        outline = plt.Rectangle(
            (sub.x_min, sub.y_min),
            sub.width(),
            sub.height(),
            facecolor="none",
            edgecolor="black",
            linewidth=1.35,
            zorder=3,
        )
        ax.add_patch(outline)

    # STC comparison mode only: axis-aligned coverage cells centered on lattice vertices.
    V = np.asarray(tree_vertices, dtype=float) if tree_vertices is not None else np.zeros((0, 2), dtype=float)
    if show_coverage_squares and V.size > 0 and V.shape[0] > 0:
        L = float(grid_step_factor) * float(r)
        half = 0.5 * L
        cov_face = (0.75, 0.85, 1.0)
        for i in range(V.shape[0]):
            cx, cy = float(V[i, 0]), float(V[i, 1])
            clips = _fig4_coverage_squares_clipped_to_sid(
                cx=cx, cy=cy, half=half, graph=graph, partition=partition, sid=sid
            )
            if not clips:
                rect = plt.Rectangle(
                    (cx - half, cy - half),
                    L,
                    L,
                    facecolor=cov_face,
                    edgecolor="steelblue",
                    linewidth=0.55,
                    alpha=0.22,
                    zorder=3.2,
                )
                ax.add_patch(rect)
            else:
                for x0, y0, w, h in clips:
                    rect = plt.Rectangle(
                        (x0, y0),
                        w,
                        h,
                        facecolor=cov_face,
                        edgecolor="steelblue",
                        linewidth=0.55,
                        alpha=0.22,
                        zorder=3.2,
                    )
                    ax.add_patch(rect)

    # Optional Eq.(3) scan branches (muted; off by default for paper Fig.4(c)).
    if show_scan_branches and cell_branches is not None:
        gray = "0.45"
        for cell_id, branches in cell_branches.items():
            if int(partition.phi[int(cell_id)]) != int(sid):
                continue
            for br in branches:
                a = np.asarray(getattr(br, "a"), dtype=float).reshape(2)
                b = np.asarray(getattr(br, "b"), dtype=float).reshape(2)
                ax.plot(
                    [a[0], b[0]],
                    [a[1], b[1]],
                    color=gray,
                    linewidth=0.9,
                    alpha=0.75,
                    linestyle=":",
                    zorder=3.5,
                )

    # Spanning tree edges (blue, paper Fig.4(c)).
    for a, b in global_tree_edges_geom:
        a = np.asarray(a, dtype=float).reshape(2)
        b = np.asarray(b, dtype=float).reshape(2)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=blue, linewidth=2.2, alpha=0.95, zorder=4)

    # Red markers: STC lattice vertices if present, otherwise unique branch / connector vertices.
    if V.size > 0 and V.shape[0] > 0:
        marker_pts = V
    else:
        uniq: List[np.ndarray] = []
        for a, b in global_tree_edges_geom:
            for p in (a, b):
                p = np.asarray(p, dtype=float).reshape(2)
                if not any(np.linalg.norm(p - q) <= 1e-6 for q in uniq):
                    uniq.append(p.copy())
        marker_pts = np.asarray(uniq, dtype=float) if uniq else np.zeros((0, 2), dtype=float)
    if marker_pts.size > 0 and marker_pts.shape[0] > 0:
        ax.scatter(marker_pts[:, 0], marker_pts[:, 1], s=22, c=[red], edgecolors="k", linewidths=0.35, zorder=8)

    centers = graph.centers

    if show_mst_overlay:
        for u, v in mst_edges:
            p0 = centers[u]
            p1 = centers[v]
            ax.plot(
                [p0[0], p1[0]],
                [p0[1], p1[1]],
                color=red,
                linewidth=1.6,
                linestyle="--",
                alpha=0.7,
                zorder=5,
            )

    if show_portals and portal_points:
        xs = [float(p[0]) for p in portal_points]
        ys = [float(p[1]) for p in portal_points]
        ax.scatter(xs, ys, s=18, c=[red], edgecolors="k", linewidths=0.4, marker="o", zorder=7)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig4_d_trajectory(
    *,
    map2d: "Map2D",
    graph: "GraphData",
    partition: "PartitionResult",
    sid: int,
    trajectory_points: np.ndarray,
    out_path: str | Path,
    r: float = 1.0,
    macro_grid_step_factor: Optional[float] = None,
    grid_phase_used: Optional[float] = None,
) -> None:
    """Fig.4(d): closed STC trajectory for one subgraph (same axes as (b)(c): ``[0,L]×[0,L]``).

    Optional ``macro_grid_step_factor`` / ``grid_phase_used`` align the background grid with the STC lattice.
    """
    import matplotlib.pyplot as plt

    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmap = plt.get_cmap("tab10")
    c = cmap(int(sid) % 10)
    stc_m = float(macro_grid_step_factor) if macro_grid_step_factor is not None else None
    stc_phi = float(grid_phase_used) if grid_phase_used is not None else None
    fig, ax = _fig4_base_axes_bc(
        map2d=map2d,
        r=float(r),
        title="",
        stc_macro_grid_step_factor=stc_m,
        stc_grid_phase_used=stc_phi,
    )
    _fig4_draw_sid_cells(ax=ax, graph=graph, partition=partition, sid=sid, facecolor=c, alpha=0.10)

    pts = np.asarray(trajectory_points, dtype=float)
    if pts.size > 0:
        ax.plot(pts[:, 0], pts[:, 1], color="tab:red", linewidth=2.5, alpha=0.95)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig4_d_trajectories_combined(
    *,
    map2d: "Map2D",
    graph: "GraphData",
    partition: "PartitionResult",
    layers: List[Tuple[int, np.ndarray]],
    out_path: str | Path,
    r: float = 1.0,
) -> None:
    """Fig.4(d) — all UAVs on one map: obstacles, ``r``×``r`` grid, each subgraph's partition fill + STC loop.

    Per-UAV STC phases can differ; this panel uses the standard ``r``-anchored background grid. Use the
    per-``sid`` ``paper1_fig4d_traj_*_sid*.png`` exports for phase-aligned grids.
    """
    import matplotlib.pyplot as plt

    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmap = plt.get_cmap("tab10")
    fig, ax = _fig4_base_axes_bc(map2d=map2d, r=float(r), title="")

    for sid, _pts in layers:
        c = cmap(int(sid) % 10)
        _fig4_draw_sid_cells(
            ax=ax,
            graph=graph,
            partition=partition,
            sid=int(sid),
            facecolor=c,
            alpha=0.10,
            zorder=2 + int(sid),
        )

    for sid, pts in layers:
        c = cmap(int(sid) % 10)
        arr = np.asarray(pts, dtype=float)
        if arr.size > 0 and arr.shape[0] > 0:
            ax.plot(
                arr[:, 0],
                arr[:, 1],
                color=c,
                linewidth=2.2,
                alpha=0.95,
                zorder=10 + int(sid),
                label=f"USV {sid}",
            )

    _handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(loc="upper right", fontsize=8, framealpha=0.92)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
