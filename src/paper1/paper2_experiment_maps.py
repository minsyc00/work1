from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .polygon_cells import ConvexCell, polygon_area
from .polygon_convex_decomposition import decompose_polygon_vertex_edge


CaseId = Literal[1, 2, 3]


@dataclass(frozen=True)
class ROIRegion:
    """One original ROI polygon (possibly non-convex)."""

    id: int
    vertices: List[List[float]]  # CCW
    convex: bool
    decomposed_cell_ids: List[int]


@dataclass(frozen=True)
class Paper2ExperimentMap:
    """Polygonal ROI map for paper2 small-scale experiments."""

    case_id: int
    region_size: float
    seed: int
    depot_xy: Optional[List[float]]
    rois: List[ROIRegion]
    obstacles: List[ROIRegion]
    convex_cells: List[Dict[str, Any]]  # serialized ConvexCell-like dicts


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Monotone chain convex hull. Returns CCW hull without repeating first point."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] <= 3:
        return pts
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: List[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: List[np.ndarray] = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = np.vstack(lower[:-1] + upper[:-1])
    return hull


def _ensure_ccw(vertices: np.ndarray) -> np.ndarray:
    pts = np.asarray(vertices, dtype=float).reshape(-1, 2)
    if polygon_area(pts) <= 1e-12:
        return pts
    # polygon_area is absolute; use signed area heuristic by centroid triangulation
    x = pts[:, 0]
    y = pts[:, 1]
    signed = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return pts if signed > 0.0 else pts[::-1].copy()


def _random_convex_polygon(
    g: np.random.Generator,
    *,
    center: np.ndarray,
    scale: float,
    n_vertices: int,
    min_span: float,
) -> np.ndarray:
    # Sample points in a disc-ish cloud then hull them.
    pts = center.reshape(1, 2) + scale * g.normal(size=(max(n_vertices * 3, 12), 2))
    hull = _convex_hull(pts)
    if hull.shape[0] < 3:
        return hull
    # Downsample to target vertex count by picking evenly spaced hull vertices.
    if hull.shape[0] > n_vertices:
        idx = np.linspace(0, hull.shape[0] - 1, num=n_vertices, dtype=int)
        hull = hull[idx]
    hull = _ensure_ccw(hull)
    # Reject tiny polygons.
    span = float(np.max(hull[:, 0]) - np.min(hull[:, 0]) + np.max(hull[:, 1]) - np.min(hull[:, 1]))
    if span < min_span:
        hull = hull + (min_span - span) * 0.15
    return hull


def _make_nonconvex_by_denting(
    g: np.random.Generator,
    convex: np.ndarray,
    *,
    dent_strength: float = 0.45,
) -> np.ndarray:
    """Create a simple non-convex polygon by moving one vertex inward."""
    pts = _ensure_ccw(np.asarray(convex, dtype=float).reshape(-1, 2))
    if pts.shape[0] < 4:
        return pts
    i = int(g.integers(0, pts.shape[0]))
    prev = pts[(i - 1) % pts.shape[0]]
    cur = pts[i]
    nxt = pts[(i + 1) % pts.shape[0]]
    v1 = prev - cur
    v2 = nxt - cur
    n1 = v1 / max(float(np.linalg.norm(v1)), 1e-9)
    n2 = v2 / max(float(np.linalg.norm(v2)), 1e-9)
    bis = n1 + n2
    if float(np.linalg.norm(bis)) <= 1e-9:
        bis = np.array([-n1[1], n1[0]], dtype=float)
    bis = bis / max(float(np.linalg.norm(bis)), 1e-9)
    # Inward direction for CCW polygon is negative of outward normal-ish; use centroid pull.
    ctr = np.mean(pts, axis=0)
    inward = (ctr - cur)
    inward = inward / max(float(np.linalg.norm(inward)), 1e-9)
    direction = bis if float(np.dot(bis, inward)) > 0 else -bis
    edge_scale = min(float(np.linalg.norm(prev - cur)), float(np.linalg.norm(nxt - cur)))
    step = dent_strength * edge_scale
    pts[i] = cur + step * direction
    return _ensure_ccw(pts)


def _make_nonconvex_multi_dent(g: np.random.Generator, convex: np.ndarray, *, dents: int = 2) -> np.ndarray:
    pts = _ensure_ccw(np.asarray(convex, dtype=float).reshape(-1, 2))
    if pts.shape[0] < 6 or dents <= 1:
        return _make_nonconvex_by_denting(g, pts, dent_strength=float(g.uniform(0.40, 0.70)))
    idxs = list(range(pts.shape[0]))
    g.shuffle(idxs)
    out = pts
    for k in range(min(dents, 3)):
        # Rotate so the chosen index becomes a dent candidate (stable across successive dents).
        i = int(idxs[k] % out.shape[0])
        rot = np.roll(out, -i, axis=0)
        dented = _make_nonconvex_by_denting(g, rot, dent_strength=float(g.uniform(0.45, 0.75)))
        out = np.roll(dented, i, axis=0)
    return _ensure_ccw(out)


def _place_centers(
    g: np.random.Generator,
    *,
    region_size: float,
    n: int,
    margin: float,
) -> List[np.ndarray]:
    """Poisson-ish dart throwing to avoid heavy overlap."""
    L = float(region_size)
    out: List[np.ndarray] = []
    tries = 0
    while len(out) < n and tries < 5000:
        tries += 1
        p = np.array(
            [g.uniform(margin, L - margin), g.uniform(margin, L - margin)],
            dtype=float,
        )
        if not out:
            out.append(p)
            continue
        if min(float(np.linalg.norm(p - q)) for q in out) >= 0.12 * L / max(1.0, np.sqrt(n)):
            out.append(p)
    if len(out) < n:
        # Fallback: fill remaining with random points (still within margin).
        while len(out) < n:
            out.append(
                np.array([g.uniform(margin, L - margin), g.uniform(margin, L - margin)], dtype=float)
            )
    return out


def _cross(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _on_segment(a: np.ndarray, b: np.ndarray, p: np.ndarray, eps: float = 1e-9) -> bool:
    if abs(_cross(a, b, p)) > eps:
        return False
    return (
        min(float(a[0]), float(b[0])) - eps <= float(p[0]) <= max(float(a[0]), float(b[0])) + eps
        and min(float(a[1]), float(b[1])) - eps <= float(p[1]) <= max(float(a[1]), float(b[1])) + eps
    )


def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, eps: float = 1e-9) -> bool:
    o1 = _cross(a, b, c)
    o2 = _cross(a, b, d)
    o3 = _cross(c, d, a)
    o4 = _cross(c, d, b)
    if (o1 > eps and o2 < -eps or o1 < -eps and o2 > eps) and (o3 > eps and o4 < -eps or o3 < -eps and o4 > eps):
        return True
    return (
        _on_segment(a, b, c, eps)
        or _on_segment(a, b, d, eps)
        or _on_segment(c, d, a, eps)
        or _on_segment(c, d, b, eps)
    )


def _point_in_polygon(point: np.ndarray, poly: np.ndarray, eps: float = 1e-9) -> bool:
    p = np.asarray(point, dtype=float).reshape(2)
    pts = np.asarray(poly, dtype=float).reshape(-1, 2)
    wn = 0
    n = pts.shape[0]
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        if _on_segment(a, b, p, eps):
            return True
        if float(a[1]) <= float(p[1]):
            if float(b[1]) > float(p[1]) and _cross(a, b, p) > eps:
                wn += 1
        else:
            if float(b[1]) <= float(p[1]) and _cross(a, b, p) < -eps:
                wn -= 1
    return wn != 0


def _bbox(poly: np.ndarray) -> tuple[float, float, float, float]:
    pts = np.asarray(poly, dtype=float).reshape(-1, 2)
    return (
        float(np.min(pts[:, 0])),
        float(np.max(pts[:, 0])),
        float(np.min(pts[:, 1])),
        float(np.max(pts[:, 1])),
    )


def _bbox_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 0.0) -> bool:
    return not (a[1] + pad < b[0] or b[1] + pad < a[0] or a[3] + pad < b[2] or b[3] + pad < a[2])


def _polygons_overlap(poly_a: np.ndarray, poly_b: np.ndarray, eps: float = 1e-9) -> bool:
    a = np.asarray(poly_a, dtype=float).reshape(-1, 2)
    b = np.asarray(poly_b, dtype=float).reshape(-1, 2)
    if not _bbox_overlap(_bbox(a), _bbox(b)):
        return False
    for i in range(a.shape[0]):
        a0 = a[i]
        a1 = a[(i + 1) % a.shape[0]]
        for j in range(b.shape[0]):
            b0 = b[j]
            b1 = b[(j + 1) % b.shape[0]]
            if _segments_intersect(a0, a1, b0, b1, eps):
                return True
    # Containment check (no edge crossing but one polygon inside another)
    if _point_in_polygon(a[0], b, eps) or _point_in_polygon(b[0], a, eps):
        return True
    return False


def build_case_map(
    case_id: CaseId,
    *,
    region_size: float,
    seed: int,
) -> Paper2ExperimentMap:
    """Generate synthetic ROI maps matching the paper's small-scale case counts.

    - Case 1: 5 ROIs = 3 convex + 2 non-convex
    - Case 2: 6 ROIs = 6 non-convex
    - Case 3: 20 ROIs = 11 convex + 9 non-convex; each non-convex decomposes to 2-4 convex parts

    Notes:
    - The paper does not publish exact ROI vertices in the PDF; this generator is deterministic given seed
      and matches the reported convex/non-convex counts and decomposition scale.
    """
    if int(case_id) == 1:
        n_convex, n_nonconvex = 3, 2
    elif int(case_id) == 2:
        n_convex, n_nonconvex = 0, 6
    else:
        n_convex, n_nonconvex = 11, 9

    base_seed = seed + 1000 * int(case_id)
    g = _rng(base_seed)
    L = float(region_size)
    depot = None

    total_rois = n_convex + n_nonconvex

    rois: List[ROIRegion] = []
    obstacles: List[ROIRegion] = []
    convex_cells: List[ConvexCell] = []
    cell_id = 0

    # Mix convex/nonconvex across centers for visual variety.
    flags = ([True] * n_convex) + ([False] * n_nonconvex)
    g.shuffle(flags)

    accepted_polys: List[np.ndarray] = []
    for ridx, is_convex in enumerate(flags):
        accepted = False
        for _attempt in range(420):
            n_vertices = int(g.integers(5, 9)) if is_convex else int(g.integers(7, 11))
            base_scale = 0.055 * L if int(case_id) < 3 else 0.035 * L
            # Adaptive shrink + small center jitter when placement gets tight.
            shrink = 1.0
            if _attempt > 120:
                shrink = 0.90
            if _attempt > 220:
                shrink = 0.78
            if _attempt > 320:
                shrink = 0.68
            # Re-sample center each attempt to satisfy strict non-overlap constraints.
            c_base = np.array(
                [g.uniform(0.14 * L, 0.86 * L), g.uniform(0.14 * L, 0.86 * L)],
                dtype=float,
            )
            if accepted_polys:
                # Keep reasonable spacing from existing ROI centroids.
                prev_ctrs = [np.mean(p, axis=0) for p in accepted_polys]
                if min(float(np.linalg.norm(c_base - c)) for c in prev_ctrs) < 0.08 * L:
                    continue
            jitter = np.zeros((2,), dtype=float)
            if _attempt > 150:
                jitter = g.normal(scale=0.02 * L, size=(2,))
            c_use = np.clip(c_base + jitter, 0.10 * L, 0.90 * L)
            scale = base_scale * shrink
            poly = _random_convex_polygon(g, center=c_use, scale=scale, n_vertices=n_vertices, min_span=0.02 * L)
            if not is_convex:
                # For Case 3, force non-convex polygons that decompose into 2-4 convex parts.
                if int(case_id) == 3:
                    best_poly = None
                    best_parts = None
                    for _ in range(12):
                        base = _random_convex_polygon(
                            g,
                            center=c_use,
                            scale=0.040 * L,
                            n_vertices=int(g.integers(9, 14)),
                            min_span=0.03 * L,
                        )
                        cand = _make_nonconvex_multi_dent(g, base, dents=int(g.integers(2, 4)))
                        parts = decompose_polygon_vertex_edge(
                            cand,
                            start_cell_id=cell_id,
                            source_tag=f"paper2_case{int(case_id)}_nonconvex",
                        )
                        if 2 <= len(parts) <= 4:
                            best_poly, best_parts = cand, parts
                            break
                        if best_parts is None or len(parts) > len(best_parts):
                            best_poly, best_parts = cand, parts
                    poly = best_poly if best_poly is not None else _make_nonconvex_by_denting(g, poly, dent_strength=0.65)
                else:
                    poly = _make_nonconvex_by_denting(g, poly, dent_strength=float(g.uniform(0.35, 0.55)))

            poly = _ensure_ccw(poly)
            if poly.shape[0] < 3 or polygon_area(poly) <= 1e-6:
                continue
            # Keep polygons inside map with a small margin.
            x0, x1, y0, y1 = _bbox(poly)
            if x0 < 0.01 * L or y0 < 0.01 * L or x1 > 0.99 * L or y1 > 0.99 * L:
                continue
            if any(_polygons_overlap(poly, prev) for prev in accepted_polys):
                continue

            roi_cell_ids: List[int] = []
            if is_convex:
                c = ConvexCell.from_vertices(cell_id, poly, source_tag=f"paper2_case{int(case_id)}_convex")
                convex_cells.append(c)
                roi_cell_ids.append(int(cell_id))
                cell_id += 1
            else:
                parts = decompose_polygon_vertex_edge(poly, start_cell_id=cell_id, source_tag=f"paper2_case{int(case_id)}_nonconvex")
                if int(case_id) == 3:
                    if len(parts) < 2:
                        continue
                    if len(parts) > 4:
                        parts = parts[:4]
                for p in parts:
                    convex_cells.append(p)
                    roi_cell_ids.append(int(p.id))
                cell_id = max(cell_id, 1 + max(int(p.id) for p in parts)) if parts else cell_id

            rois.append(
                ROIRegion(
                    id=int(ridx),
                    vertices=[[float(x), float(y)] for x, y in np.asarray(poly, dtype=float)],
                    convex=bool(is_convex),
                    decomposed_cell_ids=roi_cell_ids,
                )
            )
            accepted_polys.append(np.asarray(poly, dtype=float))
            accepted = True
            break
        if not accepted:
            raise RuntimeError(
                f"Failed to place non-overlapping polygon for case {case_id}, roi {ridx}; "
                "try a different seed or larger region size."
            )

    # Serialize ConvexCell list.
    cells_out: List[Dict[str, Any]] = []
    for c in convex_cells:
        cells_out.append(
            {
                "id": int(c.id),
                "vertices": [[float(x), float(y)] for x, y in np.asarray(c.vertices, dtype=float)],
                "centroid": [float(c.centroid[0]), float(c.centroid[1])],
                "area": float(c.area),
                "source_tag": str(c.source_tag),
            }
        )

    return Paper2ExperimentMap(
        case_id=int(case_id),
        region_size=float(region_size),
        seed=int(seed),
        depot_xy=depot,
        rois=list(rois),
        obstacles=list(obstacles),
        convex_cells=cells_out,
    )


def invert_map(m: Paper2ExperimentMap) -> Paper2ExperimentMap:
    """Swap semantics: original ROIs become obstacles; the full square becomes the only ROI.

    This matches: "original obstacle area becomes feasible, original feasible becomes obstacle"
    when the ROI set is interpreted as feasible task area inside a square workspace.
    """
    L = float(m.region_size)
    square = ROIRegion(
        id=0,
        vertices=[[0.0, 0.0], [L, 0.0], [L, L], [0.0, L]],
        convex=True,
        decomposed_cell_ids=[],
    )
    obs = [
        ROIRegion(
            id=int(r.id),
            vertices=[list(v) for v in r.vertices],
            convex=bool(r.convex),
            decomposed_cell_ids=list(r.decomposed_cell_ids),
        )
        for r in m.rois
    ]
    return Paper2ExperimentMap(
        case_id=int(m.case_id),
        region_size=float(m.region_size),
        seed=int(m.seed),
        depot_xy=None,
        rois=[square],
        obstacles=obs,
        convex_cells=list(m.convex_cells),
    )


def _plot_map(m: Paper2ExperimentMap, out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon as MplPolygon
    except Exception:
        return
    L = float(m.region_size)
    fig = plt.figure(figsize=(6.5, 6.5))
    ax = fig.add_subplot(1, 1, 1)
    ax.set_title(f"paper2 experiment map | case={m.case_id} | ROIs={len(m.rois)}")
    ax.set_xlim(-0.05 * L, 1.05 * L)
    ax.set_ylim(-0.05 * L, 1.05 * L)
    ax.set_aspect("equal", "box")
    ax.grid(True, linewidth=0.4, alpha=0.35)
    cmap = plt.get_cmap("tab20")
    # Obstacles (if any): draw solid gray.
    for obs in getattr(m, "obstacles", []):
        pts = np.asarray(obs.vertices, dtype=float).reshape(-1, 2)
        poly = MplPolygon(pts, closed=True, facecolor="0.55", edgecolor="0.2", linewidth=1.0, alpha=0.65)
        ax.add_patch(poly)

    for i, roi in enumerate(m.rois):
        pts = np.asarray(roi.vertices, dtype=float).reshape(-1, 2)
        face = cmap(i % 20)
        poly = MplPolygon(pts, closed=True, facecolor=face, edgecolor="black", linewidth=1.0, alpha=0.25)
        ax.add_patch(poly)
        ctr = np.mean(pts, axis=0)
        ax.text(float(ctr[0]), float(ctr[1]), f"R{i}", fontsize=8, ha="center", va="center", color="0.2")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Generate synthetic paper2 small-scale experiment maps (polygon ROIs).")
    p.add_argument("--out-dir", type=str, default="paper2_experiment_maps", help="Output directory for JSON/PNG.")
    p.add_argument("--region-size", type=float, default=300.0, help="Square region size L (meters, arbitrary units).")
    p.add_argument(
        "--case-sizes",
        type=str,
        default=None,
        help="Optional comma-separated L for case1,case2,case3 (e.g. 400,600,1000). Overrides --region-size.",
    )
    p.add_argument("--seed", type=int, default=0, help="Random seed (deterministic).")
    p.add_argument("--invert", action="store_true", help="Swap ROI vs obstacle semantics and export *_inverted.*")
    args = p.parse_args(list(argv) if argv is not None else None)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.case_sizes:
        items = [x.strip() for x in str(args.case_sizes).split(",") if x.strip()]
        if len(items) != 3:
            raise SystemExit("--case-sizes must provide exactly 3 values: case1,case2,case3")
        case_sizes = {1: float(items[0]), 2: float(items[1]), 3: float(items[2])}
    else:
        case_sizes = {1: float(args.region_size), 2: float(args.region_size), 3: float(args.region_size)}

    for cid in (1, 2, 3):
        L = float(case_sizes[cid])
        m0 = build_case_map(cid, region_size=L, seed=int(args.seed))
        m = invert_map(m0) if bool(args.invert) else m0
        suffix = "_inverted" if bool(args.invert) else ""
        json_path = out_dir / f"paper2_case{cid}_L{int(L)}_seed{int(args.seed)}{suffix}.json"
        png_path = out_dir / f"paper2_case{cid}_L{int(L)}_seed{int(args.seed)}{suffix}.png"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(asdict(m), f, ensure_ascii=False, indent=2)
        _plot_map(m, png_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

