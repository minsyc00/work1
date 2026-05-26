from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
from PIL import Image, ImageDraw

from .trajectory_generation import subgraph_visit_order


_TAB10 = [
    (31, 119, 180),
    (255, 127, 14),
    (44, 160, 44),
    (214, 39, 40),
    (148, 103, 189),
    (140, 86, 75),
    (227, 119, 194),
    (127, 127, 127),
    (188, 189, 34),
    (23, 190, 207),
]


def save_partition_plot_fallback(
    *,
    map2d: Any,
    graph: Any,
    partition: Any,
    k: int,
    seed: int,
    case_label: str,
    out_path: str | Path,
) -> str:
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img, draw, map_xy = _base_canvas(map2d=map2d, title=f"paper1 baseline partition | case={case_label}, k={k}, seed={seed}")

    phi = partition.phi
    for i, sub in enumerate(graph.subregions):
        sid = int(phi[i])
        color = _TAB10[sid % len(_TAB10)] + (56,)
        x0, y0 = map_xy(float(sub.x_min), float(sub.y_min))
        x1, y1 = map_xy(float(sub.x_max), float(sub.y_max))
        left, right = min(x0, x1), max(x0, x1)
        top, bottom = min(y0, y1), max(y0, y1)
        draw.rectangle([left, top, right, bottom], fill=color, outline=(0, 0, 0, 255), width=2)

    for sid in range(min(k, len(partition.tree_edges))):
        c = _TAB10[sid % len(_TAB10)] + (255,)
        for u, v in partition.tree_edges[sid]:
            p0 = graph.centers[int(u)]
            p1 = graph.centers[int(v)]
            draw.line([map_xy(float(p0[0]), float(p0[1])), map_xy(float(p1[0]), float(p1[1]))], fill=c, width=3)

    img.save(out_path)
    return str(out_path)


def save_trajectory_plot_fallback(
    *,
    map2d: Any,
    trajectories: list[Any],
    k: int,
    seed: int,
    case_label: str,
    out_path: str | Path,
    title_prefix: str = "paper1 baseline",
) -> str:
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img, draw, map_xy = _base_canvas(map2d=map2d, title=f"{title_prefix} | case={case_label}, k={k}, seed={seed}")
    for sid, tr in enumerate(trajectories[:k]):
        pts = np.asarray(tr.points, dtype=float)
        if pts.size == 0:
            continue
        c = _TAB10[sid % len(_TAB10)] + (255,)
        _draw_polyline(draw, pts, map_xy=map_xy, fill=c, width=3)
    img.save(out_path)
    return str(out_path)


def save_markers_plot_fallback(
    *,
    map2d: Any,
    graph: Any,
    partition: Any,
    trajectories: list[Any],
    k: int,
    seed: int,
    case_label: str,
    out_path: str | Path,
    close_tol: float = 1e-3,
) -> str:
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img, draw, map_xy = _base_canvas(
        map2d=map2d,
        title=f"paper1 baseline start/end | case={case_label}, k={k}, seed={seed}",
    )

    for sid, tr in enumerate(trajectories[:k]):
        pts = np.asarray(tr.points, dtype=float)
        if pts.size == 0:
            continue
        c = _TAB10[sid % len(_TAB10)] + (255,)
        _draw_polyline(draw, pts, map_xy=map_xy, fill=c, width=3)

        p0 = pts[0]
        if pts.shape[0] >= 3 and float(np.linalg.norm(pts[-1] - pts[0])) <= close_tol:
            p_end_open = pts[-2]
        elif pts.shape[0] >= 2:
            p_end_open = pts[-1]
        else:
            p_end_open = p0

        _draw_triangle(draw, map_xy(float(p0[0]), float(p0[1])), size=11, fill=c, direction="up")
        _draw_triangle(draw, map_xy(float(p_end_open[0]), float(p_end_open[1])), size=11, fill=c, direction="down")

        visit = subgraph_visit_order(partition, sid)
        if visit:
            root = graph.centers[int(visit[0])]
            last = graph.centers[int(visit[-1])]
            _draw_star(draw, map_xy(float(root[0]), float(root[1])), radius=11, fill=c)
            _draw_diamond(draw, map_xy(float(last[0]), float(last[1])), size=10, fill=c)

    img.save(out_path)
    return str(out_path)


def _base_canvas(*, map2d: Any, title: str, size: int = 1200, margin: int = 90):
    img = Image.new("RGBA", (size, size), (255, 255, 255, 255))
    draw = ImageDraw.Draw(img, "RGBA")
    L = float(map2d.region_size)
    span = max(L, 1e-9)
    scale = float(size - 2 * margin) / span

    def map_xy(x: float, y: float) -> tuple[int, int]:
        px = int(round(margin + x * scale))
        py = int(round(size - margin - y * scale))
        return px, py

    draw.text((20, 18), title, fill=(0, 0, 0, 255))
    left_top = map_xy(0.0, L)
    right_bottom = map_xy(L, 0.0)
    draw.rectangle([left_top, right_bottom], outline=(60, 60, 60, 255), width=2)

    for o in getattr(map2d, "obstacles", []):
        x0, y0 = map_xy(float(o.x_min), float(o.y_min))
        x1, y1 = map_xy(float(o.x_max), float(o.y_max))
        left, right = min(x0, x1), max(x0, x1)
        top, bottom = min(y0, y1), max(y0, y1)
        draw.rectangle([left, top, right, bottom], fill=(160, 160, 160, 180), outline=(120, 120, 120, 255), width=1)

    return img, draw, map_xy


def _draw_polyline(draw: ImageDraw.ImageDraw, pts: np.ndarray, *, map_xy, fill: tuple[int, int, int, int], width: int) -> None:
    coords = [map_xy(float(p[0]), float(p[1])) for p in pts]
    if len(coords) >= 2:
        draw.line(coords, fill=fill, width=width, joint="curve")


def _draw_triangle(
    draw: ImageDraw.ImageDraw,
    center: tuple[int, int],
    *,
    size: int,
    fill: tuple[int, int, int, int],
    direction: str,
) -> None:
    x, y = center
    if direction == "up":
        pts = [(x, y - size), (x - size, y + size), (x + size, y + size)]
    else:
        pts = [(x, y + size), (x - size, y - size), (x + size, y - size)]
    draw.polygon(pts, fill=fill, outline=(0, 0, 0, 255))


def _draw_diamond(draw: ImageDraw.ImageDraw, center: tuple[int, int], *, size: int, fill: tuple[int, int, int, int]) -> None:
    x, y = center
    pts = [(x, y - size), (x - size, y), (x, y + size), (x + size, y)]
    draw.polygon(pts, fill=fill, outline=(0, 0, 0, 255))


def _draw_star(draw: ImageDraw.ImageDraw, center: tuple[int, int], *, radius: int, fill: tuple[int, int, int, int]) -> None:
    x, y = center
    pts = [
        (x, y - radius),
        (x + int(0.25 * radius), y - int(0.25 * radius)),
        (x + radius, y),
        (x + int(0.25 * radius), y + int(0.25 * radius)),
        (x, y + radius),
        (x - int(0.25 * radius), y + int(0.25 * radius)),
        (x - radius, y),
        (x - int(0.25 * radius), y - int(0.25 * radius)),
    ]
    draw.polygon(pts, fill=fill, outline=(0, 0, 0, 255))
