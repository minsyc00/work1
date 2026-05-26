from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class ObstacleRect:
    """Axis-aligned rectangular obstacle."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min


@dataclass(frozen=True)
class ObstaclePolygon:
    """Simple polygon obstacle loaded from deterministic map JSON."""

    vertices: np.ndarray

    @property
    def x_min(self) -> float:
        pts = np.asarray(self.vertices, dtype=float).reshape(-1, 2)
        return float(np.min(pts[:, 0]))

    @property
    def y_min(self) -> float:
        pts = np.asarray(self.vertices, dtype=float).reshape(-1, 2)
        return float(np.min(pts[:, 1]))

    @property
    def x_max(self) -> float:
        pts = np.asarray(self.vertices, dtype=float).reshape(-1, 2)
        return float(np.max(pts[:, 0]))

    @property
    def y_max(self) -> float:
        pts = np.asarray(self.vertices, dtype=float).reshape(-1, 2)
        return float(np.max(pts[:, 1]))

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min


@dataclass(frozen=True)
class Map2D:
    region_size: float
    obstacles: List[ObstacleRect | ObstaclePolygon]


def _clean_polygon_vertices(vertices: Any, *, eps: float = 1e-9) -> np.ndarray:
    pts = np.asarray(vertices, dtype=float).reshape(-1, 2)
    if pts.shape[0] == 0:
        return pts
    out: List[np.ndarray] = []
    for p in pts:
        if not out or float(np.linalg.norm(p - out[-1])) > eps:
            out.append(np.asarray(p, dtype=float))
    if len(out) > 1 and float(np.linalg.norm(out[0] - out[-1])) <= eps:
        out.pop()
    return np.asarray(out, dtype=float).reshape(-1, 2)


def obstacle_vertices(obstacle: ObstacleRect | ObstaclePolygon | Any) -> np.ndarray:
    if isinstance(obstacle, ObstaclePolygon):
        return np.asarray(obstacle.vertices, dtype=float).reshape(-1, 2)
    if isinstance(obstacle, ObstacleRect):
        return np.array(
            [
                [float(obstacle.x_min), float(obstacle.y_min)],
                [float(obstacle.x_max), float(obstacle.y_min)],
                [float(obstacle.x_max), float(obstacle.y_max)],
                [float(obstacle.x_min), float(obstacle.y_max)],
            ],
            dtype=float,
        )
    if hasattr(obstacle, "vertices"):
        return np.asarray(getattr(obstacle, "vertices"), dtype=float).reshape(-1, 2)
    return np.array(
        [
            [float(getattr(obstacle, "x_min")), float(getattr(obstacle, "y_min"))],
            [float(getattr(obstacle, "x_max")), float(getattr(obstacle, "y_min"))],
            [float(getattr(obstacle, "x_max")), float(getattr(obstacle, "y_max"))],
            [float(getattr(obstacle, "x_min")), float(getattr(obstacle, "y_max"))],
        ],
        dtype=float,
    )


def generate_random_obstacles(
    *,
    region_size: float,
    num_obstacles: int,
    min_size: float,
    max_size: float,
    seed: int,
    margin: float = 5.0,
    boundary_snap_step: Optional[float] = None,
) -> List[ObstacleRect]:
    """Generate non-overlapping axis-aligned rectangle obstacles.

    This is a pragmatic approximation of the paper’s different obstacle
    size/density cases; downstream decomposition only relies on obstacle
    geometry.
    """
    rng = np.random.default_rng(seed)
    obstacles: List[ObstacleRect] = []

    # Adaptive inset: default margin targets large regions (e.g. 250 m). For small
    # region_size, cap inset at 10% side length so multiple obstacles can still fit.
    m_cap = max(region_size * 0.1, 0.0)
    m_eff = min(
        float(margin),
        m_cap,
        max(0.0, (region_size - max_size) / 2.0 - 1e-6),
    )
    inner = region_size - 2.0 * m_eff
    max_wh = min(float(max_size), max(0.0, inner - 1e-9))
    min_wh = min(float(min_size), max_wh)
    if max_wh <= 0.0 or min_wh > max_wh:
        raise ValueError(
            f"region_size={region_size} cannot fit obstacles min_size={min_size}, max_size={max_size} "
            f"with inset≈{m_eff:.3g}; use a larger region, smaller obstacles, or fewer obstacles."
        )

    g = float(boundary_snap_step) if boundary_snap_step is not None and boundary_snap_step > 0 else None

    # Simple rejection sampling with overlap checks (small regions need more tries).
    tries = 0
    max_tries = int(num_obstacles * (2000 if region_size < 80.0 else 200))
    while len(obstacles) < num_obstacles and tries < max_tries:
        tries += 1

        if g is not None:
            nx = int(round(region_size / g + 1e-9))
            if nx < 1:
                raise ValueError(f"region_size={region_size} too small for boundary_snap_step={g}")
            m_idx = max(0, int(np.ceil(m_eff / g - 1e-9)))
            min_c = max(1, int(np.ceil(min_wh / g - 1e-9)))
            max_c = int(np.floor(max_wh / g + 1e-9))
            max_c = max(min_c, max_c)
            wi = int(rng.integers(min_c, max_c + 1))
            hi = int(rng.integers(min_c, max_c + 1))
            if nx - 2 * m_idx < wi or nx - 2 * m_idx < hi:
                continue
            x_lo, x_hi = m_idx, nx - m_idx - wi
            y_lo, y_hi = m_idx, nx - m_idx - hi
            if x_lo > x_hi or y_lo > y_hi:
                continue
            xi = int(rng.integers(x_lo, x_hi + 1))
            yi = int(rng.integers(y_lo, y_hi + 1))
            x_min = float(xi * g)
            y_min = float(yi * g)
            w = float(wi * g)
            h = float(hi * g)
        else:
            w = float(rng.uniform(min_wh, max_wh))
            h = float(rng.uniform(min_wh, max_wh))
            x_min = float(rng.uniform(m_eff, region_size - m_eff - w))
            y_min = float(rng.uniform(m_eff, region_size - m_eff - h))

        x_max = x_min + w
        y_max = y_min + h

        cand = ObstacleRect(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)
        if any(_rects_overlap(cand, o) for o in obstacles):
            continue
        obstacles.append(cand)

    if len(obstacles) < num_obstacles:
        raise RuntimeError(
            f"Failed to place all obstacles: placed={len(obstacles)}, target={num_obstacles}"
        )
    return obstacles


def _rects_overlap(a: ObstacleRect, b: ObstacleRect) -> bool:
    # Strict overlap (touching edges is allowed).
    if a.x_max <= b.x_min or b.x_max <= a.x_min:
        return False
    if a.y_max <= b.y_min or b.y_max <= a.y_min:
        return False
    return True


def generate_map_2d(
    *,
    region_size: float,
    num_obstacles: int,
    min_size: float,
    max_size: float,
    seed: int,
    boundary_snap_step: Optional[float] = None,
) -> Map2D:
    obstacles = generate_random_obstacles(
        region_size=region_size,
        num_obstacles=num_obstacles,
        min_size=min_size,
        max_size=max_size,
        seed=seed,
        boundary_snap_step=boundary_snap_step,
    )
    return Map2D(region_size=float(region_size), obstacles=obstacles)


def load_map_2d_from_json(path: str) -> Map2D:
    """Load a deterministic map definition from a JSON file."""
    payload: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Map JSON root must be an object: {path}")

    region_size_raw = payload.get("region_size")
    obstacles_raw = payload.get("obstacles", [])
    if region_size_raw is None:
        raise ValueError(f"Map JSON missing region_size: {path}")
    if not isinstance(obstacles_raw, list):
        raise ValueError(f"Map JSON obstacles must be a list: {path}")

    region_size = float(region_size_raw)
    obstacles: List[ObstacleRect | ObstaclePolygon] = []
    for idx, item in enumerate(obstacles_raw):
        if not isinstance(item, dict):
            raise ValueError(f"Obstacle #{idx} must be an object in {path}")
        if "vertices" in item:
            pts = _clean_polygon_vertices(item["vertices"])
            if pts.shape[0] < 3:
                raise ValueError(f"Obstacle #{idx} must have at least 3 polygon vertices in {path}")
            if not np.all(np.isfinite(pts)):
                raise ValueError(f"Obstacle #{idx} polygon contains non-finite coordinates in {path}")
            obstacles.append(ObstaclePolygon(vertices=pts))
            continue
        try:
            obs = ObstacleRect(
                x_min=float(item["x_min"]),
                y_min=float(item["y_min"]),
                x_max=float(item["x_max"]),
                y_max=float(item["y_max"]),
            )
        except KeyError as exc:
            raise ValueError(f"Obstacle #{idx} missing field {exc.args[0]} in {path}") from exc
        if obs.x_min >= obs.x_max or obs.y_min >= obs.y_max:
            raise ValueError(f"Obstacle #{idx} has invalid bounds in {path}")
        obstacles.append(obs)

    return Map2D(region_size=region_size, obstacles=obstacles)

