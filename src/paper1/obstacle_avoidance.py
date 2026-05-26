from __future__ import annotations

import heapq
from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ObstaclePolygon:
    """Simple polygon obstacle used by the transfer planner.

    Current maps provide axis-aligned rectangles, but this representation is
    intentionally polygonal so later shoreline/land obstacles can use arbitrary
    simple polygons without changing the transfer planner interface.
    """

    vertices: np.ndarray


@dataclass(frozen=True)
class AvoidanceConfig:
    inflation: float = 0.5
    grid_resolution: float = 1.0
    sample_ds: float = 0.5
    bounds_padding: float = 0.0
    heading_bins: int = 24
    primitive_step_m: float = 0.75
    max_expansions: int = 6000
    astar_max_expansions: int = 6000
    candidate_budget: int = 2
    family_early_stop: bool = True
    portal_enabled: bool = True
    portal_candidate_limit: int = 1
    portal_endpoint_margin_m: float = 1.0
    orbit_reorientation_enabled: bool = True
    orbit_coarse_to_fine: bool = True
    orbit_coarse_sweep_step_rad: float = np.pi / 6.0
    orbit_max_sweep_rad: float = 2.0 * np.pi
    orbit_sweep_step_rad: float = np.pi / 12.0
    orbit_max_trials_per_direction: int = 1
    orbit_candidate_limit: int = 2
    precomputed_occupancy_enabled: bool = True
    los_cache_enabled: bool = True


@dataclass(frozen=True)
class TransferCandidatePath:
    path: np.ndarray
    source: str
    portal_point: Optional[np.ndarray] = None
    portal_clearance_m: float = float("inf")
    guide_generation_stage: str = "direct"
    orbit_used: bool = False
    orbit_direction: Optional[str] = None
    orbit_center: Optional[np.ndarray] = None
    orbit_sweep_rad: float = 0.0
    orbit_base_source: str = "none"
    orbit_prefix_end_index: Optional[int] = None


@dataclass(frozen=True)
class TransferSearchPolicy:
    family_order: Tuple[str, ...] = ("direct", "se2", "portal", "astar", "orbit")
    early_stop: bool = True
    max_candidates_per_family: int = 1
    allow_portal: bool = True
    allow_astar: bool = True
    allow_orbit: bool = False
    orbit_requires_failure: bool = False
    orbit_short_turn_only: bool = False


@dataclass(frozen=True)
class PathClearanceReport:
    raw_collision: bool
    inflated_collision: bool
    min_raw_clearance_m: float
    min_inflated_clearance_m: float


@dataclass
class ObstacleQueryCache:
    obstacle_signature: tuple[object, ...]
    bounds: tuple[float, float, float, float]
    inflation: float
    resolution: float
    nx: int
    ny: int
    occupancy_grid: np.ndarray
    point_blocked_cache: Dict[tuple[int, int], bool] = field(default_factory=dict)
    los_cache: Dict[tuple[int, int, int, int], bool] = field(default_factory=dict)
    occupancy_cache_hits: int = 0
    los_cache_hits: int = 0

    def to_idx(self, point: np.ndarray) -> tuple[int, int]:
        p = np.asarray(point, dtype=float).reshape(2)
        xmin, xmax, ymin, ymax = (float(v) for v in self.bounds)
        ix = int(round((float(p[0]) - xmin) / max(float(self.resolution), 1e-6)))
        iy = int(round((float(p[1]) - ymin) / max(float(self.resolution), 1e-6)))
        return min(max(ix, 0), int(self.nx) - 1), min(max(iy, 0), int(self.ny) - 1)

    def to_point(self, idx: tuple[int, int]) -> np.ndarray:
        ix, iy = idx
        xmin, _xmax, ymin, _ymax = (float(v) for v in self.bounds)
        return np.array(
            [
                xmin + int(ix) * float(self.resolution),
                ymin + int(iy) * float(self.resolution),
            ],
            dtype=float,
        )

    def contains_point(self, point: np.ndarray, *, margin: float = 0.0) -> bool:
        p = np.asarray(point, dtype=float).reshape(2)
        xmin, xmax, ymin, ymax = (float(v) for v in self.bounds)
        eps = max(float(margin), 0.0)
        return bool(
            xmin - eps <= float(p[0]) <= xmax + eps
            and ymin - eps <= float(p[1]) <= ymax + eps
        )


def obstacle_to_polygon(obstacle: object) -> ObstaclePolygon:
    if isinstance(obstacle, ObstaclePolygon):
        return obstacle
    if hasattr(obstacle, "vertices"):
        pts = np.asarray(getattr(obstacle, "vertices"), dtype=float).reshape(-1, 2)
        return ObstaclePolygon(_clean_polygon(pts))
    if all(hasattr(obstacle, attr) for attr in ("x_min", "y_min", "x_max", "y_max")):
        x0 = float(getattr(obstacle, "x_min"))
        y0 = float(getattr(obstacle, "y_min"))
        x1 = float(getattr(obstacle, "x_max"))
        y1 = float(getattr(obstacle, "y_max"))
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
        return ObstaclePolygon(pts)
    pts = np.asarray(obstacle, dtype=float).reshape(-1, 2)
    return ObstaclePolygon(_clean_polygon(pts))


def obstacles_to_polygons(obstacles: Optional[Iterable[object]]) -> List[ObstaclePolygon]:
    if obstacles is None:
        return []
    out: List[ObstaclePolygon] = []
    for obstacle in obstacles:
        poly = obstacle_to_polygon(obstacle)
        if poly.vertices.shape[0] >= 3:
            out.append(poly)
    return out


def _obstacle_signature(
    obstacles: Sequence[ObstaclePolygon],
    *,
    bounds: tuple[float, float, float, float],
    resolution: float,
    inflation: float,
) -> tuple[object, ...]:
    verts_sig = tuple(
        tuple(int(round(float(v) * 1e6)) for v in np.asarray(obs.vertices, dtype=float).reshape(-1))
        for obs in obstacles
    )
    return (
        tuple(int(round(float(v) * 1e6)) for v in bounds),
        int(round(float(resolution) * 1e6)),
        int(round(float(inflation) * 1e6)),
        verts_sig,
    )


def build_obstacle_query_cache(
    obstacles: Optional[Iterable[object]],
    *,
    bounds: tuple[float, float, float, float],
    config: AvoidanceConfig,
) -> Optional[ObstacleQueryCache]:
    polys = obstacles_to_polygons(obstacles)
    if not polys:
        return None
    res = max(float(config.grid_resolution), 1e-3)
    xmin, xmax, ymin, ymax = (float(v) for v in bounds)
    nx = max(2, int(np.ceil((xmax - xmin) / res)) + 1)
    ny = max(2, int(np.ceil((ymax - ymin) / res)) + 1)
    occupancy = np.zeros((nx, ny), dtype=bool)
    inflation = max(float(config.inflation), 0.0)
    for ix in range(nx):
        x = xmin + ix * res
        for iy in range(ny):
            y = ymin + iy * res
            occupancy[ix, iy] = point_blocked(
                np.array([x, y], dtype=float),
                polys,
                inflation=inflation,
                query_cache=None,
            )
    return ObstacleQueryCache(
        obstacle_signature=_obstacle_signature(
            polys,
            bounds=bounds,
            resolution=res,
            inflation=inflation,
        ),
        bounds=(xmin, xmax, ymin, ymax),
        inflation=inflation,
        resolution=res,
        nx=nx,
        ny=ny,
        occupancy_grid=occupancy,
    )


def _normalized_los_key(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int, int, int]:
    if a <= b:
        return int(a[0]), int(a[1]), int(b[0]), int(b[1])
    return int(b[0]), int(b[1]), int(a[0]), int(a[1])


def _occupancy_from_cache(point: np.ndarray, query_cache: ObstacleQueryCache) -> bool:
    idx = query_cache.to_idx(point)
    cached = query_cache.point_blocked_cache.get(idx)
    if cached is not None:
        query_cache.occupancy_cache_hits += 1
        return bool(cached)
    blocked = bool(query_cache.occupancy_grid[idx[0], idx[1]])
    query_cache.point_blocked_cache[idx] = blocked
    return blocked


def _grid_line_indices(
    start_idx: tuple[int, int],
    goal_idx: tuple[int, int],
    *,
    nx: int,
    ny: int,
) -> List[tuple[int, int]]:
    x0, y0 = int(start_idx[0]), int(start_idx[1])
    x1, y1 = int(goal_idx[0]), int(goal_idx[1])
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    seen: set[tuple[int, int]] = set()
    out: List[tuple[int, int]] = []
    for k in range(steps + 1):
        frac = float(k) / float(steps)
        xf = float(x0) + (float(x1) - float(x0)) * frac
        yf = float(y0) + (float(y1) - float(y0)) * frac
        ix_candidates = {int(np.floor(xf)), int(np.ceil(xf))}
        iy_candidates = {int(np.floor(yf)), int(np.ceil(yf))}
        for ix in ix_candidates:
            for iy in iy_candidates:
                if 0 <= ix < int(nx) and 0 <= iy < int(ny):
                    idx = (int(ix), int(iy))
                    if idx not in seen:
                        seen.add(idx)
                        out.append(idx)
    return out


def _segment_collides_geometry(
    a: np.ndarray,
    b: np.ndarray,
    obstacles: Sequence[ObstaclePolygon],
    *,
    inflation: float,
    sample_ds: float,
) -> bool:
    p0 = np.asarray(a, dtype=float).reshape(2)
    p1 = np.asarray(b, dtype=float).reshape(2)
    if point_blocked(p0, obstacles, inflation=inflation, query_cache=None) or point_blocked(
        p1,
        obstacles,
        inflation=inflation,
        query_cache=None,
    ):
        return True
    for obs in obstacles:
        verts = np.asarray(obs.vertices, dtype=float).reshape(-1, 2)
        for c, d in zip(verts, np.roll(verts, -1, axis=0)):
            if _segments_intersect(p0, p1, c, d):
                return True
    dist = float(np.linalg.norm(p1 - p0))
    n = max(1, int(np.ceil(dist / max(float(sample_ds), 1e-6))))
    for i in range(1, n):
        p = p0 + (p1 - p0) * (i / n)
        if point_blocked(p, obstacles, inflation=inflation, query_cache=None):
            return True
    return False


def _segment_collides_with_los_cache(
    a: np.ndarray,
    b: np.ndarray,
    obstacles: Sequence[ObstaclePolygon],
    *,
    inflation: float,
    sample_ds: float,
    query_cache: ObstacleQueryCache,
) -> bool:
    idx0 = query_cache.to_idx(a)
    idx1 = query_cache.to_idx(b)
    key = _normalized_los_key(idx0, idx1)
    cached = query_cache.los_cache.get(key)
    if cached is not None:
        query_cache.los_cache_hits += 1
        return bool(cached)
    if max(abs(int(idx1[0]) - int(idx0[0])), abs(int(idx1[1]) - int(idx0[1]))) <= 1:
        collides = False
        for idx in _grid_line_indices(idx0, idx1, nx=int(query_cache.nx), ny=int(query_cache.ny)):
            if bool(query_cache.occupancy_grid[idx[0], idx[1]]):
                collides = True
                break
    else:
        collides = _segment_collides_geometry(
            a,
            b,
            obstacles,
            inflation=inflation,
            sample_ds=sample_ds,
        )
    query_cache.los_cache[key] = bool(collides)
    return bool(collides)


def _maybe_query_cache(
    obstacles: Sequence[ObstaclePolygon],
    *,
    bounds: tuple[float, float, float, float],
    config: AvoidanceConfig,
    query_cache: Optional[ObstacleQueryCache],
) -> Optional[ObstacleQueryCache]:
    if query_cache is not None:
        return query_cache
    if not obstacles:
        return None
    if not (bool(config.precomputed_occupancy_enabled) or bool(config.los_cache_enabled)):
        return None
    return build_obstacle_query_cache(obstacles, bounds=bounds, config=config)


def compute_bounds_from_points(
    point_sets: Sequence[np.ndarray],
    obstacles: Sequence[ObstaclePolygon] | None = None,
    *,
    padding: float = 0.0,
) -> tuple[float, float, float, float]:
    pts: List[np.ndarray] = []
    for arr in point_sets:
        a = np.asarray(arr, dtype=float).reshape(-1, 2)
        if a.size:
            pts.append(a)
    for obs in obstacles or []:
        pts.append(np.asarray(obs.vertices, dtype=float).reshape(-1, 2))
    if not pts:
        return 0.0, 1.0, 0.0, 1.0
    all_pts = np.vstack(pts)
    pad = max(float(padding), 0.0)
    return (
        float(np.min(all_pts[:, 0]) - pad),
        float(np.max(all_pts[:, 0]) + pad),
        float(np.min(all_pts[:, 1]) - pad),
        float(np.max(all_pts[:, 1]) + pad),
    )


def _wrap_to_pi(angle: float) -> float:
    return (float(angle) + np.pi) % (2.0 * np.pi) - np.pi


def _candidate_path_length(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _is_orbit_source(source: str) -> bool:
    return str(source).startswith("orbit_")


def _orbit_base_source_name(source: str) -> str:
    src = str(source)
    return src[6:] if src.startswith("orbit_") else src


def _transfer_source_priority(source: str) -> int:
    base = _orbit_base_source_name(source)
    priority = {
        "direct_dubins": 0,
        "direct": 0,
        "se2_hybrid": 1,
        "portal_se2_hybrid": 1,
        "astar_bezier": 2,
        "se2_astar_bezier": 2,
        "straight": 3,
        "astar_raw": 4,
        "portal_astar_raw": 4,
    }
    score = priority.get(base, 9)
    if _is_orbit_source(source):
        score += 2
    return int(score)


def _transfer_candidate_sort_key(candidate: TransferCandidatePath) -> tuple[float, float, float]:
    return (
        float(_transfer_source_priority(str(candidate.source))),
        float(getattr(candidate, "orbit_sweep_rad", 0.0)) if bool(getattr(candidate, "orbit_used", False)) else 0.0,
        float(_candidate_path_length(candidate.path)),
    )


def _limit_transfer_candidates(
    candidates: Sequence[TransferCandidatePath],
    config: AvoidanceConfig,
) -> List[TransferCandidatePath]:
    if not candidates:
        return []
    normal_limit = max(1, int(config.candidate_budget))
    orbit_limit = max(0, int(config.orbit_candidate_limit))
    normal = [cand for cand in candidates if not bool(getattr(cand, "orbit_used", False))]
    orbit = [cand for cand in candidates if bool(getattr(cand, "orbit_used", False))]
    selected = sorted(normal, key=_transfer_candidate_sort_key)[:normal_limit]
    if orbit_limit > 0 and orbit:
        orbit_sorted = sorted(orbit, key=_transfer_candidate_sort_key)
        best_by_direction: List[TransferCandidatePath] = []
        seen_dirs: set[str] = set()
        for cand in orbit_sorted:
            direction = str(getattr(cand, "orbit_direction", "") or "")
            if direction and direction in seen_dirs:
                continue
            if direction:
                seen_dirs.add(direction)
            best_by_direction.append(cand)
        if len(best_by_direction) < orbit_limit:
            selected_ids = {id(cand) for cand in best_by_direction}
            for cand in orbit_sorted:
                if id(cand) in selected_ids:
                    continue
                best_by_direction.append(cand)
                selected_ids.add(id(cand))
                if len(best_by_direction) >= orbit_limit:
                    break
        selected.extend(sorted(best_by_direction, key=_transfer_candidate_sort_key)[:orbit_limit])
    return sorted(selected, key=_transfer_candidate_sort_key)


def _normalize_search_policy(
    transfer_mode: str,
    config: AvoidanceConfig,
    *,
    search_policy: Optional[TransferSearchPolicy],
    allow_orbit: bool,
) -> TransferSearchPolicy:
    if search_policy is not None:
        families = tuple(str(name) for name in search_policy.family_order)
        return replace(
            search_policy,
            family_order=families or ("direct",),
            early_stop=bool(search_policy.early_stop and config.family_early_stop),
            max_candidates_per_family=max(1, int(search_policy.max_candidates_per_family)),
            allow_portal=bool(search_policy.allow_portal and config.portal_enabled),
            allow_astar=bool(search_policy.allow_astar),
            allow_orbit=bool(search_policy.allow_orbit and allow_orbit and config.orbit_reorientation_enabled),
        )
    mode = str(transfer_mode)
    if mode in {"se2_hybrid", "cbf_mpc_guided"}:
        families = ("direct", "se2", "portal", "astar", "orbit")
    elif mode == "screen_guide":
        families = ("direct", "astar", "portal", "orbit")
    else:
        families = ("direct", "straight", "astar", "orbit")
    return TransferSearchPolicy(
        family_order=families,
        early_stop=False,
        max_candidates_per_family=max(1, int(config.candidate_budget)),
        allow_portal=bool(config.portal_enabled),
        allow_astar=True,
        allow_orbit=bool(allow_orbit and config.orbit_reorientation_enabled),
    )


def _family_enabled(policy: TransferSearchPolicy, family: str) -> bool:
    return str(family) in tuple(str(name) for name in policy.family_order)


def _should_stop_after_family(
    policy: TransferSearchPolicy,
    family: str,
    *,
    before_count: int,
    after_count: int,
) -> bool:
    if not bool(policy.early_stop):
        return False
    if after_count <= before_count:
        return False
    return _family_enabled(policy, family)


def _family_added_since(
    out: Sequence[TransferCandidatePath],
    *,
    before_count: int,
    limit: int,
) -> List[TransferCandidatePath]:
    if before_count >= len(out):
        return []
    added = list(out[before_count:])
    if not added:
        return []
    keep = max(1, int(limit))
    return sorted(added, key=_transfer_candidate_sort_key)[:keep]


def _append_family_candidates(
    out: List[TransferCandidatePath],
    candidates: Sequence[TransferCandidatePath],
    *,
    seen: set[tuple[int, ...]],
    limit: int,
) -> None:
    if not candidates:
        return
    keep = _family_added_since(list(candidates), before_count=0, limit=limit)
    for cand in keep:
        pts = _dedupe(np.asarray(cand.path, dtype=float).reshape(-1, 2))
        sig = tuple(int(round(float(v) * 1e6)) for v in pts.reshape(-1))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(
            replace(
                cand,
                path=pts,
            )
        )


def _rotate_vec2(vec: np.ndarray, delta: float) -> np.ndarray:
    v = np.asarray(vec, dtype=float).reshape(2)
    c = float(np.cos(delta))
    s = float(np.sin(delta))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]], dtype=float)


def _sample_orbit_arc(
    start: np.ndarray,
    center: np.ndarray,
    *,
    sweep_rad: float,
    direction: str,
    sample_ds: float,
) -> np.ndarray:
    p0 = np.asarray(start, dtype=float).reshape(2)
    c = np.asarray(center, dtype=float).reshape(2)
    rel0 = p0 - c
    radius = float(np.linalg.norm(rel0))
    if radius <= 1e-9:
        return np.vstack([p0, p0.copy()])
    sign = 1.0 if str(direction) == "ccw" else -1.0
    delta = abs(float(sweep_rad))
    theta0 = float(np.arctan2(rel0[1], rel0[0]))
    arc_len = radius * delta
    n = max(2, int(np.ceil(arc_len / max(float(sample_ds), 1e-3))))
    pts: List[np.ndarray] = []
    for k in range(n + 1):
        ang = theta0 + sign * delta * (float(k) / float(n))
        pts.append(np.array([c[0] + radius * np.cos(ang), c[1] + radius * np.sin(ang)], dtype=float))
    pts[0] = p0.copy()
    return np.vstack(pts)


def _orbit_continuation_sources(transfer_mode: str) -> set[str]:
    mode = str(transfer_mode)
    if mode == "dubins":
        return {"direct_dubins"}
    if mode in {"se2_hybrid", "cbf_mpc_guided", "screen_guide"}:
        return {
            "direct_dubins",
            "se2_hybrid",
            "portal_se2_hybrid",
            "astar_raw",
            "portal_astar_raw",
        }
    return set()


def path_collides_inflated(
    points: np.ndarray,
    obstacles: Sequence[ObstaclePolygon],
    *,
    inflation: float,
    sample_ds: float,
    query_cache: Optional[ObstacleQueryCache] = None,
) -> bool:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2 or not obstacles:
        return False
    for p in pts:
        if point_blocked(p, obstacles, inflation=inflation, query_cache=query_cache):
            return True
    step = min(max(float(sample_ds), 0.1), max(float(inflation) * 0.5, 0.1))
    for a, b in zip(pts[:-1], pts[1:]):
        if segment_collides_inflated(
            a,
            b,
            obstacles,
            inflation=inflation,
            sample_ds=step,
            query_cache=query_cache,
        ):
            return True
    return False


def path_clearance_report(
    points: np.ndarray,
    obstacles: Optional[Iterable[object]],
    *,
    inflation: float,
    sample_ds: float,
    query_cache: Optional[ObstacleQueryCache] = None,
) -> PathClearanceReport:
    polys = obstacles_to_polygons(obstacles)
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2 or not polys:
        return PathClearanceReport(
            raw_collision=False,
            inflated_collision=False,
            min_raw_clearance_m=float("inf"),
            min_inflated_clearance_m=float("inf"),
        )

    samples = _sample_path_points(pts, sample_ds=max(float(sample_ds), 1e-3))
    min_raw = float("inf")
    for p in samples:
        for obs in polys:
            verts = np.asarray(obs.vertices, dtype=float).reshape(-1, 2)
            if verts.shape[0] < 3:
                continue
            if _point_in_polygon(p, verts):
                min_raw = 0.0
                break
            min_raw = min(min_raw, _point_polygon_distance(p, verts))
        if min_raw <= 0.0:
            break

    raw_collision = bool(
        path_collides_inflated(
            pts,
            polys,
            inflation=0.0,
            sample_ds=max(float(sample_ds), 1e-3),
            query_cache=query_cache,
        )
    )
    inflated_collision = bool(
        path_collides_inflated(
            pts,
            polys,
            inflation=max(float(inflation), 0.0),
            sample_ds=max(float(sample_ds), 1e-3),
            query_cache=query_cache,
        )
    )
    min_inflated = float(min_raw - max(float(inflation), 0.0)) if np.isfinite(min_raw) else float("inf")
    return PathClearanceReport(
        raw_collision=raw_collision,
        inflated_collision=inflated_collision,
        min_raw_clearance_m=float(min_raw),
        min_inflated_clearance_m=float(min_inflated),
    )


def point_blocked(
    point: np.ndarray,
    obstacles: Sequence[ObstaclePolygon],
    *,
    inflation: float,
    query_cache: Optional[ObstacleQueryCache] = None,
) -> bool:
    p = np.asarray(point, dtype=float).reshape(2)
    if (
        query_cache is not None
        and abs(float(query_cache.inflation) - max(float(inflation), 0.0)) <= 1e-9
        and query_cache.contains_point(p, margin=0.5 * float(query_cache.resolution))
    ):
        return _occupancy_from_cache(p, query_cache)
    radius = max(float(inflation), 0.0)
    for obs in obstacles:
        verts = np.asarray(obs.vertices, dtype=float).reshape(-1, 2)
        if verts.shape[0] < 3:
            continue
        if _point_in_polygon(p, verts):
            return True
        if radius > 0.0 and _point_polygon_distance(p, verts) <= radius:
            return True
    return False


def segment_collides_inflated(
    a: np.ndarray,
    b: np.ndarray,
    obstacles: Sequence[ObstaclePolygon],
    *,
    inflation: float,
    sample_ds: float,
    query_cache: Optional[ObstacleQueryCache] = None,
) -> bool:
    p0 = np.asarray(a, dtype=float).reshape(2)
    p1 = np.asarray(b, dtype=float).reshape(2)
    if point_blocked(p0, obstacles, inflation=inflation, query_cache=query_cache) or point_blocked(
        p1,
        obstacles,
        inflation=inflation,
        query_cache=query_cache,
    ):
        return True
    if (
        query_cache is not None
        and bool(query_cache.contains_point(p0, margin=0.5 * float(query_cache.resolution)))
        and bool(query_cache.contains_point(p1, margin=0.5 * float(query_cache.resolution)))
        and abs(float(query_cache.inflation) - max(float(inflation), 0.0)) <= 1e-9
        and bool(getattr(query_cache, "los_cache", None) is not None)
    ):
        return _segment_collides_with_los_cache(
            p0,
            p1,
            obstacles,
            inflation=inflation,
            sample_ds=sample_ds,
            query_cache=query_cache,
        )
    return _segment_collides_geometry(
        p0,
        p1,
        obstacles,
        inflation=inflation,
        sample_ds=sample_ds,
    )


def build_obstacle_avoiding_transfer(
    start: np.ndarray,
    goal: np.ndarray,
    *,
    obstacles: Optional[Iterable[object]],
    bounds: tuple[float, float, float, float],
    config: AvoidanceConfig,
    transfer_mode: str,
    turn_radius: float,
    start_heading: Optional[float] = None,
    goal_heading: Optional[float] = None,
    query_cache: Optional[ObstacleQueryCache] = None,
) -> np.ndarray:
    candidates = build_transfer_candidates(
        start,
        goal,
        obstacles=obstacles,
        bounds=bounds,
        config=config,
        transfer_mode=transfer_mode,
        turn_radius=turn_radius,
        start_heading=start_heading,
        goal_heading=goal_heading,
        query_cache=query_cache,
    )
    if not candidates:
        if transfer_mode in {"se2_hybrid", "cbf_mpc_guided"}:
            return np.zeros((0, 2), dtype=float)
        p0 = np.asarray(start, dtype=float).reshape(2)
        p1 = np.asarray(goal, dtype=float).reshape(2)
        return np.vstack([p0, p1])
    if len(candidates) == 1:
        return np.asarray(candidates[0].path, dtype=float)
    best = min(
        candidates,
        key=_transfer_candidate_sort_key,
    )
    return np.asarray(best.path, dtype=float)


def build_transfer_candidates(
    start: np.ndarray,
    goal: np.ndarray,
    *,
    obstacles: Optional[Iterable[object]],
    bounds: tuple[float, float, float, float],
    config: AvoidanceConfig,
    transfer_mode: str,
    turn_radius: float,
    start_heading: Optional[float] = None,
    goal_heading: Optional[float] = None,
    _allow_orbit: bool = True,
    search_policy: Optional[TransferSearchPolicy] = None,
    short_turn_hint: bool = False,
    straight_blocked_hint: bool = False,
    query_cache: Optional[ObstacleQueryCache] = None,
) -> List[TransferCandidatePath]:
    p0 = np.asarray(start, dtype=float).reshape(2)
    p1 = np.asarray(goal, dtype=float).reshape(2)
    obstacle_polys = obstacles_to_polygons(obstacles)
    active_query_cache = _maybe_query_cache(
        obstacle_polys,
        bounds=bounds,
        config=config,
        query_cache=query_cache,
    )
    raw_direct = np.vstack([p0, p1])
    out: List[TransferCandidatePath] = []
    seen: set[tuple[int, ...]] = set()
    direct_mode = "dubins" if transfer_mode in {"se2_hybrid", "cbf_mpc_guided", "screen_guide"} else transfer_mode
    policy = _normalize_search_policy(
        transfer_mode,
        config,
        search_policy=search_policy,
        allow_orbit=bool(_allow_orbit),
    )
    max_candidates_per_family = max(1, int(policy.max_candidates_per_family))

    def _append_candidate(
        path: np.ndarray,
        source: str,
        *,
        turn_radius_check: float,
        portal_point: Optional[np.ndarray] = None,
        portal_clearance_m: float = float("inf"),
        guide_generation_stage: str = "direct",
        orbit_used: bool = False,
        orbit_direction: Optional[str] = None,
        orbit_center: Optional[np.ndarray] = None,
        orbit_sweep_rad: float = 0.0,
        orbit_base_source: str = "none",
        orbit_prefix_end_index: Optional[int] = None,
    ) -> bool:
        pts = _dedupe(np.asarray(path, dtype=float).reshape(-1, 2))
        if pts.shape[0] < 2:
            return False
        if not _transfer_path_is_valid(
            pts,
            obstacles=obstacle_polys,
            bounds=bounds,
            inflation=config.inflation,
            sample_ds=config.sample_ds,
            turn_radius=turn_radius_check,
            query_cache=active_query_cache,
        ):
            return False
        sig = tuple(int(round(float(v) * 1e6)) for v in pts.reshape(-1))
        if sig in seen:
            return False
        seen.add(sig)
        out.append(
            TransferCandidatePath(
                path=pts,
                source=source,
                portal_point=None if portal_point is None else np.asarray(portal_point, dtype=float).reshape(2),
                portal_clearance_m=float(portal_clearance_m),
                guide_generation_stage=str(guide_generation_stage),
                orbit_used=bool(orbit_used),
                orbit_direction=None if orbit_direction is None else str(orbit_direction),
                orbit_center=None if orbit_center is None else np.asarray(orbit_center, dtype=float).reshape(2),
                orbit_sweep_rad=float(orbit_sweep_rad),
                orbit_base_source=str(orbit_base_source),
                orbit_prefix_end_index=None if orbit_prefix_end_index is None else int(orbit_prefix_end_index),
            )
        )
        return True

    def _finish_family(before_count: int, family: str) -> bool:
        if before_count < len(out):
            kept = _family_added_since(out, before_count=before_count, limit=max_candidates_per_family)
            if len(kept) < len(out) - before_count:
                del out[before_count:]
                out.extend(kept)
        return _should_stop_after_family(
            policy,
            family,
            before_count=before_count,
            after_count=len(out),
        )

    def _can_attempt_orbit() -> bool:
        if not bool(_allow_orbit):
            return False
        if not bool(policy.allow_orbit):
            return False
        if not _family_enabled(policy, "orbit"):
            return False
        if bool(policy.orbit_short_turn_only) and not bool(short_turn_hint):
            return False
        if bool(policy.orbit_requires_failure) and len(out) > 0:
            return False
        return True

    def _append_orbit_family() -> bool:
        if not _can_attempt_orbit():
            return False
        before_count = len(out)
        _append_family_candidates(
            out,
            _build_orbit_reorientation_candidates(
                p0,
                p1,
                obstacles=obstacle_polys,
                bounds=bounds,
                config=config,
                transfer_mode=transfer_mode,
                turn_radius=turn_radius,
                start_heading=start_heading,
                goal_heading=goal_heading,
                query_cache=active_query_cache,
            ),
            seen=seen,
            limit=max_candidates_per_family,
        )
        return _finish_family(before_count, "orbit")

    def _append_portal_raw_candidate(
        path: np.ndarray,
        *,
        source: str = "portal_astar_raw",
        portal_point: np.ndarray,
        portal_clearance_m: float,
        guide_generation_stage: str = "portal_bottleneck",
        orbit_used: bool = False,
        orbit_direction: Optional[str] = None,
        orbit_center: Optional[np.ndarray] = None,
        orbit_sweep_rad: float = 0.0,
        orbit_base_source: str = "none",
        orbit_prefix_end_index: Optional[int] = None,
    ) -> bool:
        pts = _dedupe(np.asarray(path, dtype=float).reshape(-1, 2))
        if pts.shape[0] < 2 or not np.all(np.isfinite(pts)):
            return False
        if not _path_within_bounds(pts, bounds):
            return False
        report = path_clearance_report(
            pts,
            obstacle_polys,
            inflation=max(float(config.inflation), 0.0),
            sample_ds=max(float(config.sample_ds), 1e-3),
        )
        if report.raw_collision:
            return False
        sig = tuple(int(round(float(v) * 1e6)) for v in pts.reshape(-1))
        if sig in seen:
            return False
        seen.add(sig)
        out.append(
            TransferCandidatePath(
                path=pts,
                source=str(source),
                portal_point=np.asarray(portal_point, dtype=float).reshape(2),
                portal_clearance_m=float(portal_clearance_m),
                guide_generation_stage=str(guide_generation_stage),
                orbit_used=bool(orbit_used),
                orbit_direction=None if orbit_direction is None else str(orbit_direction),
                orbit_center=None if orbit_center is None else np.asarray(orbit_center, dtype=float).reshape(2),
                orbit_sweep_rad=float(orbit_sweep_rad),
                orbit_base_source=str(orbit_base_source),
                orbit_prefix_end_index=None if orbit_prefix_end_index is None else int(orbit_prefix_end_index),
            )
        )
        return True

    if _family_enabled(policy, "direct"):
        before_count = len(out)
        direct_candidates = _bezier_transfer_candidates(
            raw_direct,
            transfer_mode=direct_mode,
            turn_radius=turn_radius,
            sample_ds=config.sample_ds,
            start_heading=start_heading,
            goal_heading=goal_heading,
        )
        if transfer_mode in {"se2_hybrid", "cbf_mpc_guided", "screen_guide"}:
            # Keep exactly one direct heading-aware candidate so SE(2) motion-search
            # still gets a slot in the candidate pool.
            if direct_candidates:
                _append_candidate(
                    direct_candidates[0],
                    "direct_dubins",
                    turn_radius_check=turn_radius,
                    guide_generation_stage="direct",
                )
        else:
            for direct in direct_candidates:
                if _append_candidate(
                    direct,
                    "direct_dubins" if direct_mode == "dubins" else "direct",
                    turn_radius_check=turn_radius if direct_mode == "dubins" else float("inf"),
                    guide_generation_stage="direct",
                ):
                    break
        if _finish_family(before_count, "direct"):
            return _limit_transfer_candidates(out, config)

    if transfer_mode not in {"se2_hybrid", "cbf_mpc_guided", "screen_guide"}:
        if _family_enabled(policy, "straight") and _straight_transfer_fallback_allowed(
            p0,
            p1,
            start_heading=start_heading,
            goal_heading=goal_heading,
        ):
            before_count = len(out)
            _append_candidate(raw_direct, "straight", turn_radius_check=float("inf"))
            if _finish_family(before_count, "straight"):
                return _limit_transfer_candidates(out, config)

        if policy.allow_astar and _family_enabled(policy, "astar"):
            astar_cfg = _turn_aware_config(config, transfer_mode=transfer_mode, turn_radius=turn_radius)
            astar = astar_path_in_inflated_free_space(
                p0,
                p1,
                obstacles=obstacle_polys,
                bounds=bounds,
                config=astar_cfg,
                query_cache=active_query_cache,
            )
            if astar.shape[0] < 2 and astar_cfg != config:
                astar = astar_path_in_inflated_free_space(
                    p0,
                    p1,
                    obstacles=obstacle_polys,
                    bounds=bounds,
                    config=config,
                    query_cache=active_query_cache,
                )
            if astar.shape[0] < 2:
                _append_orbit_family()
                return _limit_transfer_candidates(out, config)

            before_count = len(out)
            for smoothed in _bezier_transfer_candidates(
                astar,
                transfer_mode=transfer_mode,
                turn_radius=turn_radius,
                sample_ds=config.sample_ds,
                start_heading=start_heading,
                goal_heading=goal_heading,
            ):
                _append_candidate(smoothed, "astar_bezier", turn_radius_check=turn_radius)
            _append_candidate(astar, "astar_raw", turn_radius_check=float("inf"), guide_generation_stage="astar")
            if _finish_family(before_count, "astar"):
                return _limit_transfer_candidates(out, config)

        _append_orbit_family()
        return _limit_transfer_candidates(out, config)

    if transfer_mode == "screen_guide":
        if policy.allow_astar and (_family_enabled(policy, "astar") or (policy.allow_portal and _family_enabled(policy, "portal")) or bool(straight_blocked_hint)):
            astar = astar_path_in_inflated_free_space(
                p0,
                p1,
                obstacles=obstacle_polys,
                bounds=bounds,
                config=config,
                query_cache=active_query_cache,
            )
            if astar.shape[0] < 2:
                _append_orbit_family()
                return _limit_transfer_candidates(out, config)
            if bool(policy.allow_portal) and _family_enabled(policy, "portal") and bool(config.portal_enabled) and astar.shape[0] >= 3:
                before_count = len(out)
                portal_specs = _extract_bottleneck_portals(
                    astar,
                    obstacles=obstacle_polys,
                    inflation=config.inflation,
                    endpoint_margin_m=float(config.portal_endpoint_margin_m),
                    limit=max(1, int(config.portal_candidate_limit)),
                    sample_ds=max(float(config.sample_ds), 1e-3),
                )
                for portal_point, _portal_heading, portal_clearance in portal_specs:
                    _append_portal_raw_candidate(
                        astar,
                        portal_point=portal_point,
                        portal_clearance_m=portal_clearance,
                    )
                if _finish_family(before_count, "portal"):
                    return _limit_transfer_candidates(out, config)
            if _family_enabled(policy, "astar"):
                before_count = len(out)
                _append_candidate(astar, "astar_raw", turn_radius_check=float("inf"), guide_generation_stage="astar")
                if _finish_family(before_count, "astar"):
                    return _limit_transfer_candidates(out, config)
        _append_orbit_family()
        return _limit_transfer_candidates(out, config)

    if _family_enabled(policy, "se2"):
        before_count = len(out)
        se2_path = se2_hybrid_path_in_inflated_free_space(
            p0,
            p1,
            obstacles=obstacle_polys,
            bounds=bounds,
            config=config,
            turn_radius=turn_radius,
            start_heading=start_heading,
            goal_heading=goal_heading,
            query_cache=active_query_cache,
        )
        if se2_path.shape[0] >= 2:
            _append_candidate(se2_path, "se2_hybrid", turn_radius_check=turn_radius, guide_generation_stage="se2")
        if _finish_family(before_count, "se2"):
            return _limit_transfer_candidates(out, config)

    portal_astar = np.zeros((0, 2), dtype=float)
    if bool(policy.allow_portal) and _family_enabled(policy, "portal") and bool(config.portal_enabled):
        portal_astar = astar_path_in_inflated_free_space(
            p0,
            p1,
            obstacles=obstacle_polys,
            bounds=bounds,
            config=config,
            query_cache=active_query_cache,
        )
        if portal_astar.shape[0] >= 3:
            before_count = len(out)
            portal_specs = _extract_bottleneck_portals(
                portal_astar,
                obstacles=obstacle_polys,
                inflation=config.inflation,
                endpoint_margin_m=float(config.portal_endpoint_margin_m),
                limit=max(1, int(config.portal_candidate_limit)),
                sample_ds=max(float(config.sample_ds), 1e-3),
            )
            for portal_point, portal_heading, portal_clearance in portal_specs:
                portal_raw_appended = False
                portal_attempts = (
                    (start_heading, portal_heading, portal_heading, goal_heading),
                    (start_heading, None, None, goal_heading),
                )
                for sh0, gh0, sh1, gh1 in portal_attempts:
                    first = se2_hybrid_path_in_inflated_free_space(
                        p0,
                        portal_point,
                        obstacles=obstacle_polys,
                        bounds=bounds,
                        config=config,
                        turn_radius=turn_radius,
                        start_heading=sh0,
                        goal_heading=gh0,
                        query_cache=active_query_cache,
                    )
                    if first.shape[0] < 2:
                        continue
                    second = se2_hybrid_path_in_inflated_free_space(
                        portal_point,
                        p1,
                        obstacles=obstacle_polys,
                        bounds=bounds,
                        config=config,
                        turn_radius=turn_radius,
                        start_heading=sh1,
                        goal_heading=gh1,
                        query_cache=active_query_cache,
                    )
                    if second.shape[0] < 2:
                        continue
                    stitched = _dedupe(np.vstack([first, second[1:]]))
                    smoothed = _bezier_transfer_or_raw(
                        stitched,
                        transfer_mode="dubins",
                        turn_radius=turn_radius,
                        sample_ds=config.sample_ds,
                        start_heading=start_heading,
                        goal_heading=goal_heading,
                    )
                    _append_candidate(
                        smoothed,
                        "portal_se2_hybrid",
                        turn_radius_check=turn_radius,
                        portal_point=portal_point,
                        portal_clearance_m=portal_clearance,
                        guide_generation_stage="portal_bottleneck",
                    )
                if not portal_raw_appended:
                    _append_portal_raw_candidate(
                        portal_astar,
                        portal_point=portal_point,
                        portal_clearance_m=portal_clearance,
                    )
                    portal_raw_appended = True
            if _finish_family(before_count, "portal"):
                return _limit_transfer_candidates(out, config)

    if policy.allow_astar and _family_enabled(policy, "astar"):
        astar_cfg = _turn_aware_config(config, transfer_mode="dubins", turn_radius=turn_radius)
        astar = astar_path_in_inflated_free_space(
            p0,
            p1,
            obstacles=obstacle_polys,
            bounds=bounds,
            config=astar_cfg,
            query_cache=active_query_cache,
        )
        if astar.shape[0] < 2 and astar_cfg != config:
            astar = astar_path_in_inflated_free_space(
                p0,
                p1,
                obstacles=obstacle_polys,
                bounds=bounds,
                config=config,
                query_cache=active_query_cache,
            )
        if astar.shape[0] >= 2:
            before_count = len(out)
            for smoothed in _bezier_transfer_candidates(
                astar,
                transfer_mode="dubins",
                turn_radius=turn_radius,
                sample_ds=config.sample_ds,
                start_heading=start_heading,
                goal_heading=goal_heading,
            ):
                _append_candidate(smoothed, "se2_astar_bezier", turn_radius_check=turn_radius, guide_generation_stage="astar")
            if transfer_mode == "cbf_mpc_guided":
                raw_guide = astar
                if not _transfer_path_is_valid(
                    raw_guide,
                    obstacles=obstacle_polys,
                    bounds=bounds,
                    inflation=config.inflation,
                    sample_ds=config.sample_ds,
                    turn_radius=float("inf"),
                    query_cache=active_query_cache,
                ):
                    raw_guide = astar_path_in_inflated_free_space(
                        p0,
                        p1,
                        obstacles=obstacle_polys,
                        bounds=bounds,
                        config=config,
                        query_cache=active_query_cache,
                    )
                _append_candidate(raw_guide, "astar_raw", turn_radius_check=float("inf"), guide_generation_stage="astar")
            if _finish_family(before_count, "astar"):
                return _limit_transfer_candidates(out, config)

    _append_orbit_family()
    return _limit_transfer_candidates(out, config)


def _build_orbit_reorientation_candidates(
    start: np.ndarray,
    goal: np.ndarray,
    *,
    obstacles: Sequence[ObstaclePolygon],
    bounds: tuple[float, float, float, float],
    config: AvoidanceConfig,
    transfer_mode: str,
    turn_radius: float,
    start_heading: Optional[float],
    goal_heading: Optional[float],
    query_cache: Optional[ObstacleQueryCache] = None,
) -> List[TransferCandidatePath]:
    mode = str(transfer_mode)
    if mode not in {"dubins", "se2_hybrid", "cbf_mpc_guided", "screen_guide"}:
        return []
    if not bool(config.orbit_reorientation_enabled):
        return []
    if start_heading is None or goal_heading is None:
        return []
    if not np.isfinite(turn_radius) or float(turn_radius) <= 0.0:
        return []
    orbit_limit = max(0, int(config.orbit_candidate_limit))
    if orbit_limit <= 0:
        return []
    max_sweep = min(max(float(config.orbit_max_sweep_rad), 0.0), 2.0 * np.pi - 1e-6)
    fine_step = max(float(config.orbit_sweep_step_rad), 1e-3)
    coarse_step = max(float(config.orbit_coarse_sweep_step_rad), fine_step)
    if max_sweep <= fine_step:
        return []
    coarse_to_fine = bool(config.orbit_coarse_to_fine) and coarse_step > fine_step + 1e-9
    max_trials_per_direction = max(1, int(config.orbit_max_trials_per_direction))

    p0 = np.asarray(start, dtype=float).reshape(2)
    p1 = np.asarray(goal, dtype=float).reshape(2)
    heading_vec = np.array([np.cos(float(start_heading)), np.sin(float(start_heading))], dtype=float)
    left_normal = np.array([-heading_vec[1], heading_vec[0]], dtype=float)
    allowed_sources = _orbit_continuation_sources(mode)
    if not allowed_sources:
        return []

    per_direction: List[TransferCandidatePath] = []
    for direction, sign in (("ccw", 1.0), ("cw", -1.0)):
        center = p0 + sign * float(turn_radius) * left_normal
        best_for_direction: Optional[TransferCandidatePath] = None
        coarse_sweeps: List[float] = []
        sweep = fine_step if not coarse_to_fine else coarse_step
        while sweep < max_sweep + 1e-9:
            coarse_sweeps.append(float(sweep))
            sweep += coarse_step if coarse_to_fine else fine_step
        if not coarse_sweeps:
            coarse_sweeps = [float(fine_step)]

        promising_sweeps: List[tuple[float, float]] = []
        for sweep in coarse_sweeps:
            orbit_arc = _sample_orbit_arc(
                p0,
                center,
                sweep_rad=sweep,
                direction=direction,
                sample_ds=max(float(config.sample_ds), 1e-3),
            )
            if not _transfer_path_is_valid(
                orbit_arc,
                obstacles=obstacles,
                bounds=bounds,
                inflation=float(config.inflation),
                sample_ds=max(float(config.sample_ds), 1e-3),
                turn_radius=float(turn_radius),
                query_cache=query_cache,
            ):
                continue
            exit_point = np.asarray(orbit_arc[-1], dtype=float)
            exit_heading = _wrap_to_pi(float(start_heading) + sign * sweep)
            heading_cost = 0.0 if goal_heading is None else abs(_wrap_to_pi(float(goal_heading) - float(exit_heading)))
            score = float(np.linalg.norm(exit_point - p1)) + float(turn_radius) * heading_cost
            promising_sweeps.append((score, float(sweep)))

        if not promising_sweeps:
            continue
        promising_sweeps.sort(key=lambda item: (float(item[0]), float(item[1])))

        trial_sweeps: List[float] = []
        if coarse_to_fine:
            seen_trial: set[int] = set()
            for _score, coarse_sweep in promising_sweeps[:max_trials_per_direction]:
                left = max(float(fine_step), float(coarse_sweep - coarse_step))
                right = min(float(max_sweep), float(coarse_sweep + coarse_step))
                sweep = left
                while sweep <= right + 1e-9:
                    key = int(round(float(sweep) * 1e6))
                    if key not in seen_trial:
                        seen_trial.add(key)
                        trial_sweeps.append(float(sweep))
                    sweep += fine_step
        else:
            trial_sweeps = [float(sweep) for _score, sweep in promising_sweeps[:max_trials_per_direction]]

        for sweep in trial_sweeps:
            orbit_arc = _sample_orbit_arc(
                p0,
                center,
                sweep_rad=sweep,
                direction=direction,
                sample_ds=max(float(config.sample_ds), 1e-3),
            )
            if not _transfer_path_is_valid(
                orbit_arc,
                obstacles=obstacles,
                bounds=bounds,
                inflation=float(config.inflation),
                sample_ds=max(float(config.sample_ds), 1e-3),
                turn_radius=float(turn_radius),
                query_cache=query_cache,
            ):
                continue
            exit_point = np.asarray(orbit_arc[-1], dtype=float)
            exit_heading = _wrap_to_pi(float(start_heading) + sign * sweep)
            continuation_candidates = build_transfer_candidates(
                exit_point,
                p1,
                obstacles=obstacles,
                bounds=bounds,
                config=config,
                transfer_mode=mode,
                turn_radius=turn_radius,
                start_heading=exit_heading,
                goal_heading=goal_heading,
                _allow_orbit=False,
                query_cache=query_cache,
            )
            for continuation in continuation_candidates:
                base_source = str(continuation.source)
                if base_source not in allowed_sources:
                    continue
                suffix = np.asarray(continuation.path, dtype=float).reshape(-1, 2)
                if suffix.shape[0] < 2:
                    continue
                stitched = _dedupe(np.vstack([orbit_arc, suffix[1:]]))
                turn_radius_check = (
                    float("inf")
                    if base_source in {"astar_raw", "portal_astar_raw"}
                    else float(turn_radius)
                )
                if not _transfer_path_is_valid(
                    stitched,
                    obstacles=obstacles,
                    bounds=bounds,
                    inflation=float(config.inflation),
                    sample_ds=max(float(config.sample_ds), 1e-3),
                    turn_radius=turn_radius_check,
                    query_cache=query_cache,
                ):
                    continue
                orbit_candidate = TransferCandidatePath(
                    path=stitched,
                    source=f"orbit_{base_source}",
                    portal_point=None
                    if continuation.portal_point is None
                    else np.asarray(continuation.portal_point, dtype=float).reshape(2),
                    portal_clearance_m=float(continuation.portal_clearance_m),
                    guide_generation_stage=str(continuation.guide_generation_stage),
                    orbit_used=True,
                    orbit_direction=direction,
                    orbit_center=np.asarray(center, dtype=float).reshape(2),
                    orbit_sweep_rad=float(sweep),
                    orbit_base_source=base_source,
                    orbit_prefix_end_index=int(orbit_arc.shape[0] - 1),
                )
                if best_for_direction is None or _transfer_candidate_sort_key(orbit_candidate) < _transfer_candidate_sort_key(best_for_direction):
                    best_for_direction = orbit_candidate
        if best_for_direction is not None:
            per_direction.append(best_for_direction)
    return sorted(per_direction, key=_transfer_candidate_sort_key)[:orbit_limit]


def _extract_bottleneck_portals(
    guide_path: np.ndarray,
    *,
    obstacles: Sequence[ObstaclePolygon],
    inflation: float,
    endpoint_margin_m: float,
    limit: int,
    sample_ds: float,
) -> List[tuple[np.ndarray, float, float]]:
    pts = _sample_path_points(np.asarray(guide_path, dtype=float).reshape(-1, 2), sample_ds=max(float(sample_ds), 1e-3))
    if pts.shape[0] < 3 or not obstacles:
        return []
    diffs = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(diffs, axis=1)
    arclen = np.concatenate([[0.0], np.cumsum(seg_len)])
    total_len = float(arclen[-1])
    margin = max(float(endpoint_margin_m), 0.0)
    candidates: List[tuple[float, float, int]] = []
    for idx in range(1, pts.shape[0] - 1):
        s = float(arclen[idx])
        if s <= margin or total_len - s <= margin:
            continue
        clearance = _inflated_point_clearance(pts[idx], obstacles, inflation=inflation)
        if not np.isfinite(clearance):
            continue
        candidates.append((clearance, s, idx))
    if not candidates:
        return []
    candidates.sort(key=lambda item: (item[0], item[1]))
    keep = max(1, int(limit))
    out: List[tuple[np.ndarray, float, float]] = []
    used_idx: List[int] = []
    min_sep = max(margin, 2.0 * float(sample_ds), 1e-6)
    for clearance, _s, idx in candidates:
        if any(abs(idx - prev) * float(sample_ds) < min_sep for prev in used_idx):
            continue
        prev_pt = pts[idx - 1]
        next_pt = pts[idx + 1]
        heading = float(np.arctan2(next_pt[1] - prev_pt[1], next_pt[0] - prev_pt[0]))
        out.append((pts[idx].copy(), heading, float(clearance)))
        used_idx.append(idx)
        if len(out) >= keep:
            break
    return out


def _inflated_point_clearance(point: np.ndarray, obstacles: Sequence[ObstaclePolygon], *, inflation: float) -> float:
    p = np.asarray(point, dtype=float).reshape(2)
    best = float("inf")
    for obs in obstacles:
        verts = np.asarray(obs.vertices, dtype=float).reshape(-1, 2)
        if verts.shape[0] < 3:
            continue
        if _point_in_polygon(p, verts):
            return -max(float(inflation), 0.0)
        best = min(best, _point_polygon_distance(p, verts) - max(float(inflation), 0.0))
    return float(best)


def se2_hybrid_path_in_inflated_free_space(
    start: np.ndarray,
    goal: np.ndarray,
    *,
    obstacles: Sequence[ObstaclePolygon],
    bounds: tuple[float, float, float, float],
    config: AvoidanceConfig,
    turn_radius: float,
    start_heading: Optional[float] = None,
    goal_heading: Optional[float] = None,
    query_cache: Optional[ObstacleQueryCache] = None,
) -> np.ndarray:
    p0 = np.asarray(start, dtype=float).reshape(2)
    p1 = np.asarray(goal, dtype=float).reshape(2)
    if np.linalg.norm(p1 - p0) <= 1e-9:
        return np.vstack([p0, p1])
    if not np.isfinite(turn_radius) or float(turn_radius) <= 0.0:
        return np.zeros((0, 2), dtype=float)
    if point_blocked(p0, obstacles, inflation=config.inflation, query_cache=query_cache) or point_blocked(
        p1,
        obstacles,
        inflation=config.inflation,
        query_cache=query_cache,
    ):
        return np.zeros((0, 2), dtype=float)

    hs = float(start_heading) if start_heading is not None else float(np.arctan2((p1 - p0)[1], (p1 - p0)[0]))
    hg = float(goal_heading) if goal_heading is not None else float(np.arctan2((p1 - p0)[1], (p1 - p0)[0]))
    heading_bins = max(8, int(config.heading_bins))
    heading_step = 2.0 * np.pi / float(heading_bins)
    pos_res = max(float(config.grid_resolution), 1e-3)
    primitive_step = max(float(config.primitive_step_m), 0.5 * pos_res, 0.1)
    goal_dist_tol = max(primitive_step, 1.5 * pos_res)
    goal_heading_tol = max(heading_step, float(np.deg2rad(20.0)))
    max_expansions = max(1, int(config.max_expansions))
    xmin, xmax, ymin, ymax = (float(v) for v in bounds)

    def heading_index(theta: float) -> int:
        ang = (float(theta) + 2.0 * np.pi) % (2.0 * np.pi)
        return int(np.floor((ang / (2.0 * np.pi)) * heading_bins + 0.5)) % heading_bins

    def state_key(x: float, y: float, theta: float) -> tuple[int, int, int]:
        ix = int(round((float(x) - xmin) / pos_res))
        iy = int(round((float(y) - ymin) / pos_res))
        return ix, iy, heading_index(theta)

    def heuristic(x: float, y: float, theta: float) -> float:
        pos_term = float(np.linalg.norm(np.array([x, y], dtype=float) - p1))
        heading_term = float(turn_radius) * abs(_wrap_to_pi(hg - theta))
        return pos_term + 0.35 * heading_term

    def propagate(state: tuple[float, float, float], steer: int) -> tuple[tuple[float, float, float], np.ndarray]:
        x, y, theta = state
        if steer == 0:
            x2 = x + primitive_step * np.cos(theta)
            y2 = y + primitive_step * np.sin(theta)
            theta2 = theta
            pts = np.array([[x, y], [x2, y2]], dtype=float)
            return (float(x2), float(y2), float(theta2)), pts
        delta = float(steer) * primitive_step / float(turn_radius)
        x2 = x + float(turn_radius) * (np.sin(theta + delta) - np.sin(theta))
        y2 = y - float(turn_radius) * (np.cos(theta + delta) - np.cos(theta))
        theta2 = _wrap_to_pi(theta + delta)
        n = max(3, int(np.ceil(abs(delta) * float(turn_radius) / max(config.sample_ds, 1e-3))))
        pts = []
        for k in range(n + 1):
            frac = k / n
            ang = theta + delta * frac
            xx = x + float(turn_radius) * (np.sin(ang) - np.sin(theta))
            yy = y - float(turn_radius) * (np.cos(ang) - np.cos(theta))
            pts.append(np.array([xx, yy], dtype=float))
        arr = np.vstack(pts)
        arr[0] = np.array([x, y], dtype=float)
        arr[-1] = np.array([x2, y2], dtype=float)
        return (float(x2), float(y2), float(theta2)), arr

    start_state = (float(p0[0]), float(p0[1]), hs)
    start_key = state_key(*start_state)
    open_heap: list[tuple[float, int, tuple[int, int, int], tuple[float, float, float]]] = []
    counter = 0
    heapq.heappush(open_heap, (heuristic(*start_state), counter, start_key, start_state))
    came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    seg_from: dict[tuple[int, int, int], np.ndarray] = {}
    state_store: dict[tuple[int, int, int], tuple[float, float, float]] = {start_key: start_state}
    g_score: dict[tuple[int, int, int], float] = {start_key: 0.0}
    closed: set[tuple[int, int, int]] = set()

    best_goal_key: tuple[int, int, int] | None = None
    expansions = 0
    while open_heap and expansions < max_expansions:
        _f, _c, key, state = heapq.heappop(open_heap)
        if key in closed:
            continue
        closed.add(key)
        expansions += 1

        x, y, theta = state
        dist_to_goal = float(np.linalg.norm(np.array([x, y], dtype=float) - p1))
        heading_err = abs(_wrap_to_pi(theta - hg))
        if dist_to_goal <= goal_dist_tol and (
            goal_heading is None or heading_err <= 2.0 * goal_heading_tol
        ):
            best_goal_key = key
            break

        for steer in (-1, 0, 1):
            next_state, seg_pts = propagate(state, steer)
            if not _path_within_bounds(seg_pts, bounds):
                continue
            if obstacles and path_collides_inflated(
                seg_pts,
                obstacles,
                inflation=config.inflation,
                sample_ds=config.sample_ds,
                query_cache=query_cache,
            ):
                continue
            nxt_key = state_key(*next_state)
            if nxt_key in closed:
                continue
            tentative = g_score[key] + float(np.sum(np.linalg.norm(np.diff(seg_pts, axis=0), axis=1)))
            if tentative + 1e-12 < g_score.get(nxt_key, float("inf")):
                came_from[nxt_key] = key
                seg_from[nxt_key] = seg_pts
                state_store[nxt_key] = next_state
                g_score[nxt_key] = tentative
                counter += 1
                heapq.heappush(
                    open_heap,
                    (tentative + heuristic(*next_state), counter, nxt_key, next_state),
                )

    if best_goal_key is None:
        return np.zeros((0, 2), dtype=float)

    segments: List[np.ndarray] = []
    key = best_goal_key
    while key != start_key:
        seg_pts = seg_from.get(key)
        prev = came_from.get(key)
        if seg_pts is None or prev is None:
            return np.zeros((0, 2), dtype=float)
        segments.append(np.asarray(seg_pts, dtype=float))
        key = prev
    segments.reverse()
    path = _dedupe(np.vstack(segments)) if segments else np.vstack([p0, p1])
    final_heading = state_store.get(best_goal_key, start_state)[2]
    if float(np.linalg.norm(path[-1] - p1)) > 1e-9 or goal_heading is not None:
        tail = _bezier_transfer_or_raw(
            np.vstack([path[-1], p1]),
            transfer_mode="dubins",
            turn_radius=turn_radius,
            sample_ds=config.sample_ds,
            start_heading=final_heading,
            goal_heading=hg,
        )
        if tail.shape[0] >= 2 and _path_within_bounds(tail, bounds) and not (
            obstacles
            and path_collides_inflated(
                tail,
                obstacles,
                inflation=config.inflation,
                sample_ds=config.sample_ds,
                query_cache=query_cache,
            )
        ):
            path = _dedupe(np.vstack([path, tail[1:]]))
    if not _transfer_path_is_valid(
        path,
        obstacles=obstacles,
        bounds=bounds,
        inflation=config.inflation,
        sample_ds=config.sample_ds,
        turn_radius=turn_radius,
        query_cache=query_cache,
    ):
        return np.zeros((0, 2), dtype=float)
    return path


def astar_path_in_inflated_free_space(
    start: np.ndarray,
    goal: np.ndarray,
    *,
    obstacles: Sequence[ObstaclePolygon],
    bounds: tuple[float, float, float, float],
    config: AvoidanceConfig,
    query_cache: Optional[ObstacleQueryCache] = None,
) -> np.ndarray:
    p0 = np.asarray(start, dtype=float).reshape(2)
    p1 = np.asarray(goal, dtype=float).reshape(2)
    xmin, xmax, ymin, ymax = bounds
    xmin = float(xmin)
    xmax = float(xmax)
    ymin = float(ymin)
    ymax = float(ymax)
    res = max(float(config.grid_resolution), 1e-3)
    nx = max(2, int(np.ceil((xmax - xmin) / res)) + 1)
    ny = max(2, int(np.ceil((ymax - ymin) / res)) + 1)

    def to_idx(p: np.ndarray) -> tuple[int, int]:
        ix = int(round((float(p[0]) - xmin) / res))
        iy = int(round((float(p[1]) - ymin) / res))
        return min(max(ix, 0), nx - 1), min(max(iy, 0), ny - 1)

    def to_pt(idx: tuple[int, int]) -> np.ndarray:
        ix, iy = idx
        return np.array([xmin + ix * res, ymin + iy * res], dtype=float)

    active_query_cache = _maybe_query_cache(
        obstacles,
        bounds=bounds,
        config=config,
        query_cache=query_cache,
    )
    start_idx = _nearest_free_index(
        to_idx(p0),
        to_pt,
        nx,
        ny,
        obstacles,
        config.inflation,
        query_cache=active_query_cache,
    )
    goal_idx = _nearest_free_index(
        to_idx(p1),
        to_pt,
        nx,
        ny,
        obstacles,
        config.inflation,
        query_cache=active_query_cache,
    )
    if start_idx is None or goal_idx is None:
        return np.vstack([p0, p1])

    neighbor_steps = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ]
    open_heap: list[tuple[float, int, tuple[int, int]]] = []
    counter = 0
    heapq.heappush(open_heap, (0.0, counter, start_idx))
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {start_idx: 0.0}
    closed: set[tuple[int, int]] = set()
    max_expansions = max(1, int(getattr(config, "astar_max_expansions", config.max_expansions)))
    expansions = 0

    def heuristic(idx: tuple[int, int]) -> float:
        return float(np.linalg.norm(to_pt(idx) - to_pt(goal_idx)))

    found = False
    while open_heap and expansions < max_expansions:
        _f, _c, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal_idx:
            found = True
            break
        closed.add(current)
        expansions += 1
        cur_pt = to_pt(current)
        for dx, dy in neighbor_steps:
            nxt = (current[0] + dx, current[1] + dy)
            if nxt[0] < 0 or nxt[0] >= nx or nxt[1] < 0 or nxt[1] >= ny or nxt in closed:
                continue
            nxt_pt = to_pt(nxt)
            if point_blocked(nxt_pt, obstacles, inflation=config.inflation, query_cache=active_query_cache):
                continue
            if segment_collides_inflated(
                cur_pt,
                nxt_pt,
                obstacles,
                inflation=config.inflation,
                sample_ds=max(0.5 * res, 0.1),
                query_cache=active_query_cache,
            ):
                continue
            tentative = g_score[current] + float(np.linalg.norm(nxt_pt - cur_pt))
            if tentative + 1e-12 < g_score.get(nxt, float("inf")):
                came_from[nxt] = current
                g_score[nxt] = tentative
                counter += 1
                heapq.heappush(open_heap, (tentative + heuristic(nxt), counter, nxt))

    if not found:
        return np.vstack([p0, p1])

    idx_path = [goal_idx]
    while idx_path[-1] != start_idx:
        idx_path.append(came_from[idx_path[-1]])
    idx_path.reverse()
    pts = np.vstack([to_pt(idx) for idx in idx_path])
    pts[0] = p0
    pts[-1] = p1
    pulled = _string_pull(pts, obstacles, config, query_cache=active_query_cache)
    if _transfer_path_is_valid(
        pulled,
        obstacles=obstacles,
        bounds=bounds,
        inflation=config.inflation,
        sample_ds=config.sample_ds,
        turn_radius=float("inf"),
        query_cache=active_query_cache,
    ):
        return pulled
    return pts


def build_bezier_transfer_path(
    points: np.ndarray,
    *,
    sample_ds: float,
    turn_radius: float,
    start_heading: Optional[float] = None,
    goal_heading: Optional[float] = None,
    lead_scale: float = 1.0,
) -> np.ndarray:
    """Smooth one inter-cell/inter-region transfer path with cubic Bezier pieces."""
    pts = _dedupe(np.asarray(points, dtype=float).reshape(-1, 2))
    if pts.shape[0] < 2:
        return pts.copy()
    if not np.isfinite(turn_radius) or float(turn_radius) <= 0.0:
        return pts.copy()

    ds = max(float(sample_ds), 1e-3)
    r = max(float(turn_radius), 1e-6)
    if pts.shape[0] == 2:
        pts = _augment_two_point_transfer(
            pts,
            turn_radius=r,
            start_heading=start_heading,
            goal_heading=goal_heading,
            lead_scale=lead_scale,
        )
        if pts.shape[0] == 2:
            return pts.copy()

    out: List[np.ndarray] = [pts[0].copy()]
    cursor = pts[0].copy()
    for i in range(1, pts.shape[0] - 1):
        p_prev = pts[i - 1]
        p = pts[i]
        p_next = pts[i + 1]
        v_in = p - p_prev
        v_out = p_next - p
        l_in = float(np.linalg.norm(v_in))
        l_out = float(np.linalg.norm(v_out))
        if l_in <= 1e-9 or l_out <= 1e-9:
            _append_sampled_segment(out, cursor, p, ds)
            cursor = p.copy()
            continue

        u_in = v_in / l_in
        u_out = v_out / l_out
        turn_angle = float(np.arccos(np.clip(np.dot(u_in, u_out), -1.0, 1.0)))
        if turn_angle <= 1e-3 or turn_angle >= np.pi - 1e-3:
            _append_sampled_segment(out, cursor, p, ds)
            cursor = p.copy()
            continue

        trim = r * np.tan(turn_angle / 2.0)
        if trim > 0.5 * l_in or trim > 0.5 * l_out:
            _append_sampled_segment(out, cursor, p, ds)
            cursor = p.copy()
            continue

        t1 = p - u_in * trim
        t2 = p + u_out * trim
        _append_sampled_segment(out, cursor, t1, ds)
        kappa = (4.0 / 3.0) * np.tan(turn_angle / 4.0)
        c1 = t1 + kappa * r * u_in
        c2 = t2 - kappa * r * u_out
        _append_cubic_segment(out, t1, c1, c2, t2, ds)
        cursor = t2.copy()

    _append_sampled_segment(out, cursor, pts[-1], ds)
    arr = _dedupe(np.vstack(out))
    arr[0] = pts[0]
    arr[-1] = pts[-1]
    return arr


def _bezier_transfer_or_raw(
    points: np.ndarray,
    *,
    transfer_mode: str,
    turn_radius: float,
    sample_ds: float,
    start_heading: Optional[float],
    goal_heading: Optional[float],
) -> np.ndarray:
    pts = _dedupe(np.asarray(points, dtype=float).reshape(-1, 2))
    if transfer_mode != "dubins" or not np.isfinite(turn_radius) or float(turn_radius) <= 0.0:
        return pts
    return build_bezier_transfer_path(
        pts,
        sample_ds=sample_ds,
        turn_radius=turn_radius,
        start_heading=start_heading,
        goal_heading=goal_heading,
    )


def _bezier_transfer_candidates(
    points: np.ndarray,
    *,
    transfer_mode: str,
    turn_radius: float,
    sample_ds: float,
    start_heading: Optional[float],
    goal_heading: Optional[float],
) -> List[np.ndarray]:
    pts = _dedupe(np.asarray(points, dtype=float).reshape(-1, 2))
    if transfer_mode != "dubins" or not np.isfinite(turn_radius) or float(turn_radius) <= 0.0:
        return [pts]
    lead_scales = (2.5, 2.0, 1.5, 1.0, 0.8, 0.6, 0.45, 0.3)
    out: List[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    for lead_scale in lead_scales:
        cand = build_bezier_transfer_path(
            pts,
            sample_ds=sample_ds,
            turn_radius=turn_radius,
            start_heading=start_heading,
            goal_heading=goal_heading,
            lead_scale=lead_scale,
        )
        sig = tuple(int(round(float(v) * 1e6)) for v in np.asarray(cand, dtype=float).reshape(-1))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(cand)
    if not out:
        out.append(pts)
    return out


def _bezier_tangent_directions(
    points: np.ndarray,
    *,
    start_heading: Optional[float],
    goal_heading: Optional[float],
) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    out: List[np.ndarray] = []
    for i in range(pts.shape[0]):
        if i == 0 and start_heading is not None:
            v = np.array([np.cos(float(start_heading)), np.sin(float(start_heading))], dtype=float)
        elif i == pts.shape[0] - 1 and goal_heading is not None:
            v = np.array([np.cos(float(goal_heading)), np.sin(float(goal_heading))], dtype=float)
        elif i == 0:
            v = pts[1] - pts[0]
        elif i == pts.shape[0] - 1:
            v = pts[-1] - pts[-2]
        else:
            v = pts[i + 1] - pts[i - 1]
            if float(np.linalg.norm(v)) <= 1e-9:
                v = pts[i + 1] - pts[i]
        n = float(np.linalg.norm(v))
        if n <= 1e-9:
            v = np.array([1.0, 0.0], dtype=float)
        else:
            v = v / n
        out.append(v)
    return np.vstack(out)


def _cubic_bezier(p0: np.ndarray, c1: np.ndarray, c2: np.ndarray, p1: np.ndarray, t: float) -> np.ndarray:
    u = 1.0 - float(t)
    return (u ** 3) * p0 + 3.0 * (u ** 2) * t * c1 + 3.0 * u * (t ** 2) * c2 + (t ** 3) * p1


def _augment_two_point_transfer(
    points: np.ndarray,
    *,
    turn_radius: float,
    start_heading: Optional[float],
    goal_heading: Optional[float],
    lead_scale: float = 1.0,
) -> np.ndarray:
    pts = _dedupe(np.asarray(points, dtype=float).reshape(-1, 2))
    if pts.shape[0] != 2:
        return pts
    p0 = pts[0]
    p1 = pts[1]
    seg_len = float(np.linalg.norm(p1 - p0))
    if seg_len <= 1e-9:
        return pts
    lead = min(max(float(turn_radius) * float(lead_scale), 0.0), 0.25 * seg_len)
    if lead <= 1e-9:
        return pts
    raw: List[np.ndarray] = [p0.copy()]
    if start_heading is not None:
        raw.append(p0 + lead * np.array([np.cos(float(start_heading)), np.sin(float(start_heading))], dtype=float))
    if goal_heading is not None:
        raw.append(p1 - lead * np.array([np.cos(float(goal_heading)), np.sin(float(goal_heading))], dtype=float))
    raw.append(p1.copy())
    return _dedupe(np.vstack(raw))


def _append_sampled_segment(out: List[np.ndarray], a: np.ndarray, b: np.ndarray, ds: float) -> None:
    p0 = np.asarray(a, dtype=float).reshape(2)
    p1 = np.asarray(b, dtype=float).reshape(2)
    length = float(np.linalg.norm(p1 - p0))
    if length <= 1e-9:
        return
    n = max(1, int(np.ceil(length / max(float(ds), 1e-6))))
    for k in range(1, n + 1):
        out.append(p0 + (p1 - p0) * (k / n))


def _append_cubic_segment(
    out: List[np.ndarray],
    p0: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    p1: np.ndarray,
    ds: float,
) -> None:
    chord = float(np.linalg.norm(np.asarray(p1, dtype=float).reshape(2) - np.asarray(p0, dtype=float).reshape(2)))
    n = max(4, int(np.ceil(max(chord, float(ds)) / max(float(ds), 1e-6))))
    for k in range(1, n + 1):
        out.append(_cubic_bezier(p0, c1, c2, p1, k / n))


def _turn_aware_config(config: AvoidanceConfig, *, transfer_mode: str, turn_radius: float) -> AvoidanceConfig:
    if transfer_mode != "dubins" or not np.isfinite(turn_radius) or float(turn_radius) <= 0.0:
        return config
    return replace(
        config,
        inflation=max(float(config.inflation) + float(turn_radius), 0.0),
    )


def _straight_transfer_fallback_allowed(
    start: np.ndarray,
    goal: np.ndarray,
    *,
    start_heading: Optional[float],
    goal_heading: Optional[float],
    heading_tol_deg: float = 10.0,
) -> bool:
    p0 = np.asarray(start, dtype=float).reshape(2)
    p1 = np.asarray(goal, dtype=float).reshape(2)
    d = p1 - p0
    if float(np.linalg.norm(d)) <= 1e-9:
        return True
    direct_heading = float(np.arctan2(d[1], d[0]))
    tol = float(np.deg2rad(heading_tol_deg))

    def _ok(h: Optional[float]) -> bool:
        if h is None:
            return True
        diff = abs(((direct_heading - float(h) + np.pi) % (2.0 * np.pi)) - np.pi)
        return diff <= tol

    return _ok(start_heading) and _ok(goal_heading)


def _transfer_path_is_valid(
    points: np.ndarray,
    *,
    obstacles: Sequence[ObstaclePolygon],
    bounds: tuple[float, float, float, float],
    inflation: float,
    sample_ds: float,
    turn_radius: float,
    query_cache: Optional[ObstacleQueryCache] = None,
) -> bool:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2 or not np.all(np.isfinite(pts)):
        return False
    if not _path_within_bounds(pts, bounds):
        return False
    if obstacles and path_collides_inflated(
        pts,
        obstacles,
        inflation=inflation,
        sample_ds=sample_ds,
    ):
        return False
    if np.isfinite(turn_radius) and float(turn_radius) > 0.0 and not _path_respects_turn_radius(pts, float(turn_radius)):
        return False
    return True


def _path_within_bounds(points: np.ndarray, bounds: tuple[float, float, float, float], *, eps: float = 1e-6) -> bool:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    xmin, xmax, ymin, ymax = (float(v) for v in bounds)
    return bool(
        np.all(pts[:, 0] >= xmin - eps)
        and np.all(pts[:, 0] <= xmax + eps)
        and np.all(pts[:, 1] >= ymin - eps)
        and np.all(pts[:, 1] <= ymax + eps)
    )


def _path_respects_turn_radius(points: np.ndarray, turn_radius: float, *, tol: float = 0.95) -> bool:
    min_radius = _min_discrete_turn_radius(points)
    return min_radius + 1e-9 >= float(tol) * float(turn_radius)


def _min_discrete_turn_radius(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 3:
        return float("inf")
    best = float("inf")
    for a, b, c in zip(pts[:-2], pts[1:-1], pts[2:]):
        ab = float(np.linalg.norm(b - a))
        bc = float(np.linalg.norm(c - b))
        ac = float(np.linalg.norm(c - a))
        if min(ab, bc, ac) <= 1e-9:
            continue
        area2 = abs(_cross2(b - a, c - a))
        if area2 <= 1e-12:
            continue
        radius = (ab * bc * ac) / (2.0 * area2)
        if np.isfinite(radius):
            best = min(best, float(radius))
    return best


def _nearest_free_index(
    start_idx: tuple[int, int],
    to_pt,
    nx: int,
    ny: int,
    obstacles: Sequence[ObstaclePolygon],
    inflation: float,
    query_cache: Optional[ObstacleQueryCache] = None,
) -> tuple[int, int] | None:
    if not point_blocked(to_pt(start_idx), obstacles, inflation=inflation, query_cache=query_cache):
        return start_idx
    max_r = max(nx, ny)
    for r in range(1, max_r + 1):
        candidates: List[tuple[int, int]] = []
        for dx in range(-r, r + 1):
            candidates.append((start_idx[0] + dx, start_idx[1] - r))
            candidates.append((start_idx[0] + dx, start_idx[1] + r))
        for dy in range(-r + 1, r):
            candidates.append((start_idx[0] - r, start_idx[1] + dy))
            candidates.append((start_idx[0] + r, start_idx[1] + dy))
        for idx in candidates:
            if idx[0] < 0 or idx[0] >= nx or idx[1] < 0 or idx[1] >= ny:
                continue
            if not point_blocked(to_pt(idx), obstacles, inflation=inflation, query_cache=query_cache):
                return idx
    return None


def _string_pull(
    points: np.ndarray,
    obstacles: Sequence[ObstaclePolygon],
    config: AvoidanceConfig,
    *,
    query_cache: Optional[ObstacleQueryCache] = None,
) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] <= 2:
        return pts
    out: List[np.ndarray] = [pts[0].copy()]
    i = 0
    while i < pts.shape[0] - 1:
        j = pts.shape[0] - 1
        while j > i + 1:
            if not segment_collides_inflated(
                pts[i],
                pts[j],
                obstacles,
                inflation=config.inflation,
                sample_ds=config.sample_ds,
                query_cache=query_cache,
            ):
                break
            j -= 1
        out.append(pts[j].copy())
        i = j
    return _dedupe(np.vstack(out))


def _dedupe(points: np.ndarray, *, tol: float = 1e-9) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] == 0:
        return pts
    out = [pts[0].copy()]
    for p in pts[1:]:
        if float(np.linalg.norm(p - out[-1])) > tol:
            out.append(p.copy())
    return np.vstack(out)


def _sample_path_points(points: np.ndarray, *, sample_ds: float) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] <= 1:
        return pts.copy()
    out: List[np.ndarray] = [pts[0].copy()]
    ds = max(float(sample_ds), 1e-6)
    for a, b in zip(pts[:-1], pts[1:]):
        seg = np.asarray(b - a, dtype=float)
        dist = float(np.linalg.norm(seg))
        if dist <= 1e-12:
            continue
        n = max(1, int(np.ceil(dist / ds)))
        for k in range(1, n + 1):
            out.append(a + seg * (k / n))
    return np.vstack(out) if out else np.zeros((0, 2), dtype=float)


def _clean_polygon(vertices: np.ndarray, *, eps: float = 1e-9) -> np.ndarray:
    pts = np.asarray(vertices, dtype=float).reshape(-1, 2)
    if pts.shape[0] == 0:
        return pts
    out: List[np.ndarray] = []
    for p in pts:
        if not out or float(np.linalg.norm(p - out[-1])) > eps:
            out.append(np.asarray(p, dtype=float))
    if len(out) > 1 and float(np.linalg.norm(out[0] - out[-1])) <= eps:
        out.pop()
    return np.vstack(out) if out else np.zeros((0, 2), dtype=float)


def _point_in_polygon(point: np.ndarray, vertices: np.ndarray, *, eps: float = 1e-9) -> bool:
    p = np.asarray(point, dtype=float).reshape(2)
    pts = np.asarray(vertices, dtype=float).reshape(-1, 2)
    inside = False
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        ab = b - a
        ap = p - a
        if abs(_cross2(ab, ap)) <= eps and -eps <= float(np.dot(ap, ab)) <= float(np.dot(ab, ab)) + eps:
            return True
        if (a[1] > p[1]) != (b[1] > p[1]):
            denom = float(b[1] - a[1])
            if abs(denom) <= eps:
                continue
            x = float(a[0] + (p[1] - a[1]) * (b[0] - a[0]) / denom)
            if x > p[0]:
                inside = not inside
    return inside


def _point_polygon_distance(point: np.ndarray, vertices: np.ndarray) -> float:
    p = np.asarray(point, dtype=float).reshape(2)
    pts = np.asarray(vertices, dtype=float).reshape(-1, 2)
    best = float("inf")
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        best = min(best, _point_segment_distance(p, a, b))
    return float(best)


def _point_segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    p = np.asarray(point, dtype=float).reshape(2)
    p0 = np.asarray(a, dtype=float).reshape(2)
    p1 = np.asarray(b, dtype=float).reshape(2)
    d = p1 - p0
    denom = float(np.dot(d, d))
    if denom <= 1e-12:
        return float(np.linalg.norm(p - p0))
    t = min(max(float(np.dot(p - p0, d) / denom), 0.0), 1.0)
    q = p0 + t * d
    return float(np.linalg.norm(p - q))


def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, *, eps: float = 1e-9) -> bool:
    p = np.asarray(a, dtype=float).reshape(2)
    p2 = np.asarray(b, dtype=float).reshape(2)
    q = np.asarray(c, dtype=float).reshape(2)
    q2 = np.asarray(d, dtype=float).reshape(2)
    r = p2 - p
    s = q2 - q
    den = _cross2(r, s)
    qp = q - p
    if abs(den) <= eps:
        if abs(_cross2(qp, r)) > eps:
            return False
        rr = float(np.dot(r, r))
        if rr <= eps:
            return float(np.linalg.norm(p - q)) <= eps
        t0 = float(np.dot(q - p, r) / rr)
        t1 = float(np.dot(q2 - p, r) / rr)
        return max(min(t0, t1), 0.0) <= min(max(t0, t1), 1.0) + eps
    t = _cross2(qp, s) / den
    u = _cross2(qp, r) / den
    return -eps <= t <= 1.0 + eps and -eps <= u <= 1.0 + eps


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])
