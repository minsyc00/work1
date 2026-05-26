from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from .fusion_config import FusionPlanConfig, USVSurveyConfig
from .obstacle_avoidance import (
    AvoidanceConfig,
    ObstacleQueryCache,
    build_obstacle_query_cache,
    obstacles_to_polygons,
    segment_collides_inflated,
)
from .polygon_cells import ConvexCell


@dataclass(frozen=True)
class MacroVisitOrder:
    """Macro ordering over convex cells for one USV."""

    cell_ids: List[int]
    cost_estimate: float
    seed_method: str


def _pairwise_centers(cells: Sequence[ConvexCell]) -> tuple[list[int], np.ndarray]:
    ids = [int(c.id) for c in cells]
    centers = np.stack([np.asarray(c.centroid, dtype=float) for c in cells], axis=0)
    return ids, centers


def build_initial_macro_order_nearest_neighbor(
    cells: Sequence[ConvexCell],
    *,
    start_point: np.ndarray | None = None,
) -> MacroVisitOrder:
    if not cells:
        return MacroVisitOrder(cell_ids=[], cost_estimate=0.0, seed_method="nearest_neighbor")
    ids, centers = _pairwise_centers(cells)
    remaining = set(range(len(ids)))
    if start_point is None:
        current_idx = 0
    else:
        sp = np.asarray(start_point, dtype=float).reshape(2)
        current_idx = int(np.argmin(np.linalg.norm(centers - sp[None, :], axis=1)))
    order_local = [current_idx]
    remaining.remove(current_idx)
    cost = 0.0
    while remaining:
        prev = centers[order_local[-1]]
        nxt = min(remaining, key=lambda j: float(np.linalg.norm(centers[j] - prev)))
        cost += float(np.linalg.norm(centers[nxt] - prev))
        order_local.append(int(nxt))
        remaining.remove(int(nxt))
    return MacroVisitOrder(
        cell_ids=[ids[j] for j in order_local],
        cost_estimate=float(cost),
        seed_method="nearest_neighbor",
    )


def improve_order_two_opt_macro(
    order: MacroVisitOrder,
    cells: Iterable[ConvexCell],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    start_point: Optional[np.ndarray] = None,
    obstacles: Optional[Sequence[object]] = None,
    avoidance_config: Optional[AvoidanceConfig] = None,
    planning_bounds: Optional[tuple[float, float, float, float]] = None,
) -> MacroVisitOrder:
    """Fast macro-level 2-opt over cell centroids."""
    cell_list = list(cells)
    macro_query_cache = _build_macro_order_query_cache(
        fusion_cfg=fusion_cfg,
        obstacles=obstacles,
        avoidance_config=avoidance_config,
        planning_bounds=planning_bounds,
    )
    if len(order.cell_ids) < 4:
        return MacroVisitOrder(
            cell_ids=list(order.cell_ids),
            cost_estimate=_macro_order_cost(
                list(order.cell_ids),
                cell_list,
                survey_cfg=survey_cfg,
                fusion_cfg=fusion_cfg,
                start_point=start_point,
                obstacles=obstacles,
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
                transfer_cache={},
                obstacle_query_cache=macro_query_cache,
            ),
            seed_method=order.seed_method,
        )

    transfer_cache: Dict[tuple[object, ...], float] = {}
    best_ids = list(order.cell_ids)
    best_cost = _macro_order_cost(
        best_ids,
        cell_list,
        survey_cfg=survey_cfg,
        fusion_cfg=fusion_cfg,
        start_point=start_point,
        obstacles=obstacles,
        avoidance_config=avoidance_config,
        planning_bounds=planning_bounds,
        transfer_cache=transfer_cache,
        obstacle_query_cache=macro_query_cache,
    )
    improved = True
    while improved:
        improved = False
        n = len(best_ids)
        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                cand = best_ids[:i] + list(reversed(best_ids[i : j + 1])) + best_ids[j + 1 :]
                cand_cost = _macro_order_cost(
                    cand,
                    cell_list,
                    survey_cfg=survey_cfg,
                    fusion_cfg=fusion_cfg,
                    start_point=start_point,
                    obstacles=obstacles,
                    avoidance_config=avoidance_config,
                    planning_bounds=planning_bounds,
                    transfer_cache=transfer_cache,
                    obstacle_query_cache=macro_query_cache,
                )
                if cand_cost + 1e-9 < best_cost:
                    best_ids = cand
                    best_cost = cand_cost
                    improved = True
                    break
            if improved:
                break
    return MacroVisitOrder(
        cell_ids=best_ids,
        cost_estimate=float(best_cost),
        seed_method=f"{order.seed_method}+macro2opt",
    )


def _macro_order_cost(
    order_ids: Sequence[int],
    cells: Sequence[ConvexCell],
    *,
    survey_cfg: USVSurveyConfig,
    fusion_cfg: FusionPlanConfig,
    start_point: Optional[np.ndarray],
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    transfer_cache: Dict[tuple[object, ...], float],
    obstacle_query_cache: Optional[ObstacleQueryCache],
) -> float:
    by_id: Dict[int, ConvexCell] = {int(c.id): c for c in cells}
    obstacle_polys = obstacles_to_polygons(obstacles) if obstacles else []
    sample_ds = max(0.25 * survey_cfg.effective_swath_width(), 0.1)
    turn_radius = float(survey_cfg.resolved_turn_radius())
    total = 0.0
    prev = None if start_point is None else np.asarray(start_point, dtype=float).reshape(2)
    for cid in order_ids:
        cell = by_id.get(int(cid))
        if cell is None:
            continue
        cur = np.asarray(cell.centroid, dtype=float).reshape(2)
        if prev is not None:
            total += _transfer_length(
                prev,
                cur,
                None,
                None,
                turn_radius,
                fusion_cfg.transfer_mode,
                sample_ds=sample_ds,
                obstacles=obstacles,
                avoidance_enabled=bool(fusion_cfg.obstacle_avoidance),
                avoidance_config=avoidance_config,
                planning_bounds=planning_bounds,
                transfer_cache=transfer_cache,
                strict_dynamic_connectors=bool(fusion_cfg.strict_dynamic_connectors),
                obstacle_query_cache=obstacle_query_cache,
                obstacle_polys=obstacle_polys,
                fusion_cfg=fusion_cfg,
            )
        prev = cur
    return float(total)


def _transfer_length(
    a: np.ndarray,
    b: np.ndarray,
    ha: Optional[float],
    hb: Optional[float],
    turn_radius: float,
    transfer_mode: str,
    *,
    sample_ds: float,
    obstacles: Optional[Sequence[object]] = None,
    avoidance_enabled: bool = False,
    avoidance_config: Optional[AvoidanceConfig] = None,
    planning_bounds: Optional[tuple[float, float, float, float]] = None,
    transfer_cache: Optional[Dict[tuple[object, ...], float]] = None,
    strict_dynamic_connectors: bool = False,
    obstacle_query_cache: Optional[ObstacleQueryCache] = None,
    obstacle_polys: Optional[Sequence[object]] = None,
    fusion_cfg: Optional[FusionPlanConfig] = None,
) -> float:
    p0 = np.asarray(a, dtype=float).reshape(2)
    p1 = np.asarray(b, dtype=float).reshape(2)
    key = _transfer_cache_key(
        p0,
        p1,
        ha,
        hb,
        turn_radius,
        transfer_mode,
        avoidance_enabled and bool(obstacles),
        avoidance_config,
    )
    if transfer_cache is not None and key in transfer_cache:
        return float(transfer_cache[key])
    length = _macro_transfer_surrogate_cost(
        p0,
        p1,
        turn_radius=turn_radius,
        sample_ds=sample_ds,
        obstacles=obstacle_polys,
        avoidance_enabled=avoidance_enabled,
        avoidance_config=avoidance_config,
        planning_bounds=planning_bounds,
        obstacle_query_cache=obstacle_query_cache,
        fusion_cfg=fusion_cfg,
        strict_dynamic_connectors=strict_dynamic_connectors,
    )
    if transfer_cache is not None:
        transfer_cache[key] = length
    return length


def _macro_transfer_surrogate_cost(
    p0: np.ndarray,
    p1: np.ndarray,
    *,
    turn_radius: float,
    sample_ds: float,
    obstacles: Optional[Sequence[object]],
    avoidance_enabled: bool,
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
    obstacle_query_cache: Optional[ObstacleQueryCache],
    fusion_cfg: Optional[FusionPlanConfig],
    strict_dynamic_connectors: bool,
) -> float:
    geom = float(np.linalg.norm(np.asarray(p1, dtype=float) - np.asarray(p0, dtype=float)))
    if geom <= 1e-9:
        return 0.0
    cost = float(geom)
    if planning_bounds is not None:
        xmin, xmax, ymin, ymax = (float(v) for v in planning_bounds)
        if not (
            xmin <= float(p0[0]) <= xmax
            and ymin <= float(p0[1]) <= ymax
            and xmin <= float(p1[0]) <= xmax
            and ymin <= float(p1[1]) <= ymax
        ):
            return float("inf")
    if not avoidance_enabled or not obstacles:
        return cost
    cfg = avoidance_config or AvoidanceConfig()
    inflated_collision = bool(
        segment_collides_inflated(
            p0,
            p1,
            obstacles,
            inflation=float(cfg.inflation),
            sample_ds=max(float(sample_ds), float(cfg.sample_ds), 0.1),
            query_cache=obstacle_query_cache,
        )
    )
    if not inflated_collision:
        return cost
    penalty = max(10.0, 3.0 * geom)
    if np.isfinite(turn_radius) and turn_radius > 0.0:
        penalty += 2.0 * float(turn_radius)
    if strict_dynamic_connectors:
        penalty += max(5.0, geom)
    if fusion_cfg is not None and bool(fusion_cfg.obstacle_avoidance):
        penalty += 2.0
    return float(cost + penalty)


def _build_macro_order_query_cache(
    *,
    fusion_cfg: FusionPlanConfig,
    obstacles: Optional[Sequence[object]],
    avoidance_config: Optional[AvoidanceConfig],
    planning_bounds: Optional[tuple[float, float, float, float]],
) -> Optional[ObstacleQueryCache]:
    if not bool(fusion_cfg.obstacle_avoidance):
        return None
    if not obstacles or planning_bounds is None:
        return None
    cfg = avoidance_config or AvoidanceConfig()
    if not (bool(cfg.precomputed_occupancy_enabled) or bool(cfg.los_cache_enabled)):
        return None
    return build_obstacle_query_cache(
        obstacles,
        bounds=planning_bounds,
        config=cfg,
    )


def _transfer_cache_key(
    p0: np.ndarray,
    p1: np.ndarray,
    ha: Optional[float],
    hb: Optional[float],
    turn_radius: float,
    transfer_mode: str,
    avoidance_enabled: bool,
    avoidance_config: Optional[AvoidanceConfig],
) -> tuple[object, ...]:
    cfg_key = None
    if avoidance_config is not None:
        cfg_key = (
            round(float(avoidance_config.inflation), 6),
            round(float(avoidance_config.grid_resolution), 6),
        )
    return (
        tuple(np.round(np.asarray(p0, dtype=float), 6)),
        tuple(np.round(np.asarray(p1, dtype=float), 6)),
        None if ha is None else round(float(ha), 6),
        None if hb is None else round(float(hb), 6),
        round(float(turn_radius), 6) if np.isfinite(turn_radius) else "inf",
        str(transfer_mode),
        bool(avoidance_enabled),
        cfg_key,
    )
