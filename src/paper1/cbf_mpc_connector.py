from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Iterable, Optional, Sequence

import numpy as np

try:
    import cvxpy as cp
except Exception:  # pragma: no cover - optional dependency at import time
    cp = None

from .obstacle_avoidance import obstacle_to_polygon, path_clearance_report
from .tracking6dof import wrap_to_pi


@dataclass(frozen=True)
class CBFMPCConfig:
    horizon: int = 16
    dt: float = 0.25
    u_des: float = 1.0
    yaw_rate_limit: float = 0.5
    a_max: float = 0.4
    turn_radius_min: float = float("inf")
    cbf_alpha: float = 1.5
    slack_weight: float = 5000.0
    terminal_pos_weight: float = 150.0
    terminal_heading_weight: float = 40.0
    guide_resample_ds: float = 0.5
    solver_name: str = "osqp"
    max_linearization_iters: int = 2
    pos_weight: float = 12.0
    heading_weight: float = 3.0
    speed_weight: float = 0.5
    accel_weight: float = 0.2
    yaw_rate_weight: float = 0.4
    smooth_weight: float = 0.15
    trust_region_xy: float = 1.5
    trust_region_psi: float = 0.85
    trust_region_u: float = 0.8
    max_slack_tol: float = 0.1
    goal_box_m: float = 0.75
    goal_heading_box_rad: float = 0.65
    short_turn_length_factor: float = 2.0
    short_turn_heading_threshold_rad: float = 0.75


@dataclass(frozen=True)
class CBFMPCConnectorResult:
    feasible: bool
    path: np.ndarray
    controls: np.ndarray
    solver_status: str
    qp_solves: int
    avg_linearization_iters: float
    max_slack: float
    solve_time_s: float
    guide_source: str
    final_source: str


@dataclass(frozen=True)
class _EllipseObstacle:
    center: np.ndarray
    radii: np.ndarray


@dataclass(frozen=True)
class _QPSolveResult:
    feasible: bool
    states: np.ndarray
    controls: np.ndarray
    solver_status: str
    solve_time_s: float
    max_slack: float


def build_cbf_mpc_guided_connector(
    start: np.ndarray,
    goal: np.ndarray,
    *,
    guide_path: np.ndarray,
    guide_source: str,
    obstacles: Optional[Iterable[object]],
    bounds: tuple[float, float, float, float],
    inflation: float,
    start_heading: Optional[float],
    goal_heading: Optional[float],
    config: CBFMPCConfig,
) -> CBFMPCConnectorResult:
    p0 = np.asarray(start, dtype=float).reshape(2)
    p1 = np.asarray(goal, dtype=float).reshape(2)
    guide = _prepare_guide_path(guide_path, start=p0, goal=p1, ds=max(float(config.guide_resample_ds), 1e-3))
    if cp is None:
        return CBFMPCConnectorResult(
            feasible=False,
            path=np.zeros((0, 2), dtype=float),
            controls=np.zeros((0, 2), dtype=float),
            solver_status="cvxpy_missing",
            qp_solves=0,
            avg_linearization_iters=0.0,
            max_slack=float("inf"),
            solve_time_s=0.0,
            guide_source=str(guide_source),
            final_source="infeasible",
        )
    if guide.shape[0] < 2:
        return CBFMPCConnectorResult(
            feasible=False,
            path=np.zeros((0, 2), dtype=float),
            controls=np.zeros((0, 2), dtype=float),
            solver_status="guide_too_short",
            qp_solves=0,
            avg_linearization_iters=0.0,
            max_slack=float("inf"),
            solve_time_s=0.0,
            guide_source=str(guide_source),
            final_source="infeasible",
        )

    guide_heads = _path_headings(guide, heading_fallback=start_heading if start_heading is not None else goal_heading)
    ellipses = _ellipse_obstacles(obstacles, inflation=max(float(inflation), 0.0))
    start_psi = float(start_heading) if start_heading is not None else float(guide_heads[0])
    goal_psi = float(goal_heading) if goal_heading is not None else float(guide_heads[-1])
    start_speed = float(config.u_des)
    state = np.array([p0[0], p0[1], start_psi, start_speed], dtype=float)
    path_points: list[np.ndarray] = [p0.copy()]
    controls: list[np.ndarray] = []
    qp_solves = 0
    linearization_iters_used: list[int] = []
    max_slack = 0.0
    solve_time_total = 0.0
    status = "max_steps"
    guide_idx = 0
    max_outer_steps = max(int(np.ceil(_path_length(guide) / max(config.u_des * config.dt, 1e-3))) + 8, config.horizon + 4)

    for _ in range(max_outer_steps):
        if _goal_reached(state, p1, goal_psi, pos_tol=max(config.goal_box_m, 0.5), heading_tol=max(config.goal_heading_box_rad, 0.45)):
            status = "solved"
            break
        guide_idx = _advance_guide_index(guide, state[0:2], guide_idx)
        ref_states = _reference_segment(
            guide,
            guide_heads,
            guide_idx,
            state,
            horizon=int(config.horizon),
            u_des=float(config.u_des),
            dt=float(config.dt),
            goal_heading=goal_psi,
        )
        qp_result, iters_used = _solve_guided_mpc_step(
            state,
            ref_states,
            ellipses=ellipses,
            bounds=bounds,
            goal=p1,
            goal_heading=goal_psi,
            config=config,
        )
        qp_solves += max(1, iters_used)
        linearization_iters_used.append(max(1, iters_used))
        solve_time_total += float(qp_result.solve_time_s)
        max_slack = max(max_slack, float(qp_result.max_slack))
        if not qp_result.feasible:
            status = qp_result.solver_status
            if _raw_guide_passthrough_blocked(
                guide,
                start_heading=start_heading,
                goal_heading=goal_heading,
                config=config,
            ):
                status = f"{status}:short_turn_blocked"
            else:
                passthrough = _guide_passthrough_result(
                    guide,
                    guide_source=str(guide_source),
                    start=p0,
                    goal=p1,
                    start_heading=start_heading,
                    goal_heading=goal_heading,
                    obstacles=obstacles,
                    bounds=bounds,
                    inflation=max(float(inflation), 0.0),
                    config=config,
                    qp_solves=qp_solves,
                    linearization_iters_used=linearization_iters_used,
                    solve_time_total=solve_time_total,
                    solver_status=status,
                )
                if passthrough is not None:
                    return passthrough
            return CBFMPCConnectorResult(
                feasible=False,
                path=np.asarray(path_points, dtype=float).reshape(-1, 2),
                controls=np.asarray(controls, dtype=float).reshape(-1, 2) if controls else np.zeros((0, 2), dtype=float),
                solver_status=status,
                qp_solves=qp_solves,
                avg_linearization_iters=float(np.mean(linearization_iters_used)) if linearization_iters_used else 0.0,
                max_slack=max_slack,
                solve_time_s=solve_time_total,
                guide_source=str(guide_source),
                final_source="infeasible",
            )
        if not np.all(np.isfinite(qp_result.states)) or qp_result.states.shape[1] < 2:
            status = "nan_state"
            break
        state = np.asarray(qp_result.states[:, 1], dtype=float)
        controls.append(np.asarray(qp_result.controls[:, 0], dtype=float))
        path_points.append(np.asarray(state[0:2], dtype=float))

    if not _goal_reached(state, p1, goal_psi, pos_tol=max(config.goal_box_m, 0.5), heading_tol=max(config.goal_heading_box_rad, 0.45)):
        if _raw_guide_passthrough_blocked(
            guide,
            start_heading=start_heading,
            goal_heading=goal_heading,
            config=config,
        ):
            status = f"{status}:short_turn_blocked"
        else:
            passthrough = _guide_passthrough_result(
                guide,
                guide_source=str(guide_source),
                start=p0,
                goal=p1,
                start_heading=start_heading,
                goal_heading=goal_heading,
                obstacles=obstacles,
                bounds=bounds,
                inflation=max(float(inflation), 0.0),
                config=config,
                qp_solves=qp_solves,
                linearization_iters_used=linearization_iters_used,
                solve_time_total=solve_time_total,
                solver_status=status,
            )
            if passthrough is not None:
                return passthrough
        return CBFMPCConnectorResult(
            feasible=False,
            path=np.asarray(path_points, dtype=float).reshape(-1, 2),
            controls=np.asarray(controls, dtype=float).reshape(-1, 2) if controls else np.zeros((0, 2), dtype=float),
            solver_status=status,
            qp_solves=qp_solves,
            avg_linearization_iters=float(np.mean(linearization_iters_used)) if linearization_iters_used else 0.0,
            max_slack=max_slack,
            solve_time_s=solve_time_total,
            guide_source=str(guide_source),
            final_source="infeasible",
        )

    final_path = _dedupe(np.vstack([np.asarray(path_points, dtype=float), p1.reshape(1, 2)]))
    feasible = bool(np.isfinite(max_slack) and max_slack <= float(config.max_slack_tol))
    if not feasible:
        if _raw_guide_passthrough_blocked(
            guide,
            start_heading=start_heading,
            goal_heading=goal_heading,
            config=config,
        ):
            pass
        else:
            passthrough = _guide_passthrough_result(
                guide,
                guide_source=str(guide_source),
                start=p0,
                goal=p1,
                start_heading=start_heading,
                goal_heading=goal_heading,
                obstacles=obstacles,
                bounds=bounds,
                inflation=max(float(inflation), 0.0),
                config=config,
                qp_solves=qp_solves,
                linearization_iters_used=linearization_iters_used,
                solve_time_total=solve_time_total,
                solver_status="slack_too_large",
            )
            if passthrough is not None:
                return passthrough
    return CBFMPCConnectorResult(
        feasible=feasible,
        path=final_path if feasible else np.zeros((0, 2), dtype=float),
        controls=np.asarray(controls, dtype=float).reshape(-1, 2) if controls else np.zeros((0, 2), dtype=float),
        solver_status="solved" if feasible else "slack_too_large",
        qp_solves=qp_solves,
        avg_linearization_iters=float(np.mean(linearization_iters_used)) if linearization_iters_used else 0.0,
        max_slack=max_slack,
        solve_time_s=solve_time_total,
        guide_source=str(guide_source),
        final_source="cbf_mpc_guided" if feasible else "infeasible",
    )


def _guide_passthrough_result(
    guide: np.ndarray,
    *,
    guide_source: str,
    start: np.ndarray,
    goal: np.ndarray,
    start_heading: Optional[float],
    goal_heading: Optional[float],
    obstacles: Optional[Iterable[object]],
    bounds: tuple[float, float, float, float],
    inflation: float,
    config: CBFMPCConfig,
    qp_solves: int,
    linearization_iters_used: Sequence[int],
    solve_time_total: float,
    solver_status: str,
) -> Optional[CBFMPCConnectorResult]:
    path = _dedupe(np.asarray(guide, dtype=float).reshape(-1, 2))
    if path.shape[0] < 2:
        return None
    xmin, xmax, ymin, ymax = (float(v) for v in bounds)
    if np.any(path[:, 0] < xmin - 1e-9) or np.any(path[:, 0] > xmax + 1e-9) or np.any(path[:, 1] < ymin - 1e-9) or np.any(path[:, 1] > ymax + 1e-9):
        return None
    report = path_clearance_report(
        path,
        obstacles,
        inflation=max(float(inflation), 0.0),
        sample_ds=0.1,
    )
    if report.raw_collision or report.inflated_collision:
        return None
    path_len = _path_length(path)
    heading_delta = 0.0
    if start_heading is not None and goal_heading is not None:
        heading_delta = abs(wrap_to_pi(float(goal_heading) - float(start_heading)))
    if (
        np.isfinite(float(config.turn_radius_min))
        and float(config.turn_radius_min) > 0.0
        and path_len < float(config.short_turn_length_factor) * float(config.turn_radius_min)
        and heading_delta > float(config.short_turn_heading_threshold_rad)
    ):
        return None
    return CBFMPCConnectorResult(
        feasible=True,
        path=path,
        controls=np.zeros((0, 2), dtype=float),
        solver_status=f"guide_passthrough:{solver_status}",
        qp_solves=int(qp_solves),
        avg_linearization_iters=float(np.mean(linearization_iters_used)) if linearization_iters_used else 0.0,
        max_slack=0.0,
        solve_time_s=float(solve_time_total),
        guide_source=str(guide_source),
        final_source="cbf_mpc_guided",
    )


def _raw_guide_passthrough_blocked(
    guide: np.ndarray,
    *,
    start_heading: Optional[float],
    goal_heading: Optional[float],
    config: CBFMPCConfig,
) -> bool:
    path = _dedupe(np.asarray(guide, dtype=float).reshape(-1, 2))
    path_len = _path_length(path)
    heading_delta = 0.0
    if start_heading is not None and goal_heading is not None:
        heading_delta = abs(wrap_to_pi(float(goal_heading) - float(start_heading)))
    return bool(
        np.isfinite(float(config.turn_radius_min))
        and float(config.turn_radius_min) > 0.0
        and path_len < float(config.short_turn_length_factor) * float(config.turn_radius_min)
        and heading_delta > float(config.short_turn_heading_threshold_rad)
    )


def _solve_guided_mpc_step(
    state0: np.ndarray,
    ref_states: np.ndarray,
    *,
    ellipses: Sequence[_EllipseObstacle],
    bounds: tuple[float, float, float, float],
    goal: np.ndarray,
    goal_heading: float,
    config: CBFMPCConfig,
) -> tuple[_QPSolveResult, int]:
    prev = np.asarray(ref_states, dtype=float)
    best: Optional[_QPSolveResult] = None
    iters_used = 0
    for it in range(max(1, int(config.max_linearization_iters))):
        candidate = _solve_linearized_qp(
            state0,
            prev,
            ellipses=ellipses,
            bounds=bounds,
            goal=goal,
            goal_heading=goal_heading,
            config=config,
        )
        iters_used = it + 1
        if not candidate.feasible:
            return candidate, iters_used
        best = candidate
        cand_states = np.asarray(candidate.states, dtype=float).T
        delta = float(np.max(np.abs(cand_states - prev)))
        prev = cand_states
        if delta <= 5e-2:
            break
    assert best is not None
    return best, iters_used


def _solve_linearized_qp(
    state0: np.ndarray,
    prev_states: np.ndarray,
    *,
    ellipses: Sequence[_EllipseObstacle],
    bounds: tuple[float, float, float, float],
    goal: np.ndarray,
    goal_heading: float,
    config: CBFMPCConfig,
) -> _QPSolveResult:
    horizon = int(config.horizon)
    n_obs = len(ellipses)
    x = cp.Variable(horizon + 1)
    y = cp.Variable(horizon + 1)
    psi = cp.Variable(horizon + 1)
    u = cp.Variable(horizon + 1)
    a = cp.Variable(horizon)
    r = cp.Variable(horizon)
    slack_obs = cp.Variable((n_obs, horizon + 1), nonneg=True) if n_obs else None

    cons = [
        x[0] == float(state0[0]),
        y[0] == float(state0[1]),
        psi[0] == float(state0[2]),
        u[0] == float(state0[3]),
    ]
    xmin, xmax, ymin, ymax = (float(v) for v in bounds)
    dt = float(config.dt)
    trust_xy = float(config.trust_region_xy)
    trust_psi = float(config.trust_region_psi)
    trust_u = float(config.trust_region_u)
    finite_turn_radius = np.isfinite(config.turn_radius_min) and float(config.turn_radius_min) > 0.0

    for k in range(horizon):
        xbar = float(prev_states[k, 0])
        ybar = float(prev_states[k, 1])
        psibar = float(prev_states[k, 2])
        ubar = float(prev_states[k, 3])
        cbar = float(np.cos(psibar))
        sbar = float(np.sin(psibar))
        x_aff = cbar * u[k] - ubar * sbar * psi[k] + ubar * sbar * psibar
        y_aff = sbar * u[k] + ubar * cbar * psi[k] - ubar * cbar * psibar
        cons.extend(
            [
                x[k + 1] == x[k] + dt * x_aff,
                y[k + 1] == y[k] + dt * y_aff,
                psi[k + 1] == psi[k] + dt * r[k],
                u[k + 1] == u[k] + dt * a[k],
                u[k] >= 0.0,
                u[k] <= float(config.u_des),
                cp.abs(a[k]) <= float(config.a_max),
                cp.abs(r[k]) <= float(config.yaw_rate_limit),
                x[k] >= xmin,
                x[k] <= xmax,
                y[k] >= ymin,
                y[k] <= ymax,
                cp.abs(x[k] - xbar) <= trust_xy,
                cp.abs(y[k] - ybar) <= trust_xy,
                cp.abs(psi[k] - psibar) <= trust_psi,
                cp.abs(u[k] - ubar) <= trust_u,
            ]
        )
        if finite_turn_radius:
            cons.extend(
                [
                    r[k] <= u[k] / float(config.turn_radius_min),
                    -r[k] <= u[k] / float(config.turn_radius_min),
                ]
            )

    cons.extend(
        [
            u[horizon] >= 0.0,
            u[horizon] <= float(config.u_des),
            x[horizon] >= xmin,
            x[horizon] <= xmax,
            y[horizon] >= ymin,
            y[horizon] <= ymax,
            cp.abs(x[horizon] - float(prev_states[horizon, 0])) <= trust_xy,
            cp.abs(y[horizon] - float(prev_states[horizon, 1])) <= trust_xy,
            cp.abs(psi[horizon] - float(prev_states[horizon, 2])) <= trust_psi,
            cp.abs(u[horizon] - float(prev_states[horizon, 3])) <= trust_u,
        ]
    )

    if n_obs:
        for oi, obs in enumerate(ellipses):
            for k in range(horizon + 1):
                h_lin = _linearized_barrier(x[k], y[k], prev_states[k, 0:2], obs)
                cons.append(h_lin + slack_obs[oi, k] >= 0.0)

    ref_x = prev_states[:, 0]
    ref_y = prev_states[:, 1]
    ref_psi = prev_states[:, 2]
    ref_u = prev_states[:, 3]
    obj = 0.0
    for k in range(horizon):
        obj += float(config.pos_weight) * (cp.square(x[k] - ref_x[k]) + cp.square(y[k] - ref_y[k]))
        obj += float(config.heading_weight) * cp.square(psi[k] - ref_psi[k])
        obj += float(config.speed_weight) * cp.square(u[k] - ref_u[k])
        obj += float(config.accel_weight) * cp.square(a[k])
        obj += float(config.yaw_rate_weight) * cp.square(r[k])
        if k > 0:
            obj += float(config.smooth_weight) * (cp.square(a[k] - a[k - 1]) + cp.square(r[k] - r[k - 1]))

    obj += float(config.terminal_pos_weight) * (cp.square(x[horizon] - float(goal[0])) + cp.square(y[horizon] - float(goal[1])))
    obj += float(config.terminal_heading_weight) * cp.square(psi[horizon] - float(goal_heading))

    remaining_goal = float(np.linalg.norm(prev_states[horizon, 0:2] - np.asarray(goal, dtype=float)))
    if remaining_goal <= max(float(config.goal_box_m), 0.75) * 2.0:
        cons.extend(
            [
                cp.abs(x[horizon] - float(goal[0])) <= float(config.goal_box_m),
                cp.abs(y[horizon] - float(goal[1])) <= float(config.goal_box_m),
                cp.abs(psi[horizon] - float(goal_heading)) <= float(config.goal_heading_box_rad),
            ]
        )

    if n_obs:
        obj += float(config.slack_weight) * cp.sum(slack_obs)

    prob = cp.Problem(cp.Minimize(obj), cons)
    t0 = time.perf_counter()
    try:
        solver = cp.OSQP if str(config.solver_name).lower() == "osqp" else None
        if solver is cp.OSQP:
            prob.solve(
                solver=solver,
                warm_start=True,
                verbose=False,
                max_iter=20000,
                eps_abs=1e-4,
                eps_rel=1e-4,
            )
        else:
            prob.solve(solver=solver, warm_start=True, verbose=False)
    except Exception as exc:
        return _QPSolveResult(
            feasible=False,
            states=np.zeros((4, horizon + 1), dtype=float),
            controls=np.zeros((2, horizon), dtype=float),
            solver_status=f"solver_error:{type(exc).__name__}",
            solve_time_s=time.perf_counter() - t0,
            max_slack=float("inf"),
        )

    if prob.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        return _QPSolveResult(
            feasible=False,
            states=np.zeros((4, horizon + 1), dtype=float),
            controls=np.zeros((2, horizon), dtype=float),
            solver_status=str(prob.status),
            solve_time_s=time.perf_counter() - t0,
            max_slack=float("inf"),
        )

    states = np.vstack([x.value, y.value, psi.value, u.value]).astype(float)
    ctrls = np.vstack([a.value, r.value]).astype(float)
    max_slack = 0.0
    if n_obs:
        max_slack = float(np.max(np.asarray(slack_obs.value, dtype=float)))
    return _QPSolveResult(
        feasible=bool(np.all(np.isfinite(states)) and np.all(np.isfinite(ctrls))),
        states=states,
        controls=ctrls,
        solver_status=str(prob.status),
        solve_time_s=time.perf_counter() - t0,
        max_slack=max_slack,
    )


def _linearized_barrier(
    x_var,
    y_var,
    ref_xy: np.ndarray,
    obs: _EllipseObstacle,
):
    p = np.asarray(ref_xy, dtype=float).reshape(2)
    c = np.asarray(obs.center, dtype=float).reshape(2)
    a = max(float(obs.radii[0]), 1e-6)
    b = max(float(obs.radii[1]), 1e-6)
    dx = float(p[0] - c[0])
    dy = float(p[1] - c[1])
    hbar = (dx / a) ** 2 + (dy / b) ** 2 - 1.0
    grad_x = 2.0 * dx / (a * a)
    grad_y = 2.0 * dy / (b * b)
    if abs(grad_x) + abs(grad_y) <= 1e-9:
        grad_x = 1.0 / a
        grad_y = 0.0
    return float(hbar) + float(grad_x) * (x_var - float(p[0])) + float(grad_y) * (y_var - float(p[1]))


def _prepare_guide_path(points: np.ndarray, *, start: np.ndarray, goal: np.ndarray, ds: float) -> np.ndarray:
    pts = _dedupe(np.asarray(points, dtype=float).reshape(-1, 2))
    if pts.shape[0] < 2:
        return np.zeros((0, 2), dtype=float)
    if np.linalg.norm(pts[0] - start) > 1e-9:
        pts = np.vstack([start.reshape(1, 2), pts])
    else:
        pts[0] = np.asarray(start, dtype=float)
    if np.linalg.norm(pts[-1] - goal) > 1e-9:
        pts = np.vstack([pts, goal.reshape(1, 2)])
    else:
        pts[-1] = np.asarray(goal, dtype=float)
    return _resample_polyline(pts, max(ds, 1e-3))


def _reference_segment(
    guide: np.ndarray,
    guide_heads: np.ndarray,
    guide_idx: int,
    state: np.ndarray,
    *,
    horizon: int,
    u_des: float,
    dt: float,
    goal_heading: float,
) -> np.ndarray:
    step_ds = max(u_des * dt, 1e-3)
    local_guide = np.asarray(guide[max(0, int(guide_idx)) :], dtype=float).reshape(-1, 2)
    if local_guide.shape[0] < 2:
        local_guide = np.vstack([guide[-2], guide[-1]])
    ref_path = _resample_polyline(local_guide, step_ds)
    if ref_path.shape[0] < horizon + 1:
        pad = np.repeat(ref_path[-1:].copy(), horizon + 1 - ref_path.shape[0], axis=0)
        ref_xy = np.vstack([ref_path, pad])
    else:
        ref_xy = ref_path[: horizon + 1]
    local_heads = _path_headings(ref_xy, heading_fallback=float(state[2]))
    ref_psi = _align_headings(local_heads, state[2], goal_heading=goal_heading)
    ref_u = np.full((horizon + 1,), float(u_des), dtype=float)
    ref = np.column_stack([ref_xy[:, 0], ref_xy[:, 1], ref_psi, ref_u])
    ref[0, :] = np.array([state[0], state[1], state[2], state[3]], dtype=float)
    return ref


def _align_headings(headings: np.ndarray, start_heading: float, *, goal_heading: float) -> np.ndarray:
    hs = np.asarray(headings, dtype=float).reshape(-1)
    if hs.size == 0:
        return hs
    out = np.zeros_like(hs)
    out[0] = float(start_heading)
    for i in range(1, hs.size):
        out[i] = out[i - 1] + wrap_to_pi(float(hs[i] - hs[i - 1]))
    goal_aligned = out[-1] + wrap_to_pi(float(goal_heading - out[-1]))
    out[-1] = goal_aligned
    return out


def _path_headings(points: np.ndarray, *, heading_fallback: Optional[float]) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return np.asarray([0.0 if heading_fallback is None else float(heading_fallback)], dtype=float)
    diff = pts[1:] - pts[:-1]
    heads = np.arctan2(diff[:, 1], diff[:, 0])
    out = np.empty((pts.shape[0],), dtype=float)
    out[:-1] = heads
    out[-1] = heads[-1]
    if heading_fallback is not None:
        out[0] = float(heading_fallback)
    return out


def _ellipse_obstacles(obstacles: Optional[Iterable[object]], *, inflation: float) -> list[_EllipseObstacle]:
    out: list[_EllipseObstacle] = []
    if obstacles is None:
        return out
    for obstacle in obstacles:
        poly = obstacle_to_polygon(obstacle)
        verts = np.asarray(poly.vertices, dtype=float).reshape(-1, 2)
        if verts.shape[0] < 3:
            continue
        xmin = float(np.min(verts[:, 0]))
        xmax = float(np.max(verts[:, 0]))
        ymin = float(np.min(verts[:, 1]))
        ymax = float(np.max(verts[:, 1]))
        center = np.array([0.5 * (xmin + xmax), 0.5 * (ymin + ymax)], dtype=float)
        radii = np.array(
            [
                max(0.5 * (xmax - xmin) + float(inflation), 1e-3),
                max(0.5 * (ymax - ymin) + float(inflation), 1e-3),
            ],
            dtype=float,
        )
        out.append(_EllipseObstacle(center=center, radii=radii))
    return out


def _advance_guide_index(guide: np.ndarray, position: np.ndarray, start_idx: int) -> int:
    pts = np.asarray(guide, dtype=float).reshape(-1, 2)
    p = np.asarray(position, dtype=float).reshape(2)
    lo = max(0, int(start_idx))
    hi = pts.shape[0]
    dists = np.linalg.norm(pts[lo:hi] - p[None, :], axis=1)
    idx = int(lo + int(np.argmin(dists)))
    while idx < pts.shape[0] - 2 and float(np.linalg.norm(pts[idx + 1] - p)) <= float(np.linalg.norm(pts[idx] - p)) + 0.05:
        idx += 1
    return idx


def _goal_reached(state: np.ndarray, goal: np.ndarray, goal_heading: float, *, pos_tol: float, heading_tol: float) -> bool:
    pos_err = float(np.linalg.norm(np.asarray(state[0:2], dtype=float) - np.asarray(goal, dtype=float)))
    heading_err = abs(wrap_to_pi(float(state[2] - goal_heading)))
    return bool(pos_err <= pos_tol and heading_err <= heading_tol)


def _resample_polyline(points: np.ndarray, ds: float) -> np.ndarray:
    pts = _dedupe(np.asarray(points, dtype=float).reshape(-1, 2))
    if pts.shape[0] < 2:
        return pts
    seg = pts[1:] - pts[:-1]
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(cum[-1])
    if total <= 1e-9:
        return np.vstack([pts[0], pts[-1]])
    samples = np.arange(0.0, total, max(ds, 1e-3))
    if total - samples[-1] > 1e-9:
        samples = np.append(samples, total)
    out = []
    for s in samples:
        idx = int(np.searchsorted(cum, s, side="right") - 1)
        idx = min(max(idx, 0), len(seg_len) - 1)
        local = s - cum[idx]
        alpha = 0.0 if seg_len[idx] <= 1e-9 else float(local / seg_len[idx])
        out.append(pts[idx] + alpha * (pts[idx + 1] - pts[idx]))
    return _dedupe(np.asarray(out, dtype=float))


def _mean_step(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 1.0
    return float(np.mean(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _path_length(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _dedupe(points: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] <= 1:
        return pts
    out = [pts[0]]
    for p in pts[1:]:
        if float(np.linalg.norm(p - out[-1])) > tol:
            out.append(p.copy())
    if len(out) == 1:
        out.append(out[0].copy())
    return np.asarray(out, dtype=float)
