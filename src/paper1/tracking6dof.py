from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from usv_model.disturbance import GaussianWrenchDisturbance
from usv_model.fossen6dof import Fossen6DOFUSV, VesselParameters

from .trajectory_generation import Trajectory2D


def wrap_to_pi(angle: float) -> float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class TrackingResult:
    ts: np.ndarray  # (n,)
    xs: np.ndarray  # (n,12)
    xy: np.ndarray  # (n,2)
    completion_time_s: float = 0.0
    reached_goal: bool = False
    terminal_position_error_m: float = float("inf")
    terminal_heading_error_rad: float = float("inf")


@dataclass(frozen=True)
class TransferValidationResult:
    feasible: bool
    path_length_m: float
    completion_time_s: float
    reached_goal: bool
    terminal_position_error_m: float
    terminal_heading_error_rad: float


def _remove_duplicate_points(points: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] <= 1:
        return pts
    keep = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p - keep[-1]) > tol:
            keep.append(p)
    if len(keep) == 1:
        keep.append(keep[0].copy())
    return np.asarray(keep, dtype=float)


def _segment_metrics(position: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    seg = np.asarray(b - a, dtype=float)
    length = float(np.linalg.norm(seg))
    if length <= 1e-12:
        return 0.0, float(np.linalg.norm(position - a)), 0.0
    tangent = seg / length
    rel = np.asarray(position - a, dtype=float)
    along = float(np.dot(rel, tangent))
    cross = float(-tangent[1] * rel[0] + tangent[0] * rel[1])
    return along, cross, length


def _advance_segment(
    pts: np.ndarray,
    seg_idx: int,
    position: np.ndarray,
    lookahead: float,
    waypoint_tol: float,
) -> int:
    idx = int(seg_idx)
    last = pts.shape[0] - 2
    while idx < last:
        along, _, seg_len = _segment_metrics(position, pts[idx], pts[idx + 1])
        dist_to_end = float(np.linalg.norm(position - pts[idx + 1]))
        if dist_to_end <= waypoint_tol or along >= seg_len - 0.25 * lookahead:
            idx += 1
            continue
        break
    return idx


def _empty_result() -> TrackingResult:
    return TrackingResult(ts=np.zeros((0,)), xs=np.zeros((0, 12)), xy=np.zeros((0, 2)))


def simulate_tracking(
    trajectory: Trajectory2D,
    *,
    r: float,
    u_des: float,
    yaw_rate_limit: float,
    dt: float,
    disturbance_std: float = 0.0,
    method: str = "rk4",
    model_params: Optional[VesselParameters] = None,
    kp: Optional[np.ndarray] = None,
    initial_heading: Optional[float] = None,
    goal_heading: Optional[float] = None,
    t_max_override: Optional[float] = None,
) -> TrackingResult:
    """Track a 2D polyline with LOS guidance and a Fossen-style 6-DOF inner loop."""
    pts = _remove_duplicate_points(np.asarray(trajectory.points, dtype=float))
    if pts.shape[0] < 2:
        return _empty_result()

    seg = pts[1:] - pts[:-1]
    seg_len = np.linalg.norm(seg, axis=1)
    valid = seg_len > 1e-9
    if not np.any(valid):
        return _empty_result()
    pts = np.vstack([pts[0], pts[1:][valid]])
    seg = pts[1:] - pts[:-1]
    seg_len = np.linalg.norm(seg, axis=1)
    psi_seg = np.arctan2(seg[:, 1], seg[:, 0])
    path_length = float(np.sum(seg_len))
    if path_length <= 1e-9:
        return _empty_result()

    if kp is None:
        kp = np.diag([1.0, 1.35, 1.3, 2.6, 2.8, 1.35])
    K = np.asarray(kp, dtype=float)
    if K.shape != (6, 6):
        raise ValueError("kp must be a 6x6 gain matrix.")

    params = model_params or VesselParameters()
    disturbance = None
    if disturbance_std > 0.0:
        std_vec = np.array([disturbance_std, disturbance_std, 0.15 * disturbance_std, 0.0, 0.0, disturbance_std])
        disturbance = GaussianWrenchDisturbance(mean=np.zeros(6), std=std_vec, seed=0)

    model = Fossen6DOFUSV(params=params, disturbance=disturbance)
    step_fn = model.step_rk4 if method.lower() == "rk4" else model.step_euler

    x0 = np.zeros(12)
    x0[0:2] = pts[0]
    x0[5] = float(initial_heading) if initial_heading is not None else psi_seg[0]
    x0[6] = float(max(u_des, 0.0))

    lookahead = float(max(2.0 * r, 1.5))
    waypoint_tol = float(max(0.45 * r, 0.6))
    goal_tol = float(max(0.35 * r, 0.5))
    heading_tol = float(np.deg2rad(12.0))
    plan_time = path_length / max(float(u_des), 1e-6)
    t_max = float(t_max_override) if t_max_override is not None else float(max(plan_time * 3.0 + 25.0, plan_time + 40.0))
    max_steps = int(np.ceil(t_max / dt)) + 1

    seg_state = {"idx": 0}
    final_heading = float(goal_heading) if goal_heading is not None else float(psi_seg[-1])

    ts = [0.0]
    xs = [x0.copy()]

    def control_fn(_: float, xk: np.ndarray) -> np.ndarray:
        eta = np.asarray(xk, dtype=float).reshape(12)[0:6]
        nu = np.asarray(xk, dtype=float).reshape(12)[6:12]
        position = eta[0:2]

        seg_state["idx"] = _advance_segment(pts, seg_state["idx"], position, lookahead, waypoint_tol)
        idx = seg_state["idx"]
        a = pts[idx]
        b = pts[idx + 1]
        along, cross, seg_length_local = _segment_metrics(position, a, b)
        tangent_heading = float(np.arctan2(b[1] - a[1], b[0] - a[0]))
        beta = float(np.arctan2(nu[1], max(abs(nu[0]), 0.15)))
        chi_los = tangent_heading - np.arctan2(cross, lookahead)
        psi_des = wrap_to_pi(chi_los - beta)
        psi_err = wrap_to_pi(psi_des - eta[5])

        dist_to_goal = float(np.linalg.norm(position - pts[-1]))
        if idx == pts.shape[0] - 2:
            u_cmd = min(float(u_des), max(0.12 * float(u_des), 0.28 * dist_to_goal + 0.08 * float(u_des)))
        else:
            remaining_on_seg = max(seg_length_local - along, 0.0)
            if remaining_on_seg < lookahead:
                u_cmd = min(float(u_des), max(0.3 * float(u_des), 0.32 * remaining_on_seg + 0.26 * float(u_des)))
            else:
                u_cmd = float(u_des)

        r_cmd = float(np.clip(0.65 * psi_err, -0.85 * yaw_rate_limit, 0.85 * yaw_rate_limit))
        acc_cmd = np.zeros(6, dtype=float)
        acc_cmd[0] = K[0, 0] * (u_cmd - nu[0])
        acc_cmd[1] = -K[1, 1] * nu[1] - 0.55 * cross
        acc_cmd[2] = -K[2, 2] * nu[2] - 1.4 * eta[2]
        acc_cmd[3] = -K[3, 3] * nu[3] - 3.0 * eta[3]
        acc_cmd[4] = -K[4, 4] * nu[4] - 3.5 * eta[4]
        acc_cmd[5] = K[5, 5] * (r_cmd - nu[5]) + 0.55 * psi_err

        tau = model._C(nu) @ nu + model._D(nu) @ nu + model._g(eta) + model.params.M @ acc_cmd
        return np.clip(tau, -model.params.control_limits, model.params.control_limits)

    reached_goal = False
    completion_time_s = 0.0

    for _ in range(max_steps - 1):
        xk = xs[-1]
        tk = ts[-1]
        tau = control_fn(tk, xk)
        x_next = step_fn(tk, xk, tau, dt)
        ts.append(tk + dt)
        xs.append(x_next)

        eta_next = x_next[0:6]
        position_next = eta_next[0:2]
        seg_state["idx"] = _advance_segment(pts, seg_state["idx"], position_next, lookahead, waypoint_tol)
        dist_to_goal = float(np.linalg.norm(position_next - pts[-1]))
        heading_err = abs(wrap_to_pi(float(eta_next[5] - final_heading)))
        if seg_state["idx"] >= pts.shape[0] - 2 and dist_to_goal <= goal_tol and heading_err <= heading_tol:
            reached_goal = True
            completion_time_s = ts[-1]
            break

    if not reached_goal:
        completion_time_s = float(ts[-1])

    ts_arr = np.asarray(ts, dtype=float)
    xs_arr = np.asarray(xs, dtype=float)
    xy = xs_arr[:, 0:2]
    terminal_position_error = float(np.linalg.norm(xy[-1] - pts[-1])) if xy.size else float("inf")
    terminal_heading_error = abs(wrap_to_pi(float(xs_arr[-1, 5] - final_heading))) if xs_arr.size else float("inf")

    return TrackingResult(
        ts=ts_arr,
        xs=xs_arr,
        xy=xy,
        completion_time_s=float(completion_time_s),
        reached_goal=bool(reached_goal),
        terminal_position_error_m=terminal_position_error,
        terminal_heading_error_rad=terminal_heading_error,
    )


def evaluate_open_transfer_path(
    points: np.ndarray,
    *,
    r: float,
    u_des: float,
    yaw_rate_limit: float,
    dt: float = 0.1,
    start_heading: Optional[float] = None,
    goal_heading: Optional[float] = None,
    disturbance_std: float = 0.0,
    method: str = "rk4",
    model_params: Optional[VesselParameters] = None,
    kp: Optional[np.ndarray] = None,
) -> TransferValidationResult:
    pts = _remove_duplicate_points(np.asarray(points, dtype=float))
    if pts.shape[0] < 2:
        heading_err = 0.0
        if start_heading is not None and goal_heading is not None:
            heading_err = abs(wrap_to_pi(float(goal_heading) - float(start_heading)))
        feasible = bool(pts.shape[0] >= 1 and heading_err <= np.deg2rad(10.0))
        return TransferValidationResult(
            feasible=feasible,
            path_length_m=0.0,
            completion_time_s=0.0,
            reached_goal=feasible,
            terminal_position_error_m=0.0,
            terminal_heading_error_rad=float(heading_err),
        )

    seg = np.diff(pts, axis=0)
    path_length = float(np.sum(np.linalg.norm(seg, axis=1)))
    trajectory = Trajectory2D(points=pts, turn_count_alg3=0, traj_version="transfer_validation_v1")
    plan_time = path_length / max(float(u_des), 1e-6)
    t_max = float(max(plan_time * 2.0 + 8.0, plan_time + 6.0))
    tracking = simulate_tracking(
        trajectory,
        r=r,
        u_des=u_des,
        yaw_rate_limit=yaw_rate_limit,
        dt=dt,
        disturbance_std=disturbance_std,
        method=method,
        model_params=model_params,
        kp=kp,
        initial_heading=start_heading,
        goal_heading=goal_heading,
        t_max_override=t_max,
    )
    heading_err = tracking.terminal_heading_error_rad
    if goal_heading is not None and tracking.xs.size:
        heading_err = abs(wrap_to_pi(float(tracking.xs[-1, 5] - float(goal_heading))))
    pos_tol = float(max(0.75 * r, 0.75))
    heading_tol = float(np.deg2rad(35.0))
    feasible = bool(
        tracking.xs.size
        and np.all(np.isfinite(tracking.xs))
        and np.isfinite(tracking.terminal_position_error_m)
        and np.isfinite(heading_err)
        and float(tracking.terminal_position_error_m) <= pos_tol
        and float(heading_err) <= heading_tol
    )
    return TransferValidationResult(
        feasible=feasible,
        path_length_m=path_length,
        completion_time_s=float(tracking.completion_time_s),
        reached_goal=bool(tracking.reached_goal),
        terminal_position_error_m=float(tracking.terminal_position_error_m),
        terminal_heading_error_rad=float(heading_err),
    )


def compute_turn_count_from_reference(trajectory: Trajectory2D, angle_threshold: float = np.deg2rad(15)) -> int:
    pts = np.asarray(trajectory.points, dtype=float)
    if len(pts) < 3:
        return 0
    seg = pts[1:] - pts[:-1]
    psi = np.arctan2(seg[:, 1], seg[:, 0])
    dpsi = np.array([wrap_to_pi(float(psi[i + 1] - psi[i])) for i in range(len(psi) - 1)])
    turns = int(np.sum(np.abs(dpsi) > angle_threshold))
    return turns
