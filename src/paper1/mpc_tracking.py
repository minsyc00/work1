from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .tracking6dof import TrackingResult, wrap_to_pi
from .trajectory_generation import Trajectory2D


@dataclass(frozen=True)
class MPCConfig:
    horizon: int = 20
    dt: float = 0.05
    yaw_rate_limit: float = 0.5
    v_ref: float = 1.0
    pos_w: float = 10.0
    yaw_w: float = 1.0
    yaw_rate_w: float = 0.1


def _build_reference(pts: np.ndarray, v_ref: float, dt: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    seg = pts[1:] - pts[:-1]
    seg_len = np.linalg.norm(seg, axis=1)
    seg_dir = seg / np.maximum(seg_len[:, None], 1e-12)
    psi_seg = np.arctan2(seg_dir[:, 1], seg_dir[:, 0])
    ts = [0.0]
    xs = [float(pts[0, 0])]
    ys = [float(pts[0, 1])]
    ps = [float(psi_seg[0])]
    t = 0.0
    for i in range(seg.shape[0]):
        d = float(seg_len[i])
        if d <= 1e-9:
            continue
        t_seg = d / max(v_ref, 1e-6)
        n = max(1, int(np.ceil(t_seg / dt)))
        for j in range(1, n + 1):
            s = j / n
            xs.append(float(pts[i, 0] + s * (pts[i + 1, 0] - pts[i, 0])))
            ys.append(float(pts[i, 1] + s * (pts[i + 1, 1] - pts[i, 1])))
            ps.append(float(psi_seg[i]))
            t += t_seg / n
            ts.append(t)
    return np.asarray(ts), np.asarray(xs), np.asarray(ys), np.asarray(ps)


def _simulate_step(x: np.ndarray, u: float, dt: float, v_ref: float) -> np.ndarray:
    out = x.copy()
    out[2] = wrap_to_pi(float(x[2] + u * dt))
    out[0] = float(x[0] + v_ref * np.cos(out[2]) * dt)
    out[1] = float(x[1] + v_ref * np.sin(out[2]) * dt)
    return out


def _mpc_choose_u(
    x0: np.ndarray,
    ref_xypsi: np.ndarray,
    cfg: MPCConfig,
    u_prev: float,
) -> float:
    cand = np.linspace(-cfg.yaw_rate_limit, cfg.yaw_rate_limit, 21)
    best_u = 0.0
    best_j = float("inf")
    for u in cand:
        x = x0.copy()
        j = cfg.yaw_rate_w * float((u - u_prev) ** 2)
        for k in range(ref_xypsi.shape[0]):
            x = _simulate_step(x, float(u), cfg.dt, cfg.v_ref)
            ex = float(x[0] - ref_xypsi[k, 0])
            ey = float(x[1] - ref_xypsi[k, 1])
            eth = wrap_to_pi(float(x[2] - ref_xypsi[k, 2]))
            j += cfg.pos_w * (ex * ex + ey * ey) + cfg.yaw_w * (eth * eth)
        if j < best_j:
            best_j = j
            best_u = float(u)
    return best_u


def simulate_tracking_mpc(
    trajectory: Trajectory2D,
    *,
    r: float,
    u_des: float,
    yaw_rate_limit: float,
    dt: float,
    disturbance_std: float = 0.0,
) -> TrackingResult:
    pts = np.asarray(trajectory.points, dtype=float)
    if pts.shape[0] < 2:
        return TrackingResult(ts=np.zeros((0,)), xs=np.zeros((0, 12)), xy=np.zeros((0, 2)))

    cfg = MPCConfig(dt=dt, yaw_rate_limit=yaw_rate_limit, v_ref=u_des)
    ts_ref, x_ref, y_ref, psi_ref = _build_reference(pts, cfg.v_ref, cfg.dt)
    n_steps = len(ts_ref)
    x = np.array([x_ref[0], y_ref[0], psi_ref[0]], dtype=float)
    u_prev = 0.0
    xs12 = np.zeros((n_steps, 12), dtype=float)
    ts = np.asarray(ts_ref, dtype=float)
    for i in range(n_steps):
        i1 = min(n_steps, i + cfg.horizon)
        ref = np.stack([x_ref[i:i1], y_ref[i:i1], psi_ref[i:i1]], axis=1)
        if ref.shape[0] == 0:
            ref = np.array([[x_ref[-1], y_ref[-1], psi_ref[-1]]], dtype=float)
        u = _mpc_choose_u(x, ref, cfg, u_prev)
        x = _simulate_step(x, u, cfg.dt, cfg.v_ref)
        u_prev = u
        xs12[i, 0] = x[0]
        xs12[i, 1] = x[1]
        xs12[i, 5] = x[2]
        xs12[i, 6] = cfg.v_ref
        xs12[i, 11] = u
    xy = xs12[:, 0:2]
    return TrackingResult(ts=ts, xs=xs12, xy=xy)

