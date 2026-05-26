from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple

import numpy as np

from .disturbance import BaseDisturbance


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(v, dtype=float).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)


def _coriolis_from_mass(M: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """Fossen-style Coriolis matrix for a constant 6x6 mass matrix."""
    nu = np.asarray(nu, dtype=float).reshape(6)
    M = np.asarray(M, dtype=float).reshape(6, 6)
    nu1 = nu[0:3]
    nu2 = nu[3:6]
    M11 = M[0:3, 0:3]
    M12 = M[0:3, 3:6]
    M21 = M[3:6, 0:3]
    M22 = M[3:6, 3:6]

    a = M11 @ nu1 + M12 @ nu2
    b = M21 @ nu1 + M22 @ nu2

    C = np.zeros((6, 6), dtype=float)
    C[0:3, 3:6] = -_skew(a)
    C[3:6, 0:3] = -_skew(a)
    C[3:6, 3:6] = -_skew(b)
    return C


@dataclass
class VesselParameters:
    """Physical parameters for a 6-DOF surface vessel in Fossen form."""

    mass: float = 500.0  # kg
    inertia_diag: np.ndarray = field(
        default_factory=lambda: np.array([120.0, 180.0, 200.0], dtype=float)
    )
    cg: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))

    # Positive diagonal added-mass magnitudes. They are added to the rigid-body inertia.
    added_mass_diag: np.ndarray = field(
        default_factory=lambda: np.array([60.0, 120.0, 180.0, 15.0, 20.0, 90.0], dtype=float)
    )

    linear_damping: np.ndarray = field(
        default_factory=lambda: np.array([75.0, 165.0, 220.0, 45.0, 55.0, 220.0], dtype=float)
    )
    quadratic_damping: np.ndarray = field(
        default_factory=lambda: np.array([85.0, 260.0, 320.0, 35.0, 45.0, 420.0], dtype=float)
    )

    # Small-angle hydrostatic restoring coefficients for a surface vessel.
    restoring_stiffness: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 1400.0, 2200.0, 2600.0, 0.0], dtype=float)
    )

    # Conservative actuator limits used by the tracker.
    control_limits: np.ndarray = field(
        default_factory=lambda: np.array([2500.0, 2000.0, 2800.0, 900.0, 900.0, 1600.0], dtype=float)
    )

    def __post_init__(self) -> None:
        self.inertia_diag = np.asarray(self.inertia_diag, dtype=float).reshape(3)
        self.cg = np.asarray(self.cg, dtype=float).reshape(3)
        self.added_mass_diag = np.asarray(self.added_mass_diag, dtype=float).reshape(6)
        self.linear_damping = np.asarray(self.linear_damping, dtype=float).reshape(6)
        self.quadratic_damping = np.asarray(self.quadratic_damping, dtype=float).reshape(6)
        self.restoring_stiffness = np.asarray(self.restoring_stiffness, dtype=float).reshape(6)
        self.control_limits = np.asarray(self.control_limits, dtype=float).reshape(6)

    @property
    def M_rb(self) -> np.ndarray:
        """Rigid-body inertia matrix with optional center-of-gravity offset."""
        m = float(self.mass)
        rg = np.asarray(self.cg, dtype=float)
        I3 = np.eye(3, dtype=float)
        Srg = _skew(rg)
        I_b = np.diag(self.inertia_diag)
        upper = np.hstack((m * I3, -m * Srg))
        lower = np.hstack((m * Srg, I_b))
        return np.vstack((upper, lower))

    @property
    def M_a(self) -> np.ndarray:
        """Diagonal added-mass matrix using positive magnitude convention."""
        return np.diag(self.added_mass_diag)

    @property
    def M(self) -> np.ndarray:
        """Total inertia matrix M = M_RB + M_A."""
        return self.M_rb + self.M_a


class Fossen6DOFUSV:
    """6-DOF Fossen-style USV model with rigid-body, added-mass and hydrostatics."""

    def __init__(
        self,
        params: Optional[VesselParameters] = None,
        disturbance: Optional[BaseDisturbance] = None,
    ) -> None:
        self.params = params or VesselParameters()
        self.disturbance = disturbance

    # --- Kinematics helpers ---
    @staticmethod
    def _rotation_matrix(phi: float, theta: float, psi: float) -> np.ndarray:
        """Body-to-inertial rotation matrix using ZYX Euler angles."""
        cphi, sphi = np.cos(phi), np.sin(phi)
        cth, sth = np.cos(theta), np.sin(theta)
        cpsi, spsi = np.cos(psi), np.sin(psi)

        Rz = np.array([[cpsi, -spsi, 0.0], [spsi, cpsi, 0.0], [0.0, 0.0, 1.0]])
        Ry = np.array([[cth, 0.0, sth], [0.0, 1.0, 0.0], [-sth, 0.0, cth]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cphi, -sphi], [0.0, sphi, cphi]])
        return Rz @ Ry @ Rx

    @staticmethod
    def _T_euler(phi: float, theta: float) -> np.ndarray:
        """Transformation from body rates [p,q,r] to Euler-angle rates."""
        cphi, sphi = np.cos(phi), np.sin(phi)
        cth = np.cos(theta)

        if np.isclose(cth, 0.0):
            cth = 1e-6

        return np.array(
            [
                [1.0, np.sin(phi) * np.tan(theta), np.cos(phi) * np.tan(theta)],
                [0.0, cphi, -sphi],
                [0.0, sphi / cth, cphi / cth],
            ]
        )

    def _J(self, eta: np.ndarray) -> np.ndarray:
        """6x6 transformation matrix J(eta) such that eta_dot = J(eta) * nu."""
        phi, theta, psi = eta[3], eta[4], eta[5]
        R = self._rotation_matrix(phi, theta, psi)
        T = self._T_euler(phi, theta)
        J = np.zeros((6, 6))
        J[0:3, 0:3] = R
        J[3:6, 3:6] = T
        return J

    # --- Dynamics helpers ---
    def _C(self, nu: np.ndarray) -> np.ndarray:
        """Rigid-body plus added-mass Coriolis/centripetal matrix."""
        C_rb = _coriolis_from_mass(self.params.M_rb, nu)
        C_a = _coriolis_from_mass(self.params.M_a, nu)
        return C_rb + C_a

    def _D(self, nu: np.ndarray) -> np.ndarray:
        """Linear + quadratic diagonal damping."""
        nu = np.asarray(nu, dtype=float).reshape(6)
        coeff = self.params.linear_damping + self.params.quadratic_damping * np.abs(nu)
        return np.diag(coeff)

    def _g(self, eta: np.ndarray) -> np.ndarray:
        """Small-angle hydrostatic restoring forces and moments around equilibrium."""
        eta = np.asarray(eta, dtype=float).reshape(6)
        g_vec = np.zeros(6, dtype=float)
        g_vec[2] = self.params.restoring_stiffness[2] * eta[2]
        g_vec[3] = self.params.restoring_stiffness[3] * np.sin(eta[3])
        g_vec[4] = self.params.restoring_stiffness[4] * np.sin(eta[4])
        return g_vec

    # --- Continuous-time dynamics ---
    def dynamics(
        self,
        t: float,
        state: np.ndarray,
        control: np.ndarray,
    ) -> np.ndarray:
        """Compute x_dot = f(t, x, tau) for the 6-DOF vessel."""
        x = np.asarray(state, dtype=float).reshape(12)
        tau_ctrl = np.asarray(control, dtype=float).reshape(6)

        eta = x[0:6]
        nu = x[6:12]

        M = self.params.M
        C = self._C(nu)
        D = self._D(nu)
        g_vec = self._g(eta)

        if self.disturbance is not None:
            tau_dist = self.disturbance.sample(t, x, tau_ctrl)
        else:
            tau_dist = np.zeros(6)

        tau = tau_ctrl + tau_dist

        J = self._J(eta)
        eta_dot = J @ nu

        rhs = tau - C @ nu - D @ nu - g_vec
        nu_dot = np.linalg.solve(M, rhs)

        x_dot = np.zeros_like(x)
        x_dot[0:6] = eta_dot
        x_dot[6:12] = nu_dot
        return x_dot

    # --- Integrators ---
    def step_euler(
        self,
        t: float,
        state: np.ndarray,
        control: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        x_dot = self.dynamics(t, state, control)
        return np.asarray(state, dtype=float).reshape(12) + dt * x_dot

    def step_rk4(
        self,
        t: float,
        state: np.ndarray,
        control: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        x = np.asarray(state, dtype=float).reshape(12)
        u = np.asarray(control, dtype=float).reshape(6)

        k1 = self.dynamics(t, x, u)
        k2 = self.dynamics(t + 0.5 * dt, x + 0.5 * dt * k1, u)
        k3 = self.dynamics(t + 0.5 * dt, x + 0.5 * dt * k2, u)
        k4 = self.dynamics(t + dt, x + dt * k3, u)

        return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    def simulate(
        self,
        t_span: Tuple[float, float],
        dt: float,
        x0: np.ndarray,
        control_fn: Callable[[float, np.ndarray], np.ndarray],
        method: str = "rk4",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate the vessel over [t0, tf] with time step dt."""
        t0, tf = t_span
        n_steps = int(np.floor((tf - t0) / dt)) + 1

        ts = np.linspace(t0, t0 + (n_steps - 1) * dt, n_steps)
        xs = np.zeros((n_steps, 12))
        xs[0] = np.asarray(x0, dtype=float).reshape(12)

        step_fn = self.step_rk4 if method.lower() == "rk4" else self.step_euler

        for k in range(n_steps - 1):
            t_k = ts[k]
            x_k = xs[k]
            u_k = control_fn(t_k, x_k)
            xs[k + 1] = step_fn(t_k, x_k, u_k, dt)

        return ts, xs
