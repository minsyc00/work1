from __future__ import annotations

import numpy as np

from .disturbance import GaussianWrenchDisturbance
from .fossen6dof import Fossen6DOFUSV, VesselParameters


def run_demo() -> None:
    """Run a minimal simulation of the 6-DOF Fossen USV with random disturbance."""
    params = VesselParameters()

    disturbance = GaussianWrenchDisturbance(
        mean=np.zeros(6),
        std=np.array([5.0, 5.0, 0.0, 0.5, 0.5, 1.0]),
        seed=42,
    )

    model = Fossen6DOFUSV(params=params, disturbance=disturbance)

    x0 = np.zeros(12)
    x0[0] = 0.0
    x0[1] = 0.0
    x0[5] = 0.0

    def control_fn(t: float, state: np.ndarray) -> np.ndarray:  # noqa: ARG001
        return np.array([200.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    t_span = (0.0, 100.0)
    dt = 0.1

    ts, xs = model.simulate(t_span, dt, x0, control_fn, method="rk4")

    final_state = xs[-1]
    print("Demo simulation finished.")
    print(f"Final time: {ts[-1]:.2f} s")
    print(f"Final position (x, y): ({final_state[0]:.2f}, {final_state[1]:.2f})")
    print(f"Final heading psi: {final_state[5]:.3f} rad")


if __name__ == "__main__":
    run_demo()

