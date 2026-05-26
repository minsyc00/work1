"""Paper 1 Eq. (3): node weight ω(v_i) and sweep mode from analytical travel + turn time."""

from __future__ import annotations

import math
from typing import Tuple


def omega_and_strategy_eq3(
    width: float,
    height: float,
    *,
    r: float,
    alpha_v: float,
    alpha_w: float,
) -> Tuple[float, str]:
    """Return (ω, scan_strategy) per Section II-B, Eq. (3).

    For rectangle ``ll × ls`` (long × short edges), paper compares two sweep modes; strategy
    strings match :func:`paper1.trajectory_generation.subregion_lawnmower_path`
    (``\"horizontal\"`` / ``\"vertical\"``).

    **Fig.2 naming (PDF):** (a) “sweep vertically” uses strips as **columns** (segment direction
    along *y* when the long side is horizontal); (b) “sweep horizontally” uses **rows** (segment
    direction along *x*). Eq.~(3) **term 1** is the **horizontal** sweep option in the paper text
    (rows / ``2 ls · ⌈ll/(2r)⌉`` path term); **term 2** is the **vertical** sweep option.

    Term 1 (paper horizontal sweep): ``2 ls ⌈ll/(2r)⌉ / α_v + 2π ⌈ll/(2r)⌉ / α_w``
    Term 2 (paper vertical sweep): ``2 ll ⌈ls/(2r)⌉ / α_v + 2π ⌈ls/(2r)⌉ / α_w``
    """
    w = float(abs(width))
    h = float(abs(height))
    if w <= 0.0 or h <= 0.0 or r <= 0.0 or alpha_v <= 0.0 or alpha_w <= 0.0:
        return float("inf"), "vertical"

    ll = max(w, h)
    ls = min(w, h)
    nh = int(math.ceil(ll / (2.0 * r)))
    nv = int(math.ceil(ls / (2.0 * r)))

    term_h = (2.0 * ls * nh) / alpha_v + (2.0 * math.pi * nh) / alpha_w
    term_v = (2.0 * ll * nv) / alpha_v + (2.0 * math.pi * nv) / alpha_w

    if term_h <= term_v:
        return float(term_h), "horizontal"
    return float(term_v), "vertical"
