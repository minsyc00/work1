"""Closed-form node weight ω(v_i) for axis-aligned cells under multi-beam swath (paper-2 style)."""

from __future__ import annotations

import math
from typing import Tuple

_SCAN_HORIZONTAL = "horizontal"  # sweep segments run along +x (fixed y)
_SCAN_VERTICAL = "vertical"  # sweep segments run along +y (fixed x)


def omega_multibeam_axis_rect(
    width: float,
    height: float,
    *,
    b_eff: float,
    alpha_v: float,
    alpha_w: float,
) -> Tuple[float, str]:
    """Minimum-time coverage over two sweep orientations (user formula, rectangular cell).

    Uses minimum bounding sides ``l_i^l = max(W,H)``, ``l_i^s = min(W,H)`` for an axis-aligned cell
    of width ``W`` and height ``H``. Effective swath spacing is ``b_eff`` (already accounting for overlap).

    Returns (omega, scan_strategy) where strategy is ``\"horizontal\"`` or ``\"vertical\"`` for
    ``subregion_lawnmower_path`` / bookkeeping (segments along long or short side of the rectangle
    in world axes).
    """
    w = float(max(0.0, width))
    h = float(max(0.0, height))
    if w <= 0.0 or h <= 0.0:
        return float("inf"), _SCAN_HORIZONTAL
    if b_eff <= 0.0 or alpha_v <= 0.0 or alpha_w <= 0.0:
        return float("inf"), _SCAN_HORIZONTAL

    l_long = max(w, h)
    l_short = min(w, h)

    def term_along_long_edge() -> float:
        n = int(math.ceil(l_short / b_eff))
        straight = (l_long * n) / alpha_v
        turns = (math.pi * max(0, n - 1)) / alpha_w
        return straight + turns

    def term_along_short_edge() -> float:
        n = int(math.ceil(l_long / b_eff))
        straight = (l_short * n) / alpha_v
        turns = (math.pi * max(0, n - 1)) / alpha_w
        return straight + turns

    t_long = term_along_long_edge()
    t_short = term_along_short_edge()

    if t_long <= t_short:
        # Along long edge: if width >= height, long is x → horizontal sweeps; else long is y → vertical.
        strat = _SCAN_HORIZONTAL if w >= h else _SCAN_VERTICAL
        return float(t_long), strat
    strat = _SCAN_VERTICAL if w >= h else _SCAN_HORIZONTAL
    return float(t_short), strat
