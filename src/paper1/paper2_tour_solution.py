from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


@dataclass(frozen=True)
class TourSolution:
    """Single-USV fused planning result for one connected subgraph."""

    cell_order: List[int]
    pattern_choice: Dict[int, int]
    transfer_paths: List[np.ndarray]
    full_path: np.ndarray
    coverage_cost: float
    transfer_cost: float
    total_cost: float
    metadata: dict[str, object] = field(default_factory=dict)
