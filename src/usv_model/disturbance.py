from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np


class BaseDisturbance(ABC):
    """Base class for random disturbance models.

    Disturbances are modeled as generalized forces/torques (wrench)
    in the body-fixed frame: tau_dist ∈ R^6.
    """

    @abstractmethod
    def sample(
        self,
        t: float,
        state: np.ndarray,
        control: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Sample a disturbance wrench at time t."""


@dataclass
class GaussianWrenchDisturbance(BaseDisturbance):
    """Gaussian white-noise disturbance in body-frame wrench."""

    mean: np.ndarray
    std: np.ndarray
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self.mean = np.asarray(self.mean, dtype=float).reshape(-1)
        self.std = np.asarray(self.std, dtype=float).reshape(-1)
        if self.mean.shape != (6,) or self.std.shape != (6,):
            raise ValueError("mean and std must be 6-dimensional vectors.")
        self._rng = np.random.default_rng(self.seed)

    def sample(
        self,
        t: float,
        state: np.ndarray,
        control: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        noise = self._rng.normal(loc=self.mean, scale=self.std, size=6)
        return noise


class ColoredNoiseDisturbance(BaseDisturbance):
    """Placeholder for future colored-noise disturbance models."""

    def sample(
        self,
        t: float,
        state: np.ndarray,
        control: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        raise NotImplementedError(
            "ColoredNoiseDisturbance is a placeholder; implement as needed."
        )

