"""ForecastModel interface. Concrete models are interchangeable behind this API."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ForecastOutput:
    """Container for a single-series forecast result.

    Attributes:
        point: Mean forecast, length == horizon.
        lower_95: 95% lower prediction bound, length == horizon.
        upper_95: 95% upper prediction bound, length == horizon.
        residual_std: In-sample residual standard deviation. Used downstream
            to compute safety stock — see optimization.inventory.safety_stock.
    """

    point: np.ndarray
    lower_95: np.ndarray
    upper_95: np.ndarray
    residual_std: float

    def __post_init__(self) -> None:
        if not (self.point.shape == self.lower_95.shape == self.upper_95.shape):
            raise ValueError("Forecast arrays must share the same shape")
        if self.point.ndim != 1:
            raise ValueError("Forecast arrays must be 1-D")
        if self.residual_std < 0 or not np.isfinite(self.residual_std):
            raise ValueError("residual_std must be a finite, non-negative scalar")


class ForecastModel(ABC):
    """Abstract single-series forecast model.

    Implementations receive a daily, gap-free Series of historical demand and
    must produce ``horizon`` future points plus prediction bounds. They must
    never use future data relative to the prediction window — the contract is
    that ``history`` is the only signal available.
    """

    @property
    @abstractmethod
    def min_history_days(self) -> int:
        """Minimum number of daily observations required to fit."""

    @abstractmethod
    def fit_predict(self, history: pd.Series, horizon: int) -> ForecastOutput:
        """Fit on ``history`` and forecast ``horizon`` days ahead."""
