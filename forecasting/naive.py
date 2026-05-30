"""Naive mean model for short histories. Predictable, never crashes."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..exceptions import InsufficientHistoryError
from .base import ForecastModel, ForecastOutput

Z_95: float = float(norm.ppf(0.975))


class NaiveMeanForecastModel(ForecastModel):
    """Forecast = historical mean. 95% bounds = mean ± z * sample_std.

    Used as the fallback for series with too little data to fit Holt-Winters,
    and as the final fallback if a statistical model fails to converge.
    """

    def __init__(self, min_history_days: int = 7) -> None:
        if min_history_days < 2:
            raise ValueError("min_history_days must be >= 2 (need std)")
        self._min_history = min_history_days

    @property
    def min_history_days(self) -> int:
        return self._min_history

    def fit_predict(self, history: pd.Series, horizon: int) -> ForecastOutput:
        if horizon <= 0:
            raise ValueError("horizon must be > 0")
        if len(history) < self._min_history:
            raise InsufficientHistoryError(
                f"NaiveMeanForecastModel needs >= {self._min_history} days, "
                f"got {len(history)}"
            )
        values = history.to_numpy(dtype=float)
        mean = float(np.nanmean(values))
        std = float(np.nanstd(values, ddof=1))
        if not np.isfinite(std):
            std = 0.0
        point = np.full(horizon, mean, dtype=float)
        margin = Z_95 * std
        return ForecastOutput(
            point=point,
            lower_95=point - margin,
            upper_95=point + margin,
            residual_std=std,
        )
