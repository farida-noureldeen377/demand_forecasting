"""Holt-Winters additive seasonal model. Falls back to non-seasonal if data is degenerate."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from ..exceptions import ForecastModelError, InsufficientHistoryError
from .base import ForecastModel, ForecastOutput

Z_95: float = float(norm.ppf(0.975))


class HoltWintersForecastModel(ForecastModel):
    """Additive Holt-Winters with configurable seasonal period (defaults to weekly).

    Uses in-sample residuals to construct symmetric 95% prediction bounds.
    This is an approximation: it ignores parameter uncertainty and assumes
    Gaussian residuals — adequate for inventory planning, where the variance
    matters more than perfect interval coverage.
    """

    def __init__(self, seasonal_period: int = 7, min_history: int = 28) -> None:
        if seasonal_period <= 0:
            raise ValueError("seasonal_period must be > 0")
        if min_history < 2 * seasonal_period:
            raise ValueError("min_history must be >= 2 * seasonal_period")
        self._seasonal_period = seasonal_period
        self._min_history = min_history

    @property
    def min_history_days(self) -> int:
        return self._min_history

    def fit_predict(self, history: pd.Series, horizon: int) -> ForecastOutput:
        if horizon <= 0:
            raise ValueError("horizon must be > 0")
        if len(history) < self._min_history:
            raise InsufficientHistoryError(
                f"HoltWintersForecastModel needs >= {self._min_history} days, "
                f"got {len(history)}"
            )

        values = history.to_numpy(dtype=float)
        if np.nanstd(values) == 0.0:
            # Constant series — Holt-Winters cannot estimate seasonal indices.
            # Fall through to a flat forecast with zero residual std.
            point = np.full(horizon, float(values.mean()), dtype=float)
            return ForecastOutput(
                point=point,
                lower_95=point.copy(),
                upper_95=point.copy(),
                residual_std=0.0,
            )

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                warnings.simplefilter("ignore", RuntimeWarning)
                fit = ExponentialSmoothing(
                    history,
                    trend=None,
                    seasonal="add",
                    seasonal_periods=self._seasonal_period,
                    initialization_method="estimated",
                ).fit(optimized=True)
                point = np.asarray(fit.forecast(horizon), dtype=float)
                fitted = np.asarray(fit.fittedvalues, dtype=float)
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise ForecastModelError(f"Holt-Winters fit failed: {exc}") from exc

        if not np.all(np.isfinite(point)):
            raise ForecastModelError("Holt-Winters produced non-finite forecast values")

        residuals = values - fitted
        residuals = residuals[np.isfinite(residuals)]
        std = float(np.std(residuals, ddof=1)) if residuals.size > 1 else 0.0
        if not np.isfinite(std):
            std = 0.0

        margin = Z_95 * std
        return ForecastOutput(
            point=point,
            lower_95=point - margin,
            upper_95=point + margin,
            residual_std=std,
        )
