"""Tests for the forecasting models."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from demand_forecasting.exceptions import InsufficientHistoryError
from demand_forecasting.forecasting.naive import NaiveMeanForecastModel
from demand_forecasting.forecasting.statistical import HoltWintersForecastModel


def test_naive_model_horizon_shape() -> None:
    series = pd.Series(
        [10, 12, 8, 11, 9, 13, 10],
        index=pd.date_range("2024-01-01", periods=7, freq="D"),
    )
    out = NaiveMeanForecastModel().fit_predict(series, horizon=5)
    assert out.point.shape == (5,)
    assert out.lower_95.shape == (5,)
    assert out.upper_95.shape == (5,)
    assert out.residual_std >= 0.0


def test_naive_model_raises_on_too_short() -> None:
    series = pd.Series([1.0, 2.0], index=pd.date_range("2024-01-01", periods=2, freq="D"))
    with pytest.raises(InsufficientHistoryError):
        NaiveMeanForecastModel(min_history_days=7).fit_predict(series, horizon=3)


def test_holt_winters_handles_weekly_seasonality() -> None:
    rng = np.random.default_rng(0)
    base = 30.0 + 5.0 * np.sin(np.arange(60) * 2 * np.pi / 7)
    noise = rng.normal(0.0, 1.0, 60)
    series = pd.Series(
        base + noise,
        index=pd.date_range("2024-01-01", periods=60, freq="D"),
    )
    out = HoltWintersForecastModel(seasonal_period=7, min_history=28).fit_predict(
        series, horizon=14
    )
    assert out.point.shape == (14,)
    assert np.all(np.isfinite(out.point))
    assert np.all(np.isfinite(out.lower_95))
    assert np.all(np.isfinite(out.upper_95))


def test_holt_winters_constant_series_does_not_crash() -> None:
    """Edge case: zero-variance constant series. Should fall through, not crash."""
    series = pd.Series(
        [5.0] * 60,
        index=pd.date_range("2024-01-01", periods=60, freq="D"),
    )
    out = HoltWintersForecastModel(seasonal_period=7, min_history=28).fit_predict(
        series, horizon=10
    )
    assert out.point.shape == (10,)
    assert np.allclose(out.point, 5.0)
    assert out.residual_std == 0.0
