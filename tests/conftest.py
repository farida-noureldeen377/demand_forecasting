"""Shared fixtures. Examples A (healthy), B (sparse), C (gaps + promo) from the spec."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from demand_forecasting.config import ForecastConfig


@pytest.fixture
def config() -> ForecastConfig:
    return ForecastConfig(
        forecast_horizon_days=14,
        target_service_level=0.95,
        holding_cost_per_unit_day=0.25,
    )


@pytest.fixture
def healthy_sales() -> pd.DataFrame:
    """Example A — 400 days of clean weekly-seasonal sales."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=400, freq="D")
    base = 50.0 + 10.0 * np.sin(np.arange(400) * 2 * np.pi / 7)
    noise = rng.normal(0.0, 3.0, 400)
    units = np.clip(np.round(base + noise), 0, None).astype(np.int64)
    return pd.DataFrame(
        {
            "sku_id": "A1",
            "warehouse_id": "WH1",
            "date": dates,
            "units_sold": units,
            "on_promo": False,
        }
    )


@pytest.fixture
def short_sales() -> pd.DataFrame:
    """Example B — only 9 days of history. Below seasonal threshold."""
    dates = pd.date_range("2024-01-01", periods=9, freq="D")
    return pd.DataFrame(
        {
            "sku_id": "B2",
            "warehouse_id": "WH1",
            "date": dates,
            "units_sold": [10, 12, 8, 11, 9, 13, 10, 12, 11],
            "on_promo": False,
        }
    )


@pytest.fixture
def gappy_promo_sales() -> pd.DataFrame:
    """Example C — 200 days, 12 random gaps, one 5x promo spike."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=200, freq="D")
    units = np.clip(np.round(20.0 + rng.normal(0.0, 2.0, 200)), 0, None).astype(np.int64)
    on_promo = np.zeros(200, dtype=bool)
    on_promo[100] = True
    units[100] = units[100] * 5
    df = pd.DataFrame(
        {
            "sku_id": "C3",
            "warehouse_id": "WH2",
            "date": dates,
            "units_sold": units,
            "on_promo": on_promo,
        }
    )
    drop_pos = rng.choice(np.arange(200), size=12, replace=False)
    return df.drop(df.index[drop_pos]).reset_index(drop=True)


@pytest.fixture
def healthy_inventory() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sku_id": ["A1", "B2", "C3"],
            "warehouse_id": ["WH1", "WH1", "WH2"],
            "on_hand_units": [200, 50, 100],
            "in_transit_units": [50, 0, 30],
            "lead_time_days": [7, 5, 10],
        }
    )
