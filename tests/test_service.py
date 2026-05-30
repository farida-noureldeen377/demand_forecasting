"""End-to-end orchestration tests using Examples A, B, C from the spec."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from demand_forecasting.config import ForecastConfig
from demand_forecasting.exceptions import ConfigError
from demand_forecasting.service.orchestrator import ForecastingService


def test_example_a_healthy_series_produces_full_forecast(
    config, healthy_sales, healthy_inventory
) -> None:
    svc = ForecastingService(config)
    inv_df = healthy_inventory[healthy_inventory["sku_id"] == "A1"].copy()
    result = svc.run(healthy_sales, inv_df)
    assert len(result.forecasts) == 1
    fc = result.forecasts[0]
    assert fc.sku_id == "A1"
    assert fc.warehouse_id == "WH1"
    assert len(fc.forecast_units) == config.forecast_horizon_days
    assert len(fc.forecast_lower_95) == config.forecast_horizon_days
    assert len(fc.forecast_upper_95) == config.forecast_horizon_days
    assert all(b >= 0 for b in fc.forecast_lower_95)
    assert all(u >= l for u, l in zip(fc.forecast_upper_95, fc.forecast_lower_95))
    assert fc.data_quality_flag == "OK"
    assert fc.reorder_point >= fc.safety_stock
    assert fc.safety_stock >= 0


def test_example_b_short_history_does_not_crash(
    config, short_sales, healthy_inventory
) -> None:
    svc = ForecastingService(config)
    inv_df = healthy_inventory[healthy_inventory["sku_id"] == "B2"].copy()
    result = svc.run(short_sales, inv_df)
    # 9 days < min_history_days_for_forecast (14) -> must skip, not crash.
    assert len(result.forecasts) == 0
    assert len(result.skipped_series) == 1
    assert "history" in result.skipped_series[0].reason


def test_example_b_medium_history_falls_back_to_naive(
    config, healthy_inventory
) -> None:
    """20 days (>=14, <28) -> naive forecast with INSUFFICIENT_HISTORY flag."""
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    df = pd.DataFrame(
        {
            "sku_id": "B2",
            "warehouse_id": "WH1",
            "date": dates,
            "units_sold": [10, 12, 8, 11, 9, 13, 10] * 2 + [11, 9, 13, 10, 12, 11],
            "on_promo": False,
        }
    )
    inv_df = healthy_inventory[healthy_inventory["sku_id"] == "B2"].copy()
    result = ForecastingService(config).run(df, inv_df)
    assert len(result.forecasts) == 1
    assert result.forecasts[0].data_quality_flag == "INSUFFICIENT_HISTORY"


def test_example_c_gaps_imputed_and_promo_spike_dampened(
    config, gappy_promo_sales, healthy_inventory
) -> None:
    svc = ForecastingService(config)
    inv_df = healthy_inventory[healthy_inventory["sku_id"] == "C3"].copy()
    result = svc.run(gappy_promo_sales, inv_df)
    assert len(result.forecasts) == 1
    fc = result.forecasts[0]
    assert fc.data_quality_flag == "IMPUTED"
    # Promo spike was 5x baseline (~20). Forecast must NOT track the spike.
    assert max(fc.forecast_units) < 60
    # Bounds remain finite (integers, so the schema enforces this implicitly).
    for b in fc.forecast_lower_95 + fc.forecast_upper_95:
        assert b >= 0


def test_missing_inventory_recorded_as_skipped(
    config, healthy_sales, healthy_inventory
) -> None:
    svc = ForecastingService(config)
    empty_inv = healthy_inventory.iloc[0:0].copy()
    result = svc.run(healthy_sales, empty_inv)
    assert len(result.forecasts) == 0
    assert any(
        s.sku_id == "A1" and "inventory" in s.reason for s in result.skipped_series
    )


def test_inventory_without_sales_recorded_as_skipped(
    config, healthy_sales, healthy_inventory
) -> None:
    svc = ForecastingService(config)
    inv_df = pd.concat(
        [
            healthy_inventory[healthy_inventory["sku_id"] == "A1"],
            pd.DataFrame(
                {
                    "sku_id": ["GHOST"],
                    "warehouse_id": ["WH1"],
                    "on_hand_units": [10],
                    "in_transit_units": [0],
                    "lead_time_days": [3],
                }
            ),
        ],
        ignore_index=True,
    )
    result = svc.run(healthy_sales, inv_df)
    assert any(
        s.sku_id == "GHOST" and "no sales history" in s.reason
        for s in result.skipped_series
    )


def test_result_serializes_to_strict_json(
    config, healthy_sales, healthy_inventory
) -> None:
    svc = ForecastingService(config)
    inv_df = healthy_inventory[healthy_inventory["sku_id"] == "A1"].copy()
    result = svc.run(healthy_sales, inv_df)

    payload = json.loads(result.to_json())
    assert set(payload.keys()) == {
        "generated_at",
        "horizon_days",
        "forecasts",
        "skipped_series",
    }
    fc = payload["forecasts"][0]
    assert set(fc.keys()) == {
        "sku_id",
        "warehouse_id",
        "forecast_units",
        "forecast_lower_95",
        "forecast_upper_95",
        "reorder_point",
        "reorder_quantity",
        "safety_stock",
        "data_quality_flag",
    }
    # No nulls anywhere.
    def _no_nulls(obj: object) -> bool:
        if obj is None:
            return False
        if isinstance(obj, dict):
            return all(_no_nulls(v) for v in obj.values())
        if isinstance(obj, list):
            return all(_no_nulls(v) for v in obj)
        return True

    assert _no_nulls(payload)


def test_config_rejects_service_level_boundaries() -> None:
    with pytest.raises(ConfigError):
        ForecastConfig(
            forecast_horizon_days=14,
            target_service_level=1.0,
            holding_cost_per_unit_day=0.0,
        )
    with pytest.raises(ConfigError):
        ForecastConfig(
            forecast_horizon_days=14,
            target_service_level=0.0,
            holding_cost_per_unit_day=0.0,
        )


def test_promo_winsorization_does_not_emit_future_warning(
    config, gappy_promo_sales, healthy_inventory
) -> None:
    """Regression: pandas 2.x deprecates object-dtype fillna downcasting."""
    import warnings

    svc = ForecastingService(config)
    inv_df = healthy_inventory[healthy_inventory["sku_id"] == "C3"].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        svc.run(gappy_promo_sales, inv_df)  # must not raise


def test_forecast_uses_half_up_rounding_not_bankers(
    config, healthy_inventory
) -> None:
    """Regression: int(round(0.5)) == 0 under banker's rounding biases forecasts down.

    Build a synthetic constant-0.5 series and verify the rounded forecast is 1,
    not 0. We use the orchestrator's internal helper via a mocked model.
    """
    from demand_forecasting.service.orchestrator import _round_half_up
    import numpy as np

    assert _round_half_up(np.array([0.5, 1.5, 2.5, 3.5])) == [1, 2, 3, 4]
    assert _round_half_up(np.array([0.49, 0.51])) == [0, 1]


def test_zero_sales_sku_does_not_crash_and_outputs_zeros(
    config, healthy_inventory
) -> None:
    """Regression: a SKU with all-zero historical sales must produce all-zero
    forecasts, zero safety stock, zero reorder point, and zero reorder
    quantity — never crash."""
    dates = pd.date_range("2024-01-01", periods=120, freq="D")
    df = pd.DataFrame(
        {
            "sku_id": "A1",
            "warehouse_id": "WH1",
            "date": dates,
            "units_sold": 0,
            "on_promo": False,
        }
    )
    inv_df = pd.DataFrame(
        {
            "sku_id": ["A1"],
            "warehouse_id": ["WH1"],
            "on_hand_units": [0],
            "in_transit_units": [0],
            "lead_time_days": [5],
        }
    )
    result = ForecastingService(config).run(df, inv_df)
    assert len(result.forecasts) == 1
    fc = result.forecasts[0]
    assert all(u == 0 for u in fc.forecast_units)
    assert all(b == 0 for b in fc.forecast_lower_95)
    assert all(b == 0 for b in fc.forecast_upper_95)
    assert fc.safety_stock == 0
    assert fc.reorder_point == 0
    assert fc.reorder_quantity == 0


def test_lead_time_longer_than_horizon_increases_reorder_quantity(
    config, healthy_sales
) -> None:
    """A long lead time must lift reorder_quantity, not silently under-order."""
    inv_short = pd.DataFrame(
        {
            "sku_id": ["A1"],
            "warehouse_id": ["WH1"],
            "on_hand_units": [0],
            "in_transit_units": [0],
            "lead_time_days": [3],
        }
    )
    inv_long = inv_short.copy()
    inv_long["lead_time_days"] = [30]  # > forecast_horizon_days (14)

    svc = ForecastingService(config)
    rq_short = svc.run(healthy_sales, inv_short).forecasts[0].reorder_quantity
    rq_long = svc.run(healthy_sales, inv_long).forecasts[0].reorder_quantity
    assert rq_long > rq_short
