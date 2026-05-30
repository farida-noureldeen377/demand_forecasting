"""Tests for the pure inventory math layer."""
from __future__ import annotations

import math

import numpy as np
import pytest

from demand_forecasting.optimization import inventory as inv


def test_z_score_rejects_zero_and_one() -> None:
    with pytest.raises(ValueError):
        inv.z_score(0.0)
    with pytest.raises(ValueError):
        inv.z_score(1.0)


def test_z_score_matches_known_value() -> None:
    assert inv.z_score(0.95) == pytest.approx(1.6448536, rel=1e-5)


def test_safety_stock_formula() -> None:
    z = inv.z_score(0.95)
    # z * 4 * sqrt(9) = 1.6449 * 12 = 19.74 -> ceil -> 20
    assert inv.safety_stock(z, demand_std=4.0, lead_time_days=9) == 20


def test_safety_stock_zero_variance_is_zero() -> None:
    z = inv.z_score(0.99)
    assert inv.safety_stock(z, demand_std=0.0, lead_time_days=5) == 0


def test_safety_stock_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        inv.safety_stock(1.6, demand_std=-1.0, lead_time_days=5)
    with pytest.raises(ValueError):
        inv.safety_stock(1.6, demand_std=4.0, lead_time_days=0)
    with pytest.raises(ValueError):
        inv.safety_stock(math.inf, demand_std=4.0, lead_time_days=5)


def test_reorder_point_uses_ceil() -> None:
    # 3.2 * 4 + 5 = 17.8 -> 18
    assert inv.reorder_point(mean_daily_demand=3.2, lead_time_days=4, safety=5) == 18


def test_reorder_quantity_clamps_to_zero_when_overstocked() -> None:
    rq = inv.reorder_quantity(
        forecast=np.array([5.0, 5.0, 5.0]),
        safety=2,
        on_hand=1000,
        in_transit=0,
        lead_time_days=3,
        mean_daily_demand=5.0,
    )
    assert rq == 0


def test_reorder_quantity_extends_when_lead_time_exceeds_horizon() -> None:
    # horizon=3, lead_time=10, mean_daily=5. Forecast sum = 15. Extra 7 * 5 = 35.
    # Total expected = 50. Safety = 4. Target = 54. Position = 10. RQ = 44.
    rq = inv.reorder_quantity(
        forecast=np.array([5.0, 5.0, 5.0]),
        safety=4,
        on_hand=10,
        in_transit=0,
        lead_time_days=10,
        mean_daily_demand=5.0,
    )
    assert rq == 44


def test_reorder_quantity_negative_forecast_treated_as_zero() -> None:
    # Defensive: any negative forecast values must be clipped, not increase orders.
    rq = inv.reorder_quantity(
        forecast=np.array([-3.0, 5.0, 5.0]),
        safety=0,
        on_hand=0,
        in_transit=0,
        lead_time_days=3,
        mean_daily_demand=5.0,
    )
    assert rq == 10
