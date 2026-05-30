"""Pure inventory math: z-score, safety stock, reorder point, reorder quantity.

All functions are pure and side-effect free. Inputs are validated; out-of-range
values raise ValueError rather than silently producing nonsense.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


def z_score(service_level: float) -> float:
    """Inverse normal CDF at ``service_level``.

    Args:
        service_level: Target cycle service level, strictly in (0, 1).

    Raises:
        ValueError: If service_level is not strictly inside (0, 1). The
            boundaries are excluded because ``norm.ppf(0) = -inf`` and
            ``norm.ppf(1) = +inf`` would produce non-finite safety stock.
    """
    if not (0.0 < service_level < 1.0):
        raise ValueError(
            f"service_level must be strictly in (0, 1), got {service_level!r}"
        )
    return float(norm.ppf(service_level))


def safety_stock(z: float, demand_std: float, lead_time_days: int) -> int:
    """Compute safety stock for the cycle service-level model.

    ``safety_stock = ceil(z * sigma * sqrt(L))``

    Args:
        z: Z-score from the target service level.
        demand_std: Standard deviation of daily demand (from in-sample residuals).
        lead_time_days: Replenishment lead time in days.

    Raises:
        ValueError: On negative std or non-positive lead time.
    """
    if not math.isfinite(z):
        raise ValueError("z must be finite")
    if demand_std < 0 or not math.isfinite(demand_std):
        raise ValueError(f"demand_std must be a finite non-negative number, got {demand_std}")
    if lead_time_days <= 0:
        raise ValueError(f"lead_time_days must be > 0, got {lead_time_days}")
    raw = z * demand_std * math.sqrt(lead_time_days)
    return max(0, int(math.ceil(raw)))


def reorder_point(mean_daily_demand: float, lead_time_days: int, safety: int) -> int:
    """``ROP = mean_daily_demand * lead_time + safety_stock``, ceiled to an int."""
    if mean_daily_demand < 0 or not math.isfinite(mean_daily_demand):
        raise ValueError("mean_daily_demand must be a finite non-negative number")
    if lead_time_days <= 0:
        raise ValueError("lead_time_days must be > 0")
    if safety < 0:
        raise ValueError("safety must be >= 0")
    return max(0, int(math.ceil(mean_daily_demand * lead_time_days + safety)))


def reorder_quantity(
    forecast: np.ndarray,
    safety: int,
    on_hand: int,
    in_transit: int,
    lead_time_days: int,
    mean_daily_demand: float,
) -> int:
    """Periodic-review reorder quantity.

    Covers the larger of (a) the forecast horizon and (b) the lead time, so
    that ``lead_time > horizon`` does not under-order. The forecast supplies
    expected demand inside the horizon; days beyond the horizon are filled
    with ``mean_daily_demand`` (no extrapolation of the model into territory
    where its uncertainty is unbounded).
    """
    if forecast.ndim != 1:
        raise ValueError("forecast must be 1-D")
    if safety < 0 or on_hand < 0 or in_transit < 0:
        raise ValueError("safety, on_hand, in_transit must be >= 0")
    if lead_time_days <= 0:
        raise ValueError("lead_time_days must be > 0")
    if mean_daily_demand < 0 or not math.isfinite(mean_daily_demand):
        raise ValueError("mean_daily_demand must be finite non-negative")

    horizon = int(forecast.shape[0])
    cover_days = max(horizon, lead_time_days)
    in_horizon_demand = float(np.clip(forecast, 0.0, None).sum())
    if cover_days > horizon:
        in_horizon_demand += mean_daily_demand * (cover_days - horizon)

    target = in_horizon_demand + safety
    position = on_hand + in_transit
    return max(0, int(math.ceil(target - position)))
