"""Typed configuration for the forecasting pipeline.

All tunables live here — no magic numbers in business logic.
"""
from dataclasses import dataclass

from .exceptions import ConfigError


@dataclass(frozen=True)
class ForecastConfig:
    """Strictly-validated config. Frozen so it cannot drift mid-run."""

    forecast_horizon_days: int
    target_service_level: float
    holding_cost_per_unit_day: float

    min_history_days_for_forecast: int = 14
    min_history_days_for_seasonal: int = 28
    seasonal_period: int = 7
    winsorize_upper_quantile: float = 0.99

    def __post_init__(self) -> None:
        if self.forecast_horizon_days <= 0:
            raise ConfigError("forecast_horizon_days must be > 0")
        if not (0.0 < self.target_service_level < 1.0):
            raise ConfigError(
                "target_service_level must be strictly in (0, 1) — "
                "z-score is undefined at the boundaries"
            )
        if self.holding_cost_per_unit_day < 0:
            raise ConfigError("holding_cost_per_unit_day must be >= 0")
        if self.min_history_days_for_forecast < 2:
            raise ConfigError("min_history_days_for_forecast must be >= 2")
        if self.min_history_days_for_seasonal < 2 * self.seasonal_period:
            raise ConfigError(
                "min_history_days_for_seasonal must be >= 2 * seasonal_period"
            )
        if self.seasonal_period <= 0:
            raise ConfigError("seasonal_period must be > 0")
        if not (0.5 <= self.winsorize_upper_quantile < 1.0):
            raise ConfigError("winsorize_upper_quantile must be in [0.5, 1.0)")
