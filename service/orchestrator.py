"""End-to-end pipeline orchestration.

Each SKU/warehouse pair is processed independently. Per-series failures convert
to ``SkippedSeries`` entries; only contract-level errors (bad schema, bad
config) propagate as exceptions. This is the only place broad exception
conversion is allowed, and it is bounded to per-series work.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Iterable

import numpy as np
import pandas as pd

from ..config import ForecastConfig
from ..exceptions import (
    DemandForecastError,
    ForecastModelError,
    InsufficientHistoryError,
)
from ..forecasting.base import ForecastModel, ForecastOutput
from ..forecasting.naive import NaiveMeanForecastModel
from ..forecasting.statistical import HoltWintersForecastModel
from ..models import DataQualityFlag, ForecastEntry, ForecastResult, SkippedSeries
from ..optimization import inventory as inv
from ..validation.validator import DataValidator


class ForecastingService:
    """Orchestrates a batch run end to end.

    Construction is dependency-injectable so tests can substitute models or a
    fake validator. The default wiring uses Holt-Winters + Naive fallback.
    """

    def __init__(
        self,
        config: ForecastConfig,
        validator: DataValidator | None = None,
        seasonal_model: ForecastModel | None = None,
        naive_model: ForecastModel | None = None,
    ) -> None:
        self._config = config
        self._validator = validator or DataValidator()
        self._seasonal_model = seasonal_model or HoltWintersForecastModel(
            seasonal_period=config.seasonal_period,
            min_history=config.min_history_days_for_seasonal,
        )
        self._naive_model = naive_model or NaiveMeanForecastModel(
            min_history_days=max(2, min(7, config.min_history_days_for_forecast))
        )

    def run(
        self,
        sales_history: pd.DataFrame,
        inventory_snapshot: pd.DataFrame,
    ) -> ForecastResult:
        """Validate, forecast, optimize, and return a serializable result."""
        sales = self._validator.validate_sales(sales_history)
        inventory = self._validator.validate_inventory(inventory_snapshot)

        sales = sales.sort_values(["sku_id", "warehouse_id", "date"]).reset_index(drop=True)
        inventory_map: dict[tuple[str, str], dict] = (
            inventory.set_index(["sku_id", "warehouse_id"]).to_dict("index")
        )

        z = inv.z_score(self._config.target_service_level)
        horizon = self._config.forecast_horizon_days

        forecasts: list[ForecastEntry] = []
        skipped: list[SkippedSeries] = []

        sales_keys: set[tuple[str, str]] = set()
        for (sku, wh), group in sales.groupby(["sku_id", "warehouse_id"], sort=True):
            sales_keys.add((sku, wh))
            entry, skip = self._process_series(sku, wh, group, inventory_map, z, horizon)
            if entry is not None:
                forecasts.append(entry)
            if skip is not None:
                skipped.append(skip)

        # Inventory positions with no sales history at all — surface them rather than
        # silently ignoring; downstream may need to investigate stranded stock.
        for key in sorted(set(inventory_map.keys()) - sales_keys):
            skipped.append(
                SkippedSeries(
                    sku_id=key[0], warehouse_id=key[1], reason="no sales history",
                )
            )

        return ForecastResult(
            generated_at=datetime.now(timezone.utc).isoformat(),
            horizon_days=horizon,
            forecasts=forecasts,
            skipped_series=skipped,
        )

    # --- per-series ------------------------------------------------------------

    def _process_series(
        self,
        sku: str,
        wh: str,
        group: pd.DataFrame,
        inventory_map: dict[tuple[str, str], dict],
        z: float,
        horizon: int,
    ) -> tuple[ForecastEntry | None, SkippedSeries | None]:
        """Forecast and optimize one (sku, warehouse) pair.

        Returns (entry, None) on success, (None, skip) on a recorded skip, or
        (None, skip) if a typed error converts to a skip. Never raises for
        per-series failures — only contract-level issues bubble up.
        """
        inv_row = inventory_map.get((sku, wh))
        if inv_row is None:
            return None, SkippedSeries(
                sku_id=sku, warehouse_id=wh, reason="missing inventory snapshot"
            )

        try:
            series, gap_flag = self._build_daily_series(group)
        except DemandForecastError as exc:
            return None, SkippedSeries(sku_id=sku, warehouse_id=wh, reason=str(exc))

        if len(series) < self._config.min_history_days_for_forecast:
            return None, SkippedSeries(
                sku_id=sku, warehouse_id=wh,
                reason=f"history < {self._config.min_history_days_for_forecast} days",
            )

        damped = self._winsorize_promo(group, series)

        model, model_flag = self._select_model(damped)
        final_flag: DataQualityFlag
        if model_flag == "INSUFFICIENT_HISTORY":
            final_flag = "INSUFFICIENT_HISTORY"
        else:
            final_flag = gap_flag

        try:
            out = model.fit_predict(damped, horizon)
        except (ForecastModelError, InsufficientHistoryError):
            # Last-resort fallback: degrade to naive. If even that fails, skip.
            try:
                out = self._naive_model.fit_predict(damped, horizon)
                final_flag = "INSUFFICIENT_HISTORY"
            except DemandForecastError as exc:
                return None, SkippedSeries(
                    sku_id=sku, warehouse_id=wh, reason=f"forecast_failed: {exc}"
                )

        return self._build_entry(sku, wh, inv_row, damped, out, z, final_flag), None

    def _build_entry(
        self,
        sku: str,
        wh: str,
        inv_row: dict,
        damped: pd.Series,
        out: ForecastOutput,
        z: float,
        flag: DataQualityFlag,
    ) -> ForecastEntry:
        """Build the per-series output row from a successful forecast."""
        lead_time = int(inv_row["lead_time_days"])
        on_hand = int(inv_row["on_hand_units"])
        in_transit = int(inv_row["in_transit_units"])

        # Mean daily demand is taken from the WINSORIZED series so promo
        # spikes don't inflate baseline targets.
        mean_daily = float(max(0.0, np.nanmean(damped.to_numpy(dtype=float))))
        std_daily = float(out.residual_std)

        ss = inv.safety_stock(z, std_daily, lead_time)
        rop = inv.reorder_point(mean_daily, lead_time, ss)
        rq = inv.reorder_quantity(
            forecast=out.point,
            safety=ss,
            on_hand=on_hand,
            in_transit=in_transit,
            lead_time_days=lead_time,
            mean_daily_demand=mean_daily,
        )

        point = np.clip(out.point, 0.0, None)
        lower = np.clip(out.lower_95, 0.0, None)
        upper = np.clip(out.upper_95, 0.0, None)

        return ForecastEntry(
            sku_id=sku,
            warehouse_id=wh,
            forecast_units=_round_half_up(point),
            forecast_lower_95=_round_half_up(lower),
            forecast_upper_95=_round_half_up(upper),
            reorder_point=rop,
            reorder_quantity=rq,
            safety_stock=ss,
            data_quality_flag=flag,
        )

    # --- series preparation ----------------------------------------------------

    def _build_daily_series(self, group: pd.DataFrame) -> tuple[pd.Series, DataQualityFlag]:
        """Build a gap-free daily series. Returns (series, flag).

        Gaps inside the observed range are imputed with the **trailing**
        median of observed values (expanding window). This is leak-safe with
        respect to any future prediction point — each imputed value uses only
        information that existed on or before that calendar day.
        """
        ts = (
            group.set_index("date")["units_sold"]
            .astype(float)
            .sort_index()
        )
        full_index = pd.date_range(ts.index.min(), ts.index.max(), freq="D")
        if len(full_index) == len(ts):
            return ts.asfreq("D"), "OK"

        reindexed = ts.reindex(full_index)
        # Expanding median over the OBSERVED values up to each timestamp.
        # Use the median of observed-to-date; for leading NaNs (none possible
        # here since min(date) is observed) fall back to the global median.
        observed = reindexed.dropna()
        global_median = float(observed.median())
        expanding_median = reindexed.expanding(min_periods=1).median()
        imputed = reindexed.fillna(expanding_median).fillna(global_median)
        imputed.index.name = ts.index.name
        return imputed.asfreq("D"), "IMPUTED"

    def _winsorize_promo(self, group: pd.DataFrame, series: pd.Series) -> pd.Series:
        """Cap promo-day sales at (non-promo mean + 3 sigma) so the baseline isn't inflated.

        If there are too few non-promo observations to estimate a baseline,
        fall back to upper-quantile winsorization (config-driven). Future
        on_promo days are assumed False at forecast time — see module docstring.
        """
        # Build a boolean Series aligned to ``series``. Casting to bool BEFORE
        # filling avoids the pandas-2.x FutureWarning about silent object-dtype
        # downcasting in fillna.
        promo_raw = group.set_index("date")["on_promo"].astype(bool)
        promo = promo_raw.reindex(series.index, fill_value=False).astype(bool)
        non_promo_mask = ~promo
        non_promo_values = series[non_promo_mask]
        if len(non_promo_values) < 2:
            cap = float(series.quantile(self._config.winsorize_upper_quantile))
            return series.clip(upper=cap)

        baseline_mean = float(non_promo_values.mean())
        baseline_std = float(non_promo_values.std(ddof=1))
        cap = baseline_mean + 3.0 * baseline_std
        # Only cap promo-day rows; leave non-promo rows untouched.
        return series.where(non_promo_mask, other=series.clip(upper=cap))

    def _select_model(self, series: pd.Series) -> tuple[ForecastModel, str]:
        """Choose seasonal model if enough history exists; otherwise naive."""
        if len(series) >= self._seasonal_model.min_history_days:
            return self._seasonal_model, "OK"
        return self._naive_model, "INSUFFICIENT_HISTORY"


def _round_half_up(values: np.ndarray) -> list[int]:
    """Round non-negative floats half-up to int.

    Python's built-in ``round`` (and numpy's ``rint``) use banker's rounding,
    which biases inventory point estimates downward at .5 boundaries.
    Half-up rounding is the conventional inventory choice and avoids that
    asymmetric loss.
    """
    return [int(math.floor(float(x) + 0.5)) for x in values.tolist()]


__all__: Iterable[str] = ("ForecastingService",)
