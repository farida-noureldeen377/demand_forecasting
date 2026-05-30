"""Vectorised DataFrame validation. Raises ``SchemaValidationError`` on any contract breach.

Per-row Pydantic validation across millions of rows is wasteful; instead this
validator performs the same checks (presence, dtype, range, uniqueness) using
vectorised pandas operations and raises a single typed error.
"""
from __future__ import annotations

import pandas as pd

from ..exceptions import SchemaValidationError

REQUIRED_SALES_COLS: frozenset[str] = frozenset(
    {"sku_id", "warehouse_id", "date", "units_sold", "on_promo"}
)
REQUIRED_INVENTORY_COLS: frozenset[str] = frozenset(
    {"sku_id", "warehouse_id", "on_hand_units", "in_transit_units", "lead_time_days"}
)


class DataValidator:
    """Validates input DataFrames against the typed contract.

    Use ``validate_sales`` and ``validate_inventory`` separately so the
    failing dataset is unambiguous in the raised error.
    """

    def validate_sales(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate ``sales_history`` and return a normalized copy.

        Raises:
            SchemaValidationError: if columns, dtypes, ranges, or uniqueness fail.
        """
        if not isinstance(df, pd.DataFrame):
            raise SchemaValidationError("sales_history must be a pandas DataFrame")

        missing = REQUIRED_SALES_COLS - set(df.columns)
        if missing:
            raise SchemaValidationError(f"sales_history missing columns: {sorted(missing)}")

        if not pd.api.types.is_datetime64_any_dtype(df["date"]):
            raise SchemaValidationError("sales_history.date must be datetime64[ns]")
        if df["date"].isna().any():
            raise SchemaValidationError("sales_history.date contains NaT")

        for col in ("sku_id", "warehouse_id"):
            if df[col].isna().any():
                raise SchemaValidationError(f"sales_history.{col} contains nulls")
            if not pd.api.types.is_string_dtype(df[col]) and not (df[col].map(type).eq(str).all()):
                raise SchemaValidationError(f"sales_history.{col} must be string")

        if df["units_sold"].isna().any():
            raise SchemaValidationError("sales_history.units_sold contains nulls")
        if not pd.api.types.is_integer_dtype(df["units_sold"]):
            # allow integer-valued floats but reject if any fractional component
            if not ((df["units_sold"] % 1) == 0).all():
                raise SchemaValidationError("sales_history.units_sold must be integer")
        if (df["units_sold"] < 0).any():
            raise SchemaValidationError("sales_history.units_sold has negative values")

        if df["on_promo"].isna().any():
            raise SchemaValidationError("sales_history.on_promo contains nulls")
        if not pd.api.types.is_bool_dtype(df["on_promo"]):
            raise SchemaValidationError("sales_history.on_promo must be boolean")

        if df.duplicated(subset=["sku_id", "warehouse_id", "date"]).any():
            raise SchemaValidationError(
                "sales_history has duplicate (sku_id, warehouse_id, date) rows"
            )

        out = df.copy()
        out["units_sold"] = out["units_sold"].astype("int64")
        out["on_promo"] = out["on_promo"].astype(bool)
        out["sku_id"] = out["sku_id"].astype(str)
        out["warehouse_id"] = out["warehouse_id"].astype(str)
        return out

    def validate_inventory(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate ``inventory_snapshot`` and return a normalized copy."""
        if not isinstance(df, pd.DataFrame):
            raise SchemaValidationError("inventory_snapshot must be a pandas DataFrame")

        missing = REQUIRED_INVENTORY_COLS - set(df.columns)
        if missing:
            raise SchemaValidationError(
                f"inventory_snapshot missing columns: {sorted(missing)}"
            )

        if df[list(REQUIRED_INVENTORY_COLS)].isna().any().any():
            raise SchemaValidationError("inventory_snapshot contains null values")

        for col in ("on_hand_units", "in_transit_units", "lead_time_days"):
            if not pd.api.types.is_integer_dtype(df[col]):
                if not ((df[col] % 1) == 0).all():
                    raise SchemaValidationError(f"inventory_snapshot.{col} must be integer")

        if (df["on_hand_units"] < 0).any():
            raise SchemaValidationError("inventory_snapshot.on_hand_units has negatives")
        if (df["in_transit_units"] < 0).any():
            raise SchemaValidationError("inventory_snapshot.in_transit_units has negatives")
        if (df["lead_time_days"] <= 0).any():
            raise SchemaValidationError("inventory_snapshot.lead_time_days must be > 0")

        if df.duplicated(subset=["sku_id", "warehouse_id"]).any():
            raise SchemaValidationError(
                "inventory_snapshot has duplicate (sku_id, warehouse_id) rows"
            )

        out = df.copy()
        out["sku_id"] = out["sku_id"].astype(str)
        out["warehouse_id"] = out["warehouse_id"].astype(str)
        out["on_hand_units"] = out["on_hand_units"].astype("int64")
        out["in_transit_units"] = out["in_transit_units"].astype("int64")
        out["lead_time_days"] = out["lead_time_days"].astype("int64")
        return out
