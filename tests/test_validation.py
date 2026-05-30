"""Validation contract tests: bad inputs must raise SchemaValidationError, never silently pass."""
from __future__ import annotations

import pandas as pd
import pytest

from demand_forecasting.exceptions import SchemaValidationError
from demand_forecasting.validation.validator import DataValidator


def test_sales_rejects_missing_column() -> None:
    df = pd.DataFrame({"sku_id": ["A"], "warehouse_id": ["W"]})
    with pytest.raises(SchemaValidationError):
        DataValidator().validate_sales(df)


def test_sales_rejects_negative_units() -> None:
    df = pd.DataFrame(
        {
            "sku_id": ["A"],
            "warehouse_id": ["W"],
            "date": pd.to_datetime(["2024-01-01"]),
            "units_sold": [-1],
            "on_promo": [False],
        }
    )
    with pytest.raises(SchemaValidationError):
        DataValidator().validate_sales(df)


def test_sales_rejects_duplicate_keys() -> None:
    df = pd.DataFrame(
        {
            "sku_id": ["A", "A"],
            "warehouse_id": ["W", "W"],
            "date": pd.to_datetime(["2024-01-01", "2024-01-01"]),
            "units_sold": [5, 6],
            "on_promo": [False, False],
        }
    )
    with pytest.raises(SchemaValidationError):
        DataValidator().validate_sales(df)


def test_sales_rejects_non_datetime_date() -> None:
    df = pd.DataFrame(
        {
            "sku_id": ["A"],
            "warehouse_id": ["W"],
            "date": ["2024-01-01"],
            "units_sold": [5],
            "on_promo": [False],
        }
    )
    with pytest.raises(SchemaValidationError):
        DataValidator().validate_sales(df)


def test_inventory_rejects_zero_lead_time() -> None:
    df = pd.DataFrame(
        {
            "sku_id": ["A"],
            "warehouse_id": ["W"],
            "on_hand_units": [10],
            "in_transit_units": [0],
            "lead_time_days": [0],
        }
    )
    with pytest.raises(SchemaValidationError):
        DataValidator().validate_inventory(df)


def test_inventory_rejects_duplicate_keys() -> None:
    df = pd.DataFrame(
        {
            "sku_id": ["A", "A"],
            "warehouse_id": ["W", "W"],
            "on_hand_units": [10, 20],
            "in_transit_units": [0, 0],
            "lead_time_days": [3, 4],
        }
    )
    with pytest.raises(SchemaValidationError):
        DataValidator().validate_inventory(df)


def test_inventory_rejects_null_values() -> None:
    df = pd.DataFrame(
        {
            "sku_id": ["A"],
            "warehouse_id": ["W"],
            "on_hand_units": [None],
            "in_transit_units": [0],
            "lead_time_days": [3],
        }
    )
    with pytest.raises(SchemaValidationError):
        DataValidator().validate_inventory(df)
