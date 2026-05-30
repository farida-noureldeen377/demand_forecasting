"""Row-level Pydantic schemas for the input DataFrames.

These define the per-row contract. ``DataValidator`` enforces it at the
DataFrame level (vectorised) and surfaces a single typed error rather than
running per-row Pydantic checks across millions of rows.
"""
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class SalesRow(BaseModel):
    """Per-row schema for ``sales_history``."""

    model_config = ConfigDict(strict=True, extra="forbid")

    sku_id: str = Field(min_length=1)
    warehouse_id: str = Field(min_length=1)
    date: datetime
    units_sold: int = Field(ge=0)
    on_promo: bool


class InventoryRow(BaseModel):
    """Per-row schema for ``inventory_snapshot``."""

    model_config = ConfigDict(strict=True, extra="forbid")

    sku_id: str = Field(min_length=1)
    warehouse_id: str = Field(min_length=1)
    on_hand_units: int = Field(ge=0)
    in_transit_units: int = Field(ge=0)
    lead_time_days: int = Field(gt=0)
