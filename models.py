"""Output data models. Pydantic enforces the JSON contract — no extra keys, no nulls."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DataQualityFlag = Literal["OK", "IMPUTED", "INSUFFICIENT_HISTORY"]


class ForecastEntry(BaseModel):
    """A single SKU/warehouse forecast row. Maps 1:1 to the output JSON schema."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    sku_id: str = Field(min_length=1)
    warehouse_id: str = Field(min_length=1)
    forecast_units: list[int]
    forecast_lower_95: list[int]
    forecast_upper_95: list[int]
    reorder_point: int = Field(ge=0)
    reorder_quantity: int = Field(ge=0)
    safety_stock: int = Field(ge=0)
    data_quality_flag: DataQualityFlag


class SkippedSeries(BaseModel):
    """Records a SKU/warehouse that could not be forecast, with the reason."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    sku_id: str = Field(min_length=1)
    warehouse_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class ForecastResult(BaseModel):
    """Top-level batch output. Serializable directly to the JSON schema in the spec."""

    model_config = ConfigDict(strict=True, extra="forbid")

    generated_at: str
    horizon_days: int = Field(gt=0)
    forecasts: list[ForecastEntry]
    skipped_series: list[SkippedSeries]

    def to_json(self) -> str:
        """Serialize to the spec JSON. No null values, no extra keys."""
        return self.model_dump_json()
