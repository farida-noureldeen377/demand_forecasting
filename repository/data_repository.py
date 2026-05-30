"""Repository: file I/O only. No transformation, no business logic."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..models import ForecastResult


class DataRepository:
    """Thin I/O wrapper. Swap implementations for S3, GCS, etc. without touching services."""

    def load_sales(self, path: Path) -> pd.DataFrame:
        """Load ``sales_history`` from CSV. Caller validates the result."""
        return pd.read_csv(path, parse_dates=["date"])

    def load_inventory(self, path: Path) -> pd.DataFrame:
        """Load ``inventory_snapshot`` from CSV. Caller validates the result."""
        return pd.read_csv(path)

    def save_result(self, result: ForecastResult, path: Path) -> None:
        """Write the result as UTF-8 JSON. Atomic write so partial files never appear."""
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(result.to_json(), encoding="utf-8")
        tmp.replace(path)
