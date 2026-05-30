"""Typed exception hierarchy. No broad ``except`` outside conversion to skipped_series."""


class DemandForecastError(Exception):
    """Root error for this package."""


class SchemaValidationError(DemandForecastError):
    """Raised when input data violates the typed schema contract."""


class InsufficientHistoryError(DemandForecastError):
    """Raised when a SKU/warehouse series has too little history to forecast."""


class MissingInventoryError(DemandForecastError):
    """Raised when no inventory snapshot exists for a (sku, warehouse) pair."""


class ForecastModelError(DemandForecastError):
    """Raised when a forecast model fails to fit or predict."""


class ConfigError(DemandForecastError):
    """Raised when ``ForecastConfig`` is constructed with invalid values."""
