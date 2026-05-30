"""Forecasting interface and concrete models."""
from .base import ForecastModel, ForecastOutput
from .naive import NaiveMeanForecastModel
from .statistical import HoltWintersForecastModel

__all__ = [
    "ForecastModel",
    "ForecastOutput",
    "HoltWintersForecastModel",
    "NaiveMeanForecastModel",
]
