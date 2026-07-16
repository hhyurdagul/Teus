"""Reusable building blocks for autoregressive time-series forecasting."""

from .autoregressive import recursive_forecast
from .data import AutoregressiveWindows, make_autoregressive_windows, validate_time_series
from .registry import DatasetRegistry

__all__ = [
    "AutoregressiveWindows",
    "DatasetRegistry",
    "make_autoregressive_windows",
    "recursive_forecast",
    "validate_time_series",
]
