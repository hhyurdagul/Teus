"""Reusable building blocks for autoregressive time-series forecasting."""

from .autoregressive import recursive_forecast
from .data import (
    AutoregressiveWindows,
    DirectForecastWindows,
    make_autoregressive_windows,
    make_direct_forecast_windows,
    validate_time_series,
)
from .registry import DatasetRegistry
from .model_registry import TorchModelRegistry, TorchModelSpec

__all__ = [
    "AutoregressiveWindows",
    "DatasetRegistry",
    "DirectForecastWindows",
    "TorchModelRegistry",
    "TorchModelSpec",
    "make_autoregressive_windows",
    "make_direct_forecast_windows",
    "recursive_forecast",
    "validate_time_series",
]
