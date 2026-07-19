"""Reusable building blocks for autoregressive time-series forecasting."""

from .autoregressive import recursive_forecast
from .data import (
    AutoregressiveWindows,
    DirectForecastWindows,
    PooledForecastSeries,
    StationSeries,
    make_autoregressive_windows,
    make_direct_forecast_windows,
    make_pooled_forecast_series,
    validate_time_series,
)
from .registry import DatasetRegistry
from .model_registry import TorchModelRegistry, TorchModelSpec

__all__ = [
    "AutoregressiveWindows",
    "DatasetRegistry",
    "DirectForecastWindows",
    "PooledForecastSeries",
    "StationSeries",
    "TorchModelRegistry",
    "TorchModelSpec",
    "make_autoregressive_windows",
    "make_direct_forecast_windows",
    "make_pooled_forecast_series",
    "recursive_forecast",
    "validate_time_series",
]
