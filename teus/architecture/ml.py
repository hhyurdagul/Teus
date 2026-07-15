from __future__ import annotations
from sklearn.linear_model import LinearRegression

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .data import ForecastWindows, prepare_train_test


@dataclass(frozen=True)
class ForecastResult:
    """Everything produced by one training and evaluation run."""

    model: Any
    predictions: pl.DataFrame
    metrics: pl.DataFrame


def _prediction_table(
    windows: ForecastWindows,
    predicted: np.ndarray,
    horizon: int,
) -> pl.DataFrame:
    sample_count = windows.targets.shape[0]
    return pl.DataFrame(
        {
            "origin_time": np.repeat(windows.origin_times, horizon),
            "Tarih": windows.target_times.reshape(-1),
            "horizon": np.tile(np.arange(1, horizon + 1), sample_count),
            "actual": windows.targets.reshape(-1),
            "predicted": np.asarray(predicted).reshape(-1),
        }
    )


def _metric_table(model_name: str, actual: np.ndarray, predicted: np.ndarray) -> pl.DataFrame:
    actual_flat = actual.reshape(-1)
    predicted_flat = np.asarray(predicted).reshape(-1)
    return pl.DataFrame(
        {
            "model": [model_name],
            "mae": [mean_absolute_error(actual_flat, predicted_flat)],
            "rmse": [mean_squared_error(actual_flat, predicted_flat) ** 0.5],
            "r2": [r2_score(actual_flat, predicted_flat)],
        }
    )


def run_pipeline(
    df: pl.DataFrame,
    history: int = 168,
    horizon: int = 24,
    test_hours: int = 24 * 30,
) -> ForecastResult:
    """Train a discharge model and evaluate it on a chronological holdout."""

    estimator = LinearRegression()
    train, test = prepare_train_test(df, history, horizon, test_hours)

    estimator.fit(train.features, train.targets)
    predicted = estimator.predict(test.features)

    return ForecastResult(
        model=estimator,
        predictions=_prediction_table(test, predicted, horizon),
        metrics=_metric_table("LinearRegression", test.targets, predicted),
    )
