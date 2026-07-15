from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import polars as pl


REQUIRED_COLUMNS = ("Tarih", "Yagis", "Debi")


@dataclass(frozen=True)
class ForecastWindows:
    """Model-ready history windows and their future discharge targets."""

    features: np.ndarray
    targets: np.ndarray
    origin_times: np.ndarray
    target_times: np.ndarray


def validate_data(df: pl.DataFrame) -> None:
    """Validate the small input contract used by the forecasting pipeline."""

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    if df.height == 0:
        raise ValueError("Data must contain at least one row.")

    if not df.schema["Tarih"].is_temporal():
        raise ValueError("Tarih must be a date or datetime column.")
    if not df.schema["Yagis"].is_numeric() or not df.schema["Debi"].is_numeric():
        raise ValueError("Yagis and Debi must be numeric columns.")

    if sum(df.select(REQUIRED_COLUMNS).null_count().row(0)):
        raise ValueError("Tarih, Yagis, and Debi must not contain null values.")

    values = df.select("Yagis", "Debi").to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Yagis and Debi must contain only finite values.")

    times = df["Tarih"].to_list()
    if any(current <= previous for previous, current in zip(times, times[1:])):
        raise ValueError("Tarih must be strictly increasing.")
    if any(current - previous != timedelta(hours=1) for previous, current in zip(times, times[1:])):
        raise ValueError("Tarih must contain continuous hourly observations.")


def make_windows(
    df: pl.DataFrame,
    starts: range,
    history: int,
    horizon: int,
) -> ForecastWindows:
    """Build windows beginning at the supplied row indices."""

    values = df.select("Yagis", "Debi").to_numpy()
    discharge = df["Debi"].to_numpy()
    times = df["Tarih"].to_numpy()

    features = []
    targets = []
    origin_times = []
    target_times = []

    for start in starts:
        target_start = start + history
        target_end = target_start + horizon
        features.append(values[start:target_start].reshape(-1))
        targets.append(discharge[target_start:target_end])
        origin_times.append(times[target_start - 1])
        target_times.append(times[target_start:target_end])

    return ForecastWindows(
        features=np.asarray(features, dtype=np.float64),
        targets=np.asarray(targets, dtype=np.float64),
        origin_times=np.asarray(origin_times),
        target_times=np.asarray(target_times),
    )


def prepare_train_test(
    df: pl.DataFrame,
    history: int,
    horizon: int,
    test_hours: int,
) -> tuple[ForecastWindows, ForecastWindows]:
    """Create chronological training and rolling test windows."""

    validate_data(df)

    if history < 1:
        raise ValueError("history must be at least 1.")
    if horizon < 1:
        raise ValueError("horizon must be at least 1.")
    if test_hours < horizon:
        raise ValueError("test_hours must be greater than or equal to horizon.")

    minimum_rows = history + horizon + test_hours
    if df.height < minimum_rows:
        raise ValueError(
            f"Not enough data: need at least {minimum_rows} rows for the requested "
            "history, horizon, and test period."
        )

    test_start = df.height - test_hours

    # A training target must finish before the first test timestamp.
    train_starts = range(0, test_start - history - horizon + 1)

    # Each test target begins in the test period and has a complete horizon.
    test_starts = range(test_start - history, df.height - history - horizon + 1)

    return (
        make_windows(df, train_starts, history, horizon),
        make_windows(df, test_starts, history, horizon),
    )
