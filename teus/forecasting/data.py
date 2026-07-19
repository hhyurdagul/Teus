from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Mapping, Sequence

import numpy as np
import polars as pl


@dataclass(frozen=True)
class AutoregressiveWindows:
    """One-step supervised samples built from chronological history windows."""

    features: np.ndarray
    targets: np.ndarray
    target_times: np.ndarray
    feature_columns: tuple[str, ...]


@dataclass(frozen=True)
class DirectForecastWindows:
    """Multi-step samples with history, known covariates, and target horizons."""

    history_values: np.ndarray
    history_times: np.ndarray
    future_covariates: np.ndarray
    targets: np.ndarray
    target_times: np.ndarray
    feature_columns: tuple[str, ...]


@dataclass(frozen=True)
class StationSeries:
    """One station's chronological raw values kept as arrays, not windows."""

    values: np.ndarray
    times: np.ndarray

    def window_count(self, history: int, horizon: int) -> int:
        return self.values.shape[0] - history - horizon + 1


@dataclass(frozen=True)
class PooledForecastSeries:
    """Pre-cutoff series for every pooled station, in stable sorted order.

    Windows are derived lazily from the series so pooled stride-1 training
    never materializes the full window tensor.
    """

    stations: tuple[str, ...]
    series: dict[str, StationSeries]
    history: int
    horizon: int
    feature_columns: tuple[str, ...]


def make_pooled_forecast_series(
    frames: Mapping[str, pl.DataFrame],
    history: int,
    horizon: int,
    *,
    cutoff: datetime,
    time_col: str = "Tarih",
    target_col: str = "Debi",
    covariate_cols: Sequence[str] = ("Yagis",),
    validate: bool = False,
) -> PooledForecastSeries:
    """Collect every station's raw series strictly before ``cutoff``.

    Filtering each station at the cutoff is the no-leakage guarantee: no
    training window can contain rows at or after the evaluated forecast
    origin. Stations too short to yield a single window are skipped with a
    warning so heterogeneous station coverage never aborts a backtest.
    """

    if history < 1 or horizon < 1:
        raise ValueError("history and horizon must be at least 1.")
    if not frames:
        raise ValueError("frames must contain at least one station.")
    feature_columns = _column_contract(time_col, target_col, covariate_cols)
    minimum_rows = history + horizon
    stations: list[str] = []
    series: dict[str, StationSeries] = {}
    for station in sorted(frames):
        frame = frames[station]
        if validate:
            validate_time_series(
                frame,
                time_col=time_col,
                target_col=target_col,
                covariate_cols=covariate_cols,
            )
        filtered = frame.filter(pl.col(time_col) < cutoff)
        if filtered.height < minimum_rows:
            warnings.warn(
                f"Skipping station {station!r} for this event's pooled training: "
                f"only {filtered.height} rows exist before the {cutoff} forecast "
                f"origin (need at least {minimum_rows}). The evaluated station "
                "still runs; later events include this station automatically.",
                stacklevel=2,
            )
            continue
        stations.append(station)
        series[station] = StationSeries(
            values=np.asarray(
                filtered.select(feature_columns).to_numpy(), dtype=np.float64
            ),
            times=filtered[time_col].to_numpy(),
        )
    if not stations:
        raise ValueError(f"No station has enough rows before {cutoff}.")
    return PooledForecastSeries(
        stations=tuple(stations),
        series=series,
        history=history,
        horizon=horizon,
        feature_columns=feature_columns,
    )


def _column_contract(
    time_col: str, target_col: str, covariate_cols: Sequence[str]
) -> tuple[str, ...]:
    covariates = tuple(covariate_cols)
    if len(set(covariates)) != len(covariates):
        raise ValueError("covariate_cols must not contain duplicates.")
    if target_col in covariates:
        raise ValueError("target_col must not also appear in covariate_cols.")
    if time_col == target_col or time_col in covariates:
        raise ValueError("time_col must be distinct from target and covariate columns.")
    return (target_col, *covariates)


def validate_time_series(
    df: pl.DataFrame,
    *,
    time_col: str = "Tarih",
    target_col: str = "Debi",
    covariate_cols: Sequence[str] = ("Yagis",),
) -> None:
    """Validate the strict hourly input contract used by the forecasting engine."""

    if not isinstance(df, pl.DataFrame):
        raise TypeError("data must be a Polars DataFrame.")

    feature_columns = _column_contract(time_col, target_col, covariate_cols)
    required = (time_col, *feature_columns)
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if df.is_empty():
        raise ValueError("Data must contain at least one row.")
    if not df.schema[time_col].is_temporal():
        raise ValueError(f"{time_col} must be a temporal column.")

    non_numeric = [
        column for column in feature_columns if not df.schema[column].is_numeric()
    ]
    if non_numeric:
        raise ValueError(f"Numeric columns required: {', '.join(non_numeric)}")
    if sum(df.select(required).null_count().row(0)):
        raise ValueError("Time, target, and covariate columns must not contain nulls.")

    values = df.select(feature_columns).to_numpy()
    if not np.isfinite(values).all():
        raise ValueError(
            "Target and covariate columns must contain only finite values."
        )

    times = df[time_col].to_list()
    if any(current <= previous for previous, current in zip(times, times[1:])):
        raise ValueError(f"{time_col} must be strictly increasing.")
    if any(
        current - previous != timedelta(hours=1)
        for previous, current in zip(times, times[1:])
    ):
        raise ValueError(f"{time_col} must contain continuous hourly observations.")


def make_autoregressive_windows(
    df: pl.DataFrame,
    history: int,
    *,
    time_col: str = "Tarih",
    target_col: str = "Debi",
    covariate_cols: Sequence[str] = ("Yagis",),
    validate: bool = True,
) -> AutoregressiveWindows:
    """Create flattened history windows and one-step-ahead targets.

    Feature rows are ordered from oldest to newest. Within each row the target is
    first, followed by covariates in the order supplied by ``covariate_cols``.
    """

    if history < 1:
        raise ValueError("history must be at least 1.")
    feature_columns = _column_contract(time_col, target_col, covariate_cols)
    if validate:
        validate_time_series(
            df,
            time_col=time_col,
            target_col=target_col,
            covariate_cols=covariate_cols,
        )
    if df.height <= history:
        raise ValueError(
            f"Not enough data: need at least {history + 1} rows for history={history}."
        )

    values = np.asarray(df.select(feature_columns).to_numpy(), dtype=np.float64)
    targets = np.asarray(df[target_col].to_numpy()[history:], dtype=np.float64)
    target_times = df[time_col].to_numpy()[history:]
    sample_count = df.height - history
    feature_count = len(feature_columns)
    features = np.empty((sample_count, history * feature_count), dtype=np.float64)
    for index in range(sample_count):
        features[index] = values[index : index + history].reshape(-1)

    return AutoregressiveWindows(
        features=features,
        targets=targets,
        target_times=target_times,
        feature_columns=feature_columns,
    )


def make_direct_forecast_windows(
    df: pl.DataFrame,
    history: int,
    horizon: int,
    *,
    time_col: str = "Tarih",
    target_col: str = "Debi",
    covariate_cols: Sequence[str] = ("Yagis",),
    validate: bool = True,
) -> DirectForecastWindows:
    """Create direct multi-horizon samples from chronological observations."""

    if history < 1:
        raise ValueError("history must be at least 1.")
    if horizon < 1:
        raise ValueError("horizon must be at least 1.")
    feature_columns = _column_contract(time_col, target_col, covariate_cols)
    if validate:
        validate_time_series(
            df,
            time_col=time_col,
            target_col=target_col,
            covariate_cols=covariate_cols,
        )

    minimum_rows = history + horizon
    if df.height < minimum_rows:
        raise ValueError(
            f"Not enough data: need at least {minimum_rows} rows for "
            f"history={history} and horizon={horizon}."
        )

    values = np.asarray(df.select(feature_columns).to_numpy(), dtype=np.float64)
    times = df[time_col].to_numpy()
    sample_count = df.height - history - horizon + 1
    covariate_count = len(feature_columns) - 1
    history_values = np.empty(
        (sample_count, history, len(feature_columns)), dtype=np.float64
    )
    history_times = np.empty((sample_count, history), dtype=times.dtype)
    future_covariates = np.empty(
        (sample_count, horizon, covariate_count), dtype=np.float64
    )
    targets = np.empty((sample_count, horizon), dtype=np.float64)
    target_times = np.empty((sample_count, horizon), dtype=times.dtype)

    for index in range(sample_count):
        target_start = index + history
        target_end = target_start + horizon
        history_values[index] = values[index:target_start]
        history_times[index] = times[index:target_start]
        future_covariates[index] = values[target_start:target_end, 1:]
        targets[index] = values[target_start:target_end, 0]
        target_times[index] = times[target_start:target_end]

    return DirectForecastWindows(
        history_values=history_values,
        history_times=history_times,
        future_covariates=future_covariates,
        targets=targets,
        target_times=target_times,
        feature_columns=feature_columns,
    )
