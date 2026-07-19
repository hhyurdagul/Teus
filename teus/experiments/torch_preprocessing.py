"""Leakage-safe preprocessing primitives for curated Torch forecasters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from teus.forecasting.data import DirectForecastWindows


CALENDAR_COLUMNS = ("hour_sin", "hour_cos", "month_sin", "month_cos")


@dataclass(frozen=True)
class TorchPreprocessingState:
    """Fitted transforms and population statistics for model input columns."""

    feature_columns: tuple[str, ...]
    log1p_columns: tuple[str, ...]
    calendar_features: bool
    means: np.ndarray
    scales: np.ndarray

    def __post_init__(self) -> None:
        feature_columns = tuple(self.feature_columns)
        log1p_columns = tuple(self.log1p_columns)
        if not feature_columns:
            raise ValueError("feature_columns must not be empty.")
        if len(set(feature_columns)) != len(feature_columns):
            raise ValueError("feature_columns must not contain duplicates.")
        unknown = sorted(set(log1p_columns) - set(feature_columns))
        if unknown:
            raise ValueError(f"Unknown log1p columns: {', '.join(unknown)}.")
        means = np.asarray(self.means, dtype=np.float64).copy()
        scales = np.asarray(self.scales, dtype=np.float64).copy()
        expected = len(feature_columns) + (
            len(CALENDAR_COLUMNS) if self.calendar_features else 0
        )
        if means.shape != (expected,) or scales.shape != (expected,):
            raise ValueError(
                "means and scales must match the transformed model features."
            )
        if not np.isfinite(means).all() or not np.isfinite(scales).all():
            raise ValueError("means and scales must contain only finite values.")
        if np.any(scales <= 0):
            raise ValueError("scales must be positive.")
        means.setflags(write=False)
        scales.setflags(write=False)
        object.__setattr__(self, "feature_columns", feature_columns)
        object.__setattr__(self, "log1p_columns", log1p_columns)
        object.__setattr__(self, "means", means)
        object.__setattr__(self, "scales", scales)

    @property
    def model_feature_count(self) -> int:
        return len(self.feature_columns) + (
            len(CALENDAR_COLUMNS) if self.calendar_features else 0
        )

    @property
    def model_feature_columns(self) -> tuple[str, ...]:
        return self.feature_columns + (
            CALENDAR_COLUMNS if self.calendar_features else ()
        )


def make_calendar_features(times: np.ndarray | Sequence[object]) -> np.ndarray:
    """Return cyclic hour/month columns for a one-dimensional timestamp array."""

    values = np.asarray(times)
    if values.ndim != 1:
        raise ValueError("times must be one-dimensional.")
    datetimes = values.astype("datetime64[us]")
    hours = (
        (datetimes.astype("datetime64[h]") - datetimes.astype("datetime64[D]"))
        / np.timedelta64(1, "h")
    ).astype(np.float64)
    months = datetimes.astype("datetime64[M]").astype(np.int64) % 12
    hour_angles = 2 * np.pi * hours / 24
    month_angles = 2 * np.pi * months / 12
    return np.column_stack(
        (
            np.sin(hour_angles),
            np.cos(hour_angles),
            np.sin(month_angles),
            np.cos(month_angles),
        )
    )


def _transform_columns(
    values: np.ndarray,
    columns: Sequence[str],
    log1p_columns: frozenset[str],
) -> np.ndarray:
    transformed = np.asarray(values, dtype=np.float64).copy()
    if transformed.shape[-1] != len(columns):
        raise ValueError("values must match the supplied columns.")
    for index, column in enumerate(columns):
        if column not in log1p_columns:
            continue
        selected = transformed[..., index]
        if np.any(selected <= -1):
            raise ValueError(
                f"log1p column {column!r} must contain values greater than -1."
            )
        transformed[..., index] = np.log1p(selected)
    if not np.isfinite(transformed).all():
        raise ValueError("Transformed values must contain only finite values.")
    return transformed


def _append_calendar(
    values: np.ndarray,
    times: np.ndarray,
    *,
    enabled: bool,
) -> np.ndarray:
    if not enabled:
        return values
    flat_times = np.asarray(times).reshape(-1)
    calendar = make_calendar_features(flat_times).reshape(
        *np.asarray(times).shape, len(CALENDAR_COLUMNS)
    )
    return np.concatenate((values, calendar), axis=-1)


def fit_preprocessing(
    windows: DirectForecastWindows,
    *,
    train_indices: np.ndarray,
    log1p_columns: Sequence[str] = (),
    calendar_features: bool = False,
) -> TorchPreprocessingState:
    """Fit transforms on the unique chronological rows used by optimization."""

    indices = np.asarray(train_indices, dtype=np.int64)
    if indices.ndim != 1 or indices.size < 1:
        raise ValueError("train_indices must be a non-empty one-dimensional array.")
    if np.any(indices < 0) or np.any(indices >= windows.targets.shape[0]):
        raise ValueError("train_indices contain an out-of-range sample.")
    columns = tuple(windows.feature_columns)
    logs = tuple(log1p_columns)
    unknown = sorted(set(logs) - set(columns))
    if unknown:
        raise ValueError(f"Unknown log1p columns: {', '.join(unknown)}.")

    following_rows = np.concatenate(
        (
            windows.targets[indices, :1],
            windows.future_covariates[indices, :1, :].reshape(indices.size, -1),
        ),
        axis=1,
    )
    raw_rows = np.vstack((windows.history_values[0], following_rows))
    raw_times = np.concatenate(
        (windows.history_times[0], windows.target_times[indices, 0])
    )
    transformed = _transform_columns(raw_rows, columns, frozenset(logs))
    transformed = _append_calendar(
        transformed,
        raw_times,
        enabled=calendar_features,
    )
    means = transformed.mean(axis=0)
    scales = transformed.std(axis=0)
    scales[scales == 0] = 1.0
    return TorchPreprocessingState(
        feature_columns=columns,
        log1p_columns=logs,
        calendar_features=calendar_features,
        means=means,
        scales=scales,
    )


@dataclass(frozen=True)
class PooledPreprocessingState:
    """Per-station fitted transforms for one pooled multi-station model."""

    stations: tuple[str, ...]
    states: dict[str, TorchPreprocessingState]
    target_station: str
    training_windows: dict[str, int] = field(default_factory=dict)
    validation_windows: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        stations = tuple(self.stations)
        if not stations:
            raise ValueError("stations must not be empty.")
        if len(set(stations)) != len(stations):
            raise ValueError("stations must not contain duplicates.")
        if set(self.states) != set(stations):
            raise ValueError("states must cover exactly the pooled stations.")
        if self.target_station not in self.states:
            raise ValueError("target_station must be one of the pooled stations.")
        contracts = {state.feature_columns for state in self.states.values()}
        if len(contracts) != 1:
            raise ValueError("All station states must share one feature contract.")
        for label, counts in (
            ("training_windows", self.training_windows),
            ("validation_windows", self.validation_windows),
        ):
            if counts and set(counts) != set(stations):
                raise ValueError(f"{label} must cover exactly the pooled stations.")
            if any(
                not isinstance(count, int)
                or isinstance(count, bool)
                or count < 1
                for count in counts.values()
            ):
                raise ValueError(f"{label} values must be positive integers.")
        object.__setattr__(self, "stations", stations)
        object.__setattr__(self, "training_windows", dict(self.training_windows))
        object.__setattr__(self, "validation_windows", dict(self.validation_windows))

    @property
    def station_count(self) -> int:
        return len(self.stations)

    @property
    def target_state(self) -> TorchPreprocessingState:
        return self.states[self.target_station]

    @property
    def training_sample_count(self) -> int:
        return sum(self.training_windows.values())

    @property
    def validation_sample_count(self) -> int:
        return sum(self.validation_windows.values())

    def station_index(self, station: str) -> int:
        return self.stations.index(station)


def fit_series_preprocessing(
    values: np.ndarray,
    times: np.ndarray,
    *,
    row_count: int,
    feature_columns: Sequence[str],
    log1p_columns: Sequence[str] = (),
    calendar_features: bool = False,
) -> TorchPreprocessingState:
    """Fit transforms on the first ``row_count`` chronological series rows.

    For contiguous stride-1 windows this matches ``fit_preprocessing``: the
    unique rows seen by optimization are exactly the series prefix covering
    the first history block plus every training window's first target row.
    """

    if row_count < 1 or row_count > values.shape[0]:
        raise ValueError("row_count must select a non-empty series prefix.")
    columns = tuple(feature_columns)
    logs = tuple(log1p_columns)
    unknown = sorted(set(logs) - set(columns))
    if unknown:
        raise ValueError(f"Unknown log1p columns: {', '.join(unknown)}.")
    transformed = _transform_columns(values[:row_count], columns, frozenset(logs))
    transformed = _append_calendar(
        transformed,
        np.asarray(times)[:row_count],
        enabled=calendar_features,
    )
    means = transformed.mean(axis=0)
    scales = transformed.std(axis=0)
    scales[scales == 0] = 1.0
    return TorchPreprocessingState(
        feature_columns=columns,
        log1p_columns=logs,
        calendar_features=calendar_features,
        means=means,
        scales=scales,
    )


def transform_series(
    values: np.ndarray,
    times: np.ndarray,
    state: TorchPreprocessingState,
) -> np.ndarray:
    """Return one station's fully transformed and standardized series rows."""

    transformed = _transform_columns(
        values, state.feature_columns, frozenset(state.log1p_columns)
    )
    transformed = _append_calendar(
        transformed,
        np.asarray(times),
        enabled=state.calendar_features,
    )
    return (transformed - state.means) / state.scales


def append_station_onehot(
    values: np.ndarray,
    *,
    station_index: int,
    station_count: int,
) -> np.ndarray:
    """Append constant station indicator columns along the last axis."""

    if not 0 <= station_index < station_count:
        raise ValueError("station_index must be within station_count.")
    onehot = np.zeros((*values.shape[:-1], station_count), dtype=values.dtype)
    onehot[..., station_index] = 1.0
    return np.concatenate((values, onehot), axis=-1)


def transform_windows(
    windows: DirectForecastWindows,
    state: TorchPreprocessingState,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform complete direct-horizon windows into model tensors."""

    if tuple(windows.feature_columns) != state.feature_columns:
        raise ValueError("Window feature columns do not match preprocessing state.")
    logs = frozenset(state.log1p_columns)
    histories = _transform_columns(windows.history_values, state.feature_columns, logs)
    histories = _append_calendar(
        histories,
        windows.history_times,
        enabled=state.calendar_features,
    )
    histories = (histories - state.means) / state.scales

    covariate_columns = state.feature_columns[1:]
    covariates = _transform_columns(windows.future_covariates, covariate_columns, logs)
    covariates = _append_calendar(
        covariates,
        windows.target_times,
        enabled=state.calendar_features,
    )
    covariates = (covariates - state.means[1:]) / state.scales[1:]

    targets = _transform_columns(
        windows.targets[..., None],
        state.feature_columns[:1],
        logs,
    )[..., 0]
    targets = (targets - state.means[0]) / state.scales[0]
    return tuple(
        torch.as_tensor(values, dtype=torch.float32)
        for values in (histories, covariates, targets)
    )


def transform_forecast_inputs(
    history_values: np.ndarray,
    future_covariates: np.ndarray,
    *,
    history_times: np.ndarray | None,
    future_times: np.ndarray | None,
    state: TorchPreprocessingState,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply fitted preprocessing to one raw forecast origin."""

    logs = frozenset(state.log1p_columns)
    histories = _transform_columns(history_values, state.feature_columns, logs)
    covariates = _transform_columns(future_covariates, state.feature_columns[1:], logs)
    if state.calendar_features:
        if history_times is None or future_times is None:
            raise ValueError(
                "history_times and future_times are required for calendar features."
            )
        histories = _append_calendar(histories, history_times, enabled=True)
        covariates = _append_calendar(covariates, future_times, enabled=True)
    return (
        (histories - state.means) / state.scales,
        (covariates - state.means[1:]) / state.scales[1:],
    )


def inverse_target(
    values: np.ndarray,
    state: TorchPreprocessingState,
) -> np.ndarray:
    """Convert standardized target predictions back to raw discharge units."""

    raw = np.asarray(values, dtype=np.float64) * state.scales[0] + state.means[0]
    if state.feature_columns[0] in state.log1p_columns:
        raw = np.expm1(raw)
    return np.maximum(raw, 0.0)
