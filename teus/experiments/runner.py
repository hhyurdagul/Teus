from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from typing import Any, Callable, Generic, Mapping, Sequence, TypeVar, cast

import numpy as np
import polars as pl
from sklearn.base import clone, is_regressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tqdm.auto import tqdm

from teus.detect_discharge_times import build_peak_date_ranges
from teus.forecasting import (
    TorchModelSpec,
    make_autoregressive_windows,
    make_direct_forecast_windows,
    make_pooled_forecast_series,
    recursive_forecast,
    validate_time_series,
)

from .torch_training import (
    FittedTorchModel,
    TorchTrainingConfig,
    train_pooled_torch_model,
    train_torch_model,
)
from .artifacts import ArtifactConfig, ArtifactStore, RunArtifacts


@dataclass(frozen=True)
class PoolingConfig:
    """Multi-station corpora and window subsampling for pooled Torch runs."""

    frames: Mapping[str, pl.DataFrame]
    train_stride: int = 1
    max_windows_per_station: int | None = None

    def __post_init__(self) -> None:
        if not self.frames:
            raise ValueError("frames must contain at least one station.")
        if any(not isinstance(name, str) or not name for name in self.frames):
            raise ValueError("frames must be keyed by non-empty station labels.")
        if self.train_stride < 1:
            raise ValueError("train_stride must be at least 1.")
        if self.max_windows_per_station is not None and (
            self.max_windows_per_station < 1
        ):
            raise ValueError("max_windows_per_station must be at least 1.")


TModel = TypeVar("TModel")


@dataclass(frozen=True)
class ExperimentResult(Generic[TModel]):
    """Models and evaluation tables produced by an event backtest run."""

    models: tuple[TModel, ...]
    events: pl.DataFrame
    predictions: pl.DataFrame
    metrics: pl.DataFrame
    artifacts: RunArtifacts | None = None


FitPredict = Callable[[pl.DataFrame, pl.DataFrame], tuple[TModel, np.ndarray, int]]


def _validate_estimator(model: Any) -> None:
    try:
        candidate = clone(model)
    except Exception as error:
        raise TypeError("model must be a cloneable scikit-learn estimator.") from error
    if not is_regressor(candidate):
        raise TypeError("model must be a scikit-learn regressor.")


def _validate_common_inputs(
    *,
    data: pl.DataFrame,
    history: int,
    horizon: int,
    backtest_count: int,
    time_col: str,
    target_col: str,
    covariate_cols: Sequence[str],
    peak_quantile: float,
) -> tuple[str, ...]:
    if history < 1:
        raise ValueError("history must be at least 1.")
    if horizon != 72:
        raise ValueError("horizon must be exactly 72 hours.")
    if backtest_count < 1:
        raise ValueError("backtest_count must be at least 1.")
    if not 0 < peak_quantile < 1:
        raise ValueError("peak_quantile must be between 0 and 1.")
    if not isinstance(data, pl.DataFrame):
        raise TypeError("data must be a Polars DataFrame.")

    covariates = tuple(covariate_cols)
    validate_time_series(
        data,
        time_col=time_col,
        target_col=target_col,
        covariate_cols=covariates,
    )
    return covariates


def _select_events(
    *,
    data: pl.DataFrame,
    history: int,
    horizon: int,
    backtest_count: int,
    time_col: str,
    target_col: str,
    peak_quantile: float,
) -> list[dict[str, object]]:
    minimum_range_start = (
        cast(datetime, data[time_col][history + 1])
        if data.height > history + 1
        else cast(datetime, data[time_col].max()) + timedelta(hours=1)
    )
    detected = build_peak_date_ranges(
        data,
        value_col=target_col,
        time_col=time_col,
        range_hours=horizon,
        n_ranges=backtest_count,
        peak_quantile=peak_quantile,
        minimum_range_start=minimum_range_start,
    )
    max_time = cast(datetime, data[time_col].max())
    eligible: list[dict[str, object]] = []
    for event in detected.iter_rows(named=True):
        forecast_start = cast(datetime, event["range_start"])
        forecast_end = forecast_start + timedelta(hours=horizon - 1)
        train_rows = data.filter(pl.col(time_col) < forecast_start).height
        if train_rows <= history or forecast_end > max_time:
            continue
        eligible.append(
            {
                **event,
                "forecast_start": forecast_start,
                "forecast_end": forecast_end,
                "train_rows": train_rows,
            }
        )

    if not eligible:
        raise ValueError(
            "No qualifying events exceed the discharge threshold with enough "
            "history and complete forecast data."
        )
    return eligible


def _metric_row(
    *,
    scope: str,
    backtest_id: int | None,
    actual: np.ndarray,
    predicted: np.ndarray,
    discharge_threshold: float,
) -> dict[str, object]:
    extreme_mask = actual > discharge_threshold
    mape_count = int(extreme_mask.sum())
    if not mape_count:
        raise ValueError(
            f"The {scope} metric scope has no observations above the discharge "
            f"threshold ({discharge_threshold})."
        )
    mape = float(
        np.mean(
            np.abs(
                (actual[extreme_mask] - predicted[extreme_mask]) / actual[extreme_mask]
            )
        )
        * 100
    )
    return {
        "scope": scope,
        "backtest_id": backtest_id,
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "r2": float(r2_score(actual, predicted)),
        "mape": mape,
        "mape_count": mape_count,
        "discharge_threshold": discharge_threshold,
    }


def _execute_backtests(
    *,
    data: pl.DataFrame,
    selected: list[dict[str, object]],
    horizon: int,
    time_col: str,
    target_col: str,
    discharge_threshold: float,
    fit_predict: FitPredict[TModel],
    progress: bool,
    progress_description: str,
) -> ExperimentResult[TModel]:
    fitted_models: list[TModel] = []
    event_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []

    event_progress = tqdm(
        selected,
        desc=progress_description,
        unit="event",
        disable=not progress,
    )
    for backtest_id, event in enumerate(event_progress, start=1):
        event_progress.set_postfix(
            backtest=f"{backtest_id}/{len(selected)}",
            peak=str(event["peak_time"]),
        )
        forecast_start = cast(datetime, event["forecast_start"])
        forecast_end = cast(datetime, event["forecast_end"])
        train_df = data.filter(pl.col(time_col) < forecast_start)
        forecast_df = data.filter(
            pl.col(time_col).is_between(forecast_start, forecast_end, closed="both")
        )
        if forecast_df.height != horizon:
            raise ValueError(
                f"Event at {event['peak_time']} does not contain a complete horizon."
            )

        fitted, predicted, train_samples = fit_predict(train_df, forecast_df)
        predicted = np.asarray(predicted, dtype=np.float64)
        if predicted.shape != (horizon,):
            raise ValueError(
                f"The forecasting strategy must return shape ({horizon},), "
                f"got {predicted.shape}."
            )
        if not np.isfinite(predicted).all():
            raise RuntimeError(
                "The forecasting strategy produced non-finite predictions."
            )
        actual = np.asarray(forecast_df[target_col].to_numpy(), dtype=np.float64)

        fitted_models.append(fitted)
        event_rows.append(
            {"backtest_id": backtest_id, **event, "train_samples": train_samples}
        )
        for step, (timestamp, observed, estimate) in enumerate(
            zip(forecast_df[time_col], actual, predicted), start=1
        ):
            prediction_rows.append(
                {
                    "backtest_id": backtest_id,
                    "peak_time": event["peak_time"],
                    time_col: timestamp,
                    "step": step,
                    "actual": float(observed),
                    "predicted": float(estimate),
                }
            )
        metric_rows.append(
            _metric_row(
                scope="event",
                backtest_id=backtest_id,
                actual=actual,
                predicted=predicted,
                discharge_threshold=discharge_threshold,
            )
        )

    all_actual = np.asarray(
        [row["actual"] for row in prediction_rows], dtype=np.float64
    )
    all_predicted = np.asarray(
        [row["predicted"] for row in prediction_rows], dtype=np.float64
    )
    metric_rows.append(
        _metric_row(
            scope="overall",
            backtest_id=None,
            actual=all_actual,
            predicted=all_predicted,
            discharge_threshold=discharge_threshold,
        )
    )

    return ExperimentResult(
        models=tuple(fitted_models),
        events=pl.DataFrame(event_rows),
        predictions=pl.DataFrame(prediction_rows),
        metrics=pl.DataFrame(metric_rows),
    )


def run_ml_experiment(
    *,
    model: Any,
    data: pl.DataFrame,
    history: int = 168,
    horizon: int = 72,
    backtest_count: int = 1,
    time_col: str = "Tarih",
    target_col: str = "Debi",
    covariate_cols: Sequence[str] = ("Yagis",),
    peak_quantile: float = 0.99,
    progress: bool = True,
    artifacts: ArtifactConfig | None = ArtifactConfig(),
) -> ExperimentResult[Any]:
    """Run recursive sklearn forecasts over the newest qualifying events."""

    covariates = _validate_common_inputs(
        data=data,
        history=history,
        horizon=horizon,
        backtest_count=backtest_count,
        time_col=time_col,
        target_col=target_col,
        covariate_cols=covariate_cols,
        peak_quantile=peak_quantile,
    )
    _validate_estimator(model)
    selected = _select_events(
        data=data,
        history=history,
        horizon=horizon,
        backtest_count=backtest_count,
        time_col=time_col,
        target_col=target_col,
        peak_quantile=peak_quantile,
    )
    artifact_store = ArtifactStore(artifacts) if artifacts is not None else None
    if artifact_store is not None:
        artifact_store.prepare()
    feature_columns = (target_col, *covariates)
    discharge_threshold = float(data[target_col].quantile(peak_quantile))

    def fit_predict(
        train_df: pl.DataFrame, forecast_df: pl.DataFrame
    ) -> tuple[Any, np.ndarray, int]:
        windows = make_autoregressive_windows(
            train_df,
            history,
            time_col=time_col,
            target_col=target_col,
            covariate_cols=covariates,
            validate=False,
        )
        fitted = clone(model)
        fitted.fit(windows.features, windows.targets)
        history_values = np.asarray(
            train_df.tail(history).select(feature_columns).to_numpy(),
            dtype=np.float64,
        )
        future_covariates = (
            np.asarray(forecast_df.select(covariates).to_numpy(), dtype=np.float64)
            if covariates
            else None
        )
        predicted = recursive_forecast(
            fitted,
            history_values,
            horizon,
            future_covariates=future_covariates,
        )
        return fitted, predicted, windows.targets.size

    result = _execute_backtests(
        data=data,
        selected=selected,
        horizon=horizon,
        time_col=time_col,
        target_col=target_col,
        discharge_threshold=discharge_threshold,
        fit_predict=fit_predict,
        progress=progress,
        progress_description="ML event backtests",
    )
    if artifact_store is None:
        return result
    run_artifacts = artifact_store.archive_run(
        result=result,
        data=data,
        family="ml",
        model_name=type(model).__name__,
        model_hyperparameters=(
            model.get_params(deep=True) if hasattr(model, "get_params") else {}
        ),
        training_hyperparameters=None,
        run_parameters={
            "history": history,
            "horizon": horizon,
            "backtest_count": backtest_count,
            "requested_backtest_count": backtest_count,
            "actual_backtest_count": len(selected),
            "time_col": time_col,
            "target_col": target_col,
            "covariate_cols": covariates,
            "peak_quantile": peak_quantile,
            "progress": progress,
        },
    )
    return replace(result, artifacts=run_artifacts)


def run_torch_experiment(
    *,
    model: TorchModelSpec,
    data: pl.DataFrame,
    training: TorchTrainingConfig = TorchTrainingConfig(),
    history: int = 168,
    horizon: int = 72,
    backtest_count: int = 1,
    time_col: str = "Tarih",
    target_col: str = "Debi",
    covariate_cols: Sequence[str] = ("Yagis",),
    peak_quantile: float = 0.99,
    artifacts: ArtifactConfig | None = ArtifactConfig(),
    pooling: PoolingConfig | None = None,
    station_label: str | None = None,
) -> ExperimentResult[FittedTorchModel]:
    """Run direct-horizon Torch forecasts over the newest qualifying events.

    With ``pooling``, each event's model trains on every pooled station's
    windows before that event's forecast origin, while event selection and
    evaluation stay on ``data`` (the ``station_label`` series).
    """

    if not isinstance(model, TorchModelSpec):
        raise TypeError("model must be created by TorchModelRegistry.create().")
    if not isinstance(training, TorchTrainingConfig):
        raise TypeError("training must be a TorchTrainingConfig.")
    if pooling is not None:
        if not isinstance(pooling, PoolingConfig):
            raise TypeError("pooling must be a PoolingConfig.")
        if station_label is None or station_label not in pooling.frames:
            raise ValueError(
                "station_label must name the evaluated station in pooling.frames."
            )
        target_frame = pooling.frames[station_label]
        if target_frame is not data and not target_frame.equals(data):
            raise ValueError(
                "pooling.frames[station_label] must match the evaluated data."
            )
        for label, frame in pooling.frames.items():
            if label == station_label:
                continue
            validate_time_series(
                frame,
                time_col=time_col,
                target_col=target_col,
                covariate_cols=tuple(covariate_cols),
            )
    covariates = _validate_common_inputs(
        data=data,
        history=history,
        horizon=horizon,
        backtest_count=backtest_count,
        time_col=time_col,
        target_col=target_col,
        covariate_cols=covariate_cols,
        peak_quantile=peak_quantile,
    )
    selected = _select_events(
        data=data,
        history=history,
        horizon=horizon,
        backtest_count=backtest_count,
        time_col=time_col,
        target_col=target_col,
        peak_quantile=peak_quantile,
    )
    artifact_store = ArtifactStore(artifacts) if artifacts is not None else None
    if artifact_store is not None:
        artifact_store.prepare()
    feature_columns = (target_col, *covariates)
    discharge_threshold = float(data[target_col].quantile(peak_quantile))
    artifact_model_name = f"{model.name}_pool" if pooling is not None else model.name

    def fit_predict(
        train_df: pl.DataFrame, forecast_df: pl.DataFrame
    ) -> tuple[FittedTorchModel, np.ndarray, int]:
        if pooling is not None:
            forecast_start = cast(datetime, forecast_df[time_col][0])
            pooled = make_pooled_forecast_series(
                pooling.frames,
                history,
                horizon,
                cutoff=forecast_start,
                time_col=time_col,
                target_col=target_col,
                covariate_cols=covariates,
            )
            fitted = train_pooled_torch_model(
                spec=model,
                pooled=pooled,
                training=training,
                target_station=cast(str, station_label),
                train_stride=pooling.train_stride,
                max_windows_per_station=pooling.max_windows_per_station,
            )
            train_samples = fitted.pooled.training_sample_count
        else:
            windows = make_direct_forecast_windows(
                train_df,
                history,
                horizon,
                time_col=time_col,
                target_col=target_col,
                covariate_cols=covariates,
                validate=False,
            )
            fitted = train_torch_model(spec=model, windows=windows, training=training)
            train_samples = windows.targets.shape[0]
        history_values = np.asarray(
            train_df.tail(history).select(feature_columns).to_numpy(),
            dtype=np.float64,
        )
        future_covariates = (
            np.asarray(forecast_df.select(covariates).to_numpy(), dtype=np.float64)
            if covariates
            else None
        )
        predicted = fitted.forecast(
            history_values,
            future_covariates,
            history_times=train_df.tail(history)[time_col].to_numpy(),
            future_times=forecast_df[time_col].to_numpy(),
        )
        return fitted, predicted, train_samples

    result = _execute_backtests(
        data=data,
        selected=selected,
        horizon=horizon,
        time_col=time_col,
        target_col=target_col,
        discharge_threshold=discharge_threshold,
        fit_predict=fit_predict,
        progress=training.progress,
        progress_description=f"Torch event backtests ({model.name})",
    )
    if artifact_store is None:
        return result
    run_artifacts = artifact_store.archive_run(
        result=result,
        data=data,
        family="torch",
        model_name=artifact_model_name,
        model_hyperparameters=asdict(model),
        training_hyperparameters=asdict(training),
        run_parameters={
            "history": history,
            "horizon": horizon,
            "backtest_count": backtest_count,
            "requested_backtest_count": backtest_count,
            "actual_backtest_count": len(selected),
            "time_col": time_col,
            "target_col": target_col,
            "covariate_cols": covariates,
            "peak_quantile": peak_quantile,
            "training_scope": "pooled" if pooling is not None else "station",
            **(
                {
                    "pooled_stations": sorted(pooling.frames),
                    "pooled_train_stride": pooling.train_stride,
                    "pooled_max_windows_per_station": (
                        pooling.max_windows_per_station
                    ),
                    "target_station": station_label,
                }
                if pooling is not None
                else {}
            ),
        },
    )
    return replace(result, artifacts=run_artifacts)
