from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from typing import Any, Callable, Generic, Sequence, TypeVar, cast

import numpy as np
import polars as pl
from sklearn.base import clone, is_regressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tqdm.auto import tqdm

from teus.detect_discharge_times import build_peak_date_ranges
from teus.forecasting import (
    TimesFMForecaster,
    TimesFMForecast,
    TimesFMModelSpec,
    TorchModelSpec,
    make_autoregressive_windows,
    make_direct_forecast_windows,
    recursive_forecast,
    validate_time_series,
)

from .torch_training import (
    FittedTorchModel,
    TorchTrainingConfig,
    train_torch_model,
)
from .artifacts import ArtifactConfig, ArtifactStore, RunArtifacts


TModel = TypeVar("TModel")


@dataclass(frozen=True)
class ExperimentResult(Generic[TModel]):
    """Models and evaluation tables produced by an event backtest run."""

    models: tuple[TModel, ...]
    events: pl.DataFrame
    predictions: pl.DataFrame
    metrics: pl.DataFrame
    artifacts: RunArtifacts | None = None


FitPredict = Callable[
    [pl.DataFrame, pl.DataFrame],
    tuple[TModel, np.ndarray | TimesFMForecast, int],
]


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

        fitted, forecast, train_samples = fit_predict(train_df, forecast_df)
        quantiles: dict[str, np.ndarray] = {}
        if isinstance(forecast, TimesFMForecast):
            predicted = np.asarray(forecast.point, dtype=np.float64)
            quantile_values = np.asarray(forecast.quantiles, dtype=np.float64)
            if quantile_values.shape != (
                horizon,
                len(forecast.quantile_levels),
            ):
                raise ValueError(
                    "The forecasting strategy returned invalid quantile shape "
                    f"{quantile_values.shape}."
                )
            if not np.isfinite(quantile_values).all():
                raise RuntimeError(
                    "The forecasting strategy produced non-finite quantiles."
                )
            quantiles = {
                f"q{round(level * 100):02d}": quantile_values[:, index]
                for index, level in enumerate(forecast.quantile_levels)
            }
        else:
            predicted = np.asarray(forecast, dtype=np.float64)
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
        for row_index, (timestamp, observed, estimate) in enumerate(
            zip(forecast_df[time_col], actual, predicted), start=1
        ):
            prediction_rows.append(
                {
                    "backtest_id": backtest_id,
                    "peak_time": event["peak_time"],
                    time_col: timestamp,
                    "step": row_index,
                    "actual": float(observed),
                    "predicted": float(estimate),
                    **{
                        column: float(values[row_index - 1])
                        for column, values in quantiles.items()
                    },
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


def run_pretrained_experiment(
    *,
    model: TimesFMModelSpec,
    data: pl.DataFrame,
    history: int = 168,
    horizon: int = 72,
    backtest_count: int = 1,
    time_col: str = "Tarih",
    target_col: str = "Debi",
    covariate_cols: Sequence[str] = (),
    peak_quantile: float = 0.99,
    progress: bool = True,
    artifacts: ArtifactConfig | None = ArtifactConfig(),
    forecaster_factory: Callable[..., TimesFMForecaster] | None = None,
) -> ExperimentResult[TimesFMForecaster]:
    """Run zero-shot TimesFM forecasts over the newest qualifying events."""

    if not isinstance(model, TimesFMModelSpec):
        raise TypeError("model must be created by PretrainedModelRegistry.create().")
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
    if covariates != model.required_covariates:
        raise ValueError(
            f"{model.name} requires covariate_cols="
            f"{model.required_covariates!r}, got {covariates!r}."
        )
    if history != model.default_history:
        raise ValueError(
            f"{model.name} requires history={model.default_history}, got {history}."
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
    discharge_threshold = float(data[target_col].quantile(peak_quantile))
    factory = forecaster_factory or TimesFMForecaster.from_spec
    feature_columns = (target_col, *covariates)
    fitted = factory(
        model,
        history=history,
        horizon=horizon,
        feature_columns=feature_columns,
    )

    def fit_predict(
        train_df: pl.DataFrame, forecast_df: pl.DataFrame
    ) -> tuple[TimesFMForecaster, TimesFMForecast, int]:
        history_values = np.asarray(
            train_df.tail(history).select(feature_columns).to_numpy(),
            dtype=np.float64,
        )
        future_covariates = (
            np.asarray(forecast_df.select(covariates).to_numpy(), dtype=np.float64)
            if covariates
            else None
        )
        return fitted, fitted.forecast(history_values, future_covariates), 0

    result = _execute_backtests(
        data=data,
        selected=selected,
        horizon=horizon,
        time_col=time_col,
        target_col=target_col,
        discharge_threshold=discharge_threshold,
        fit_predict=fit_predict,
        progress=progress,
        progress_description=f"Pretrained event backtests ({model.name})",
    )
    if artifact_store is None:
        return result
    run_artifacts = artifact_store.archive_run(
        result=result,
        data=data,
        family="pretrained",
        model_name=model.name,
        model_hyperparameters=asdict(model),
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
            "training_scope": "zero_shot",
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
) -> ExperimentResult[FittedTorchModel]:
    """Run direct-horizon Torch forecasts over the newest qualifying events."""

    if not isinstance(model, TorchModelSpec):
        raise TypeError("model must be created by TorchModelRegistry.create().")
    if not isinstance(training, TorchTrainingConfig):
        raise TypeError("training must be a TorchTrainingConfig.")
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

    def fit_predict(
        train_df: pl.DataFrame, forecast_df: pl.DataFrame
    ) -> tuple[FittedTorchModel, np.ndarray, int]:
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
        model_name=model.name,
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
            "training_scope": "station",
        },
    )
    return replace(result, artifacts=run_artifacts)
