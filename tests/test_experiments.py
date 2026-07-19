import inspect
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import LinearRegression

import teus.experiments.runner as experiment_runner
import teus.experiments as experiments
import teus.forecasting as forecasting
from teus.detect_discharge_times import build_peak_date_ranges
from teus.experiments import (
    FittedTorchModel,
    TorchTrainingConfig,
    run_ml_experiment,
    run_pretrained_experiment,
    run_torch_experiment,
)
from teus.experiments.runner import _metric_row
from teus.forecasting import (
    PretrainedModelRegistry,
    TimesFMForecaster,
    TorchModelRegistry,
)


class RecordingProgress:
    instances: list["RecordingProgress"] = []

    def __init__(self, iterable, **kwargs) -> None:
        self.iterable = iterable
        self.kwargs = kwargs
        self.postfixes: list[dict[str, str]] = []
        self.instances.append(self)

    def __iter__(self):
        return iter(self.iterable)

    def set_postfix(self, **kwargs) -> None:
        self.postfixes.append(kwargs)


def event_frame() -> pl.DataFrame:
    rows = 24 * 18
    start = datetime(2024, 1, 1)
    target = np.ones(rows, dtype=float)
    target[10 * 24 + 12] = 100.0
    target[14 * 24 + 12] = 50.0
    return pl.DataFrame(
        {
            "Tarih": [start + timedelta(hours=index) for index in range(rows)],
            "Debi": target,
            "Yagis": np.arange(rows, dtype=float) % 7,
        }
    )


def overlapping_peak_frame() -> pl.DataFrame:
    rows = 24 * 14
    start = datetime(2024, 1, 1)
    target = np.ones(rows, dtype=float)
    target[120] = 100.0
    target[140] = 90.0
    target[240] = 80.0
    return pl.DataFrame(
        {
            "Tarih": [start + timedelta(hours=index) for index in range(rows)],
            "Debi": target,
            "Yagis": np.zeros(rows, dtype=float),
        }
    )


def xreg_event_frame() -> pl.DataFrame:
    rows = 24 * 120
    start = datetime(2024, 1, 1)
    target = np.ones(rows, dtype=float)
    target[108 * 24 + 12] = 100.0
    rainfall = np.zeros(rows, dtype=float)
    rainfall[108 * 24 : 108 * 24 + 24] = 5.0
    return pl.DataFrame(
        {
            "Tarih": [start + timedelta(hours=index) for index in range(rows)],
            "Debi": target,
            "Yagis": rainfall,
        }
    )


def test_metric_row_computes_mape_only_above_discharge_threshold() -> None:
    row = _metric_row(
        scope="event",
        backtest_id=1,
        actual=np.array([1.0, 10.0, 20.0]),
        predicted=np.array([2.0, 8.0, 25.0]),
        discharge_threshold=9.0,
    )

    assert row["mape"] == pytest.approx(22.5)
    assert row["mape_count"] == 2
    assert row["discharge_threshold"] == 9.0


def test_torch_experiment_public_surface_is_station_only() -> None:
    parameters = inspect.signature(run_torch_experiment).parameters

    assert "pooling" not in parameters
    assert "station_label" not in parameters
    assert not hasattr(experiments, "PoolingConfig")
    assert not hasattr(experiments, "train_pooled_torch_model")
    assert not hasattr(forecasting, "make_pooled_forecast_series")


def test_metric_row_rejects_scope_without_extreme_discharge() -> None:
    with pytest.raises(ValueError, match="above the discharge threshold"):
        _metric_row(
            scope="event",
            backtest_id=1,
            actual=np.array([1.0, 2.0]),
            predicted=np.array([1.5, 2.5]),
            discharge_threshold=3.0,
        )


def test_peak_ranges_select_latest_non_overlapping_centered_windows() -> None:
    data = overlapping_peak_frame()

    short = build_peak_date_ranges(
        data,
        range_hours=24,
        n_ranges=2,
        peak_quantile=0.95,
    )
    long = build_peak_date_ranges(
        data,
        range_hours=72,
        n_ranges=2,
        peak_quantile=0.95,
    )

    expected_peak_times = {
        datetime(2024, 1, 1) + timedelta(hours=140),
        datetime(2024, 1, 1) + timedelta(hours=240),
    }
    assert set(short["peak_time"]) == expected_peak_times
    assert set(long["peak_time"]) == expected_peak_times
    assert set(short["peak_value"]) == {90.0, 80.0}
    assert set(long["peak_value"]) == {90.0, 80.0}
    assert all(
        end - start == timedelta(hours=23)
        for start, end in short.select("range_start", "range_end").iter_rows()
    )
    assert all(
        end - start == timedelta(hours=71)
        for start, end in long.select("range_start", "range_end").iter_rows()
    )
    assert short.sort("range_start").equals(short)
    assert long.sort("range_start").equals(long)


def test_peak_ranges_reject_conflicting_range_units() -> None:
    with pytest.raises(ValueError, match="range_days or range_hours"):
        build_peak_date_ranges(
            event_frame(),
            range_days=1,
            range_hours=24,
        )


def test_run_experiment_selects_latest_event_not_largest() -> None:
    estimator = LinearRegression()
    result = run_ml_experiment(
        model=estimator,
        data=event_frame(),
        history=24,
        horizon=72,
        backtest_count=1,
        peak_quantile=0.98,
        artifacts=None,
    )

    assert result.events.height == 1
    assert result.events[0, "peak_value"] == 50.0
    assert result.events[0, "peak_time"] == datetime(2024, 1, 15, 12)
    assert result.predictions.height == 72
    assert result.predictions["step"].to_list() == list(range(1, 73))
    assert result.metrics["scope"].to_list() == ["event", "overall"]
    assert result.metrics.columns == [
        "scope",
        "backtest_id",
        "mae",
        "rmse",
        "r2",
        "mape",
        "mape_count",
        "discharge_threshold",
    ]
    threshold = float(event_frame()["Debi"].quantile(0.98))
    assert result.metrics["discharge_threshold"].to_list() == [threshold, threshold]
    qualifying = result.predictions.filter(pl.col("actual") > threshold)
    expected_mape = qualifying.select(
        ((pl.col("actual") - pl.col("predicted")).abs() / pl.col("actual")).mean() * 100
    ).item()
    assert result.metrics[0, "mape"] == pytest.approx(expected_mape)
    assert result.metrics[0, "mape_count"] == qualifying.height
    assert len(result.models) == 1
    assert hasattr(result.models[0], "coef_")
    assert not hasattr(estimator, "coef_")


def test_multiple_events_use_expanding_training_windows() -> None:
    result = run_ml_experiment(
        model=LinearRegression(),
        data=event_frame(),
        history=24,
        horizon=72,
        backtest_count=2,
        peak_quantile=0.98,
        artifacts=None,
        covariate_cols=(),
    )

    assert result.predictions.height == 144
    assert result.events["train_rows"].to_list() == [9 * 24, 13 * 24]
    assert result.events["train_samples"].to_list() == [8 * 24, 12 * 24]
    assert len(result.models) == 2
    assert result.metrics.height == 3


def test_pretrained_runner_uses_latest_event_dates_and_univariate_history() -> None:
    created: list[TimesFMForecaster] = []
    histories: list[np.ndarray] = []

    class Backend:
        def forecast(self, *, horizon: int, inputs: list[np.ndarray]):
            histories.append(inputs[0].copy())
            point = np.arange(horizon, dtype=np.float64)[None, :]
            full = np.repeat(point[..., None], 10, axis=2)
            return point, full

    def factory(spec, *, history, horizon, feature_columns):
        forecaster = TimesFMForecaster.from_spec(
            spec,
            history=history,
            horizon=horizon,
            feature_columns=feature_columns,
            backend_factory=lambda *_: Backend(),
        )
        created.append(forecaster)
        return forecaster

    data = event_frame()
    result = run_pretrained_experiment(
        model=PretrainedModelRegistry().create("timesfm_2p5_200m"),
        data=data,
        history=168,
        horizon=72,
        backtest_count=1,
        peak_quantile=0.98,
        progress=False,
        artifacts=None,
        forecaster_factory=factory,
    )

    assert len(created) == 1
    assert result.models == (created[0],)
    assert result.events[0, "peak_time"] == datetime(2024, 1, 15, 12)
    assert result.events[0, "train_samples"] == 0
    assert (
        result.predictions["Tarih"].to_list()
        == data.filter(
            pl.col("Tarih").is_between(
                result.events[0, "forecast_start"],
                result.events[0, "forecast_end"],
                closed="both",
            )
        )["Tarih"].to_list()
    )
    assert histories[0].shape == (168,)
    expected_history = (
        data.filter(pl.col("Tarih") < result.events[0, "forecast_start"])
        .tail(168)["Debi"]
        .to_numpy()
    )
    np.testing.assert_array_equal(histories[0], expected_history)
    assert result.predictions["predicted"].to_list() == list(np.arange(72, dtype=float))
    assert {
        "q10",
        "q20",
        "q30",
        "q40",
        "q50",
        "q60",
        "q70",
        "q80",
        "q90",
    } <= set(result.predictions.columns)


def test_pretrained_runner_reuses_one_loaded_forecaster_across_events() -> None:
    factory_calls = 0
    backend_calls = 0

    class Backend:
        def forecast(self, *, horizon: int, inputs: list[np.ndarray]):
            nonlocal backend_calls
            backend_calls += 1
            point = np.ones((1, horizon))
            return point, np.repeat(point[..., None], 10, axis=2)

    def factory(spec, *, history, horizon, feature_columns):
        nonlocal factory_calls
        factory_calls += 1
        return TimesFMForecaster.from_spec(
            spec,
            history=history,
            horizon=horizon,
            feature_columns=feature_columns,
            backend_factory=lambda *_: Backend(),
        )

    result = run_pretrained_experiment(
        model=PretrainedModelRegistry().create("timesfm_2p5_200m"),
        data=event_frame(),
        history=168,
        horizon=72,
        backtest_count=2,
        peak_quantile=0.98,
        progress=False,
        artifacts=None,
        forecaster_factory=factory,
    )

    assert factory_calls == 1
    assert backend_calls == 2
    assert len(result.models) == 2
    assert result.models[0] is result.models[1]


def test_pretrained_runner_rejects_covariates() -> None:
    with pytest.raises(ValueError, match="requires covariate_cols"):
        run_pretrained_experiment(
            model=PretrainedModelRegistry().create("timesfm_2p5_200m"),
            data=event_frame(),
            history=168,
            horizon=72,
            covariate_cols=("Yagis",),
            artifacts=None,
        )


def test_pretrained_xreg_runner_forwards_history_and_future_rainfall() -> None:
    calls: list[tuple[np.ndarray, np.ndarray | None]] = []

    class Backend:
        def forecast_with_covariates(self, **kwargs):
            point = np.ones(72, dtype=np.float64)
            full = np.repeat(point[:, None], 10, axis=1)
            return [point], [full]

    def factory(spec, *, history, horizon, feature_columns):
        forecaster = TimesFMForecaster.from_spec(
            spec,
            history=history,
            horizon=horizon,
            feature_columns=feature_columns,
            backend_factory=lambda *_: Backend(),
        )
        original_forecast = forecaster.forecast

        def record(history_values, future_covariates=None):
            calls.append((history_values.copy(), future_covariates.copy()))
            return original_forecast(history_values, future_covariates)

        forecaster.forecast = record
        return forecaster

    result = run_pretrained_experiment(
        model=PretrainedModelRegistry().create("timesfm_2p5_200m_xreg"),
        data=xreg_event_frame(),
        history=2160,
        horizon=72,
        backtest_count=1,
        peak_quantile=0.99,
        covariate_cols=("Yagis",),
        progress=False,
        artifacts=None,
        forecaster_factory=factory,
    )

    assert len(calls) == 1
    assert calls[0][0].shape == (2160, 2)
    assert calls[0][1].shape == (72, 1)
    assert result.predictions.height == 72
    assert {"q10", "q50", "q90"} <= set(result.predictions.columns)


def test_pretrained_xreg_runner_requires_rainfall_contract() -> None:
    with pytest.raises(ValueError, match="requires covariate_cols"):
        run_pretrained_experiment(
            model=PretrainedModelRegistry().create("timesfm_2p5_200m_xreg"),
            data=xreg_event_frame(),
            history=2160,
            horizon=72,
            covariate_cols=(),
            artifacts=None,
        )

    with pytest.raises(ValueError, match="requires history=2160"):
        run_pretrained_experiment(
            model=PretrainedModelRegistry().create("timesfm_2p5_200m_xreg"),
            data=xreg_event_frame(),
            history=168,
            horizon=72,
            covariate_cols=("Yagis",),
            artifacts=None,
        )


def test_experiment_runners_accept_only_72_hour_horizon() -> None:
    with pytest.raises(ValueError, match="horizon must be exactly 72 hours"):
        run_ml_experiment(
            model=LinearRegression(),
            data=event_frame(),
            history=24,
            horizon=24,
            artifacts=None,
        )
    with pytest.raises(ValueError, match="horizon must be exactly 72 hours"):
        run_torch_experiment(
            model=TorchModelRegistry().create("mlp", hidden_dim=4),
            training=TorchTrainingConfig(
                epochs=1,
                device="cpu",
                progress=False,
            ),
            data=event_frame(),
            history=24,
            horizon=24,
            artifacts=None,
        )


def test_backtest_count_caps_at_all_qualifying_events() -> None:
    result = run_ml_experiment(
        model=LinearRegression(),
        data=event_frame(),
        history=24,
        horizon=72,
        backtest_count=50,
        peak_quantile=0.98,
        covariate_cols=(),
        artifacts=None,
    )

    assert result.events.height == 2
    assert result.events["peak_value"].to_list() == [100.0, 50.0]
    assert result.predictions.height == 2 * 72
    assert len(result.models) == 2
    assert result.metrics.height == 3


def test_runner_rejects_data_without_any_qualifying_event() -> None:
    data = event_frame().with_columns(pl.lit(1.0).alias("Debi"))

    with pytest.raises(ValueError, match="No qualifying events"):
        run_ml_experiment(
            model=LinearRegression(),
            data=data,
            history=24,
            horizon=72,
            backtest_count=50,
            peak_quantile=0.98,
            artifacts=None,
        )


def test_run_experiment_rejects_non_polars_data() -> None:
    with pytest.raises(TypeError, match="Polars DataFrame"):
        run_ml_experiment(model=LinearRegression(), data="river", artifacts=None)


@pytest.mark.parametrize("enabled", [True, False])
def test_ml_runner_reports_event_progress_when_enabled(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    RecordingProgress.instances.clear()
    monkeypatch.setattr(experiment_runner, "tqdm", RecordingProgress, raising=False)

    run_ml_experiment(
        model=LinearRegression(),
        data=event_frame(),
        history=24,
        horizon=72,
        backtest_count=1,
        peak_quantile=0.98,
        progress=enabled,
        artifacts=None,
    )

    event_progress = RecordingProgress.instances[0]
    assert event_progress.kwargs == {
        "desc": "ML event backtests",
        "unit": "event",
        "disable": not enabled,
    }


@pytest.mark.parametrize(
    "model_name",
    ("attention_seq2seq", "gru", "lstm", "mlp", "seq2seq"),
)
def test_torch_models_use_the_shared_event_result_pipeline(model_name: str) -> None:
    registry = TorchModelRegistry()
    overrides = {"hidden_dim": 4}
    if model_name != "mlp":
        overrides["num_layers"] = 1
    spec = registry.create(model_name, **overrides)
    training = TorchTrainingConfig(
        epochs=1,
        learning_rate=0.01,
        batch_size=32,
        validation_fraction=0.2,
        patience=1,
        seed=11,
        device="cpu",
        progress=False,
    )
    data = event_frame()

    result = run_torch_experiment(
        model=spec,
        training=training,
        data=data,
        history=24,
        horizon=72,
        backtest_count=1,
        peak_quantile=0.98,
        artifacts=None,
    )

    assert result.events.height == 1
    assert result.events[0, "peak_value"] == 50.0
    assert result.events[0, "train_samples"] == 217
    assert result.predictions.columns == [
        "backtest_id",
        "peak_time",
        "Tarih",
        "step",
        "actual",
        "predicted",
    ]
    assert result.predictions.height == 72
    assert result.metrics["scope"].to_list() == ["event", "overall"]
    assert np.isfinite(result.predictions["predicted"].to_numpy()).all()
    assert np.isfinite(result.metrics.select("mae", "rmse", "r2").to_numpy()).all()
    assert len(result.models) == 1
    assert isinstance(result.models[0], FittedTorchModel)
    assert result.models[0].spec.name == model_name
    assert data.equals(event_frame())


def test_torch_runner_supports_target_only_data() -> None:
    result = run_torch_experiment(
        model=TorchModelRegistry().create("mlp", hidden_dim=4),
        training=TorchTrainingConfig(
            epochs=1,
            batch_size=32,
            validation_fraction=0.2,
            patience=1,
            device="cpu",
            progress=False,
        ),
        data=event_frame(),
        history=24,
        horizon=72,
        backtest_count=50,
        peak_quantile=0.98,
        covariate_cols=(),
        artifacts=None,
    )

    assert result.events.height == 2
    assert result.predictions.height == 144
    assert np.isfinite(result.predictions["predicted"].to_numpy()).all()


@pytest.mark.parametrize("enabled", [True, False])
def test_torch_runner_reports_model_named_event_progress(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    RecordingProgress.instances.clear()
    monkeypatch.setattr(experiment_runner, "tqdm", RecordingProgress, raising=False)

    run_torch_experiment(
        model=TorchModelRegistry().create("mlp", hidden_dim=4),
        training=TorchTrainingConfig(
            epochs=1,
            batch_size=32,
            validation_fraction=0.2,
            patience=1,
            device="cpu",
            progress=enabled,
        ),
        data=event_frame(),
        history=24,
        horizon=72,
        backtest_count=1,
        peak_quantile=0.98,
        artifacts=None,
    )

    event_progress = RecordingProgress.instances[0]
    assert event_progress.kwargs == {
        "desc": "Torch event backtests (mlp)",
        "unit": "event",
        "disable": not enabled,
    }
