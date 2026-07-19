import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import LinearRegression

from teus.experiments import (
    ArtifactConfig,
    ArtifactStore,
    FittedTorchModel,
    RunArtifacts,
    TorchTrainingConfig,
    run_ml_experiment,
    run_pretrained_experiment,
    run_torch_experiment,
)
from teus.experiments.artifacts import fingerprint_dataframe
from teus.experiments.torch_training import train_torch_model
from teus.forecasting import (
    PretrainedModelRegistry,
    TimesFMForecaster,
    TorchModelRegistry,
    make_direct_forecast_windows,
)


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


def test_artifact_config_defaults_and_run_artifact_metadata() -> None:
    config = ArtifactConfig()
    artifacts = RunArtifacts(
        run_id="20260717T120000000000Z-abcd1234",
        run_dir=Path("runs/example"),
        promoted_checkpoints=(Path("checkpoints/model"),),
        comparison_paths=(Path("checkpoints/comparison.png"),),
    )

    assert config.runs_dir == Path("runs")
    assert config.checkpoints_dir == Path("checkpoints")
    assert config.dataset_label is None
    assert artifacts.run_dir.name == "example"


def test_dataframe_fingerprint_is_deterministic_and_content_sensitive() -> None:
    frame = pl.DataFrame({"time": [1, 2], "target": [3.0, 4.0]})

    assert fingerprint_dataframe(frame) == fingerprint_dataframe(frame.clone())
    assert fingerprint_dataframe(frame) != fingerprint_dataframe(
        frame.with_columns(pl.col("target") + 1)
    )
    assert fingerprint_dataframe(frame) != fingerprint_dataframe(frame.reverse())


def test_artifact_store_prepares_writable_roots_and_safe_dataset_scope(
    tmp_path: Path,
) -> None:
    config = ArtifactConfig(
        runs_dir=tmp_path / "run output",
        checkpoints_dir=tmp_path / "best models",
        dataset_label="D08A084 / Upper River",
    )
    store = ArtifactStore(config)

    store.prepare()
    scope = store.dataset_scope("a" * 64)

    assert config.runs_dir.is_dir()
    assert config.checkpoints_dir.is_dir()
    assert scope == "D08A084-Upper-River-aaaaaaaaaaaa"
    assert not list(config.runs_dir.glob(".teus-write-test-*"))
    assert not list(config.checkpoints_dir.glob(".teus-write-test-*"))


def test_artifact_config_rejects_empty_or_unsafe_labels(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="dataset_label"):
        ArtifactConfig(
            runs_dir=tmp_path / "runs",
            checkpoints_dir=tmp_path / "checkpoints",
            dataset_label="   ",
        )


def test_sklearn_model_round_trips_through_artifact_store(tmp_path: Path) -> None:
    model = LinearRegression().fit([[0.0], [1.0], [2.0]], [1.0, 3.0, 5.0])
    store = ArtifactStore(
        ArtifactConfig(
            runs_dir=tmp_path / "runs",
            checkpoints_dir=tmp_path / "checkpoints",
        )
    )
    model_dir = tmp_path / "ml-model"

    manifest = store.write_model(model, model_dir)
    loaded = store.load_checkpoint(model_dir)

    assert manifest["family"] == "ml"
    assert manifest["model_name"] == "LinearRegression"
    np.testing.assert_allclose(loaded.predict([[3.0]]), model.predict([[3.0]]))


def test_pretrained_checkpoint_round_trips_as_a_lightweight_reference(
    tmp_path: Path,
) -> None:
    spec = PretrainedModelRegistry().create(
        "timesfm_2p5_200m",
        revision="release",
        cache_dir="/cache/timesfm",
        local_files_only=True,
    )
    model = TimesFMForecaster.from_spec(
        spec,
        history=168,
        horizon=72,
        feature_columns=("Debi",),
        backend_factory=lambda *_: pytest.fail("backend must remain lazy"),
    )
    store = ArtifactStore(
        ArtifactConfig(
            runs_dir=tmp_path / "runs",
            checkpoints_dir=tmp_path / "checkpoints",
        )
    )
    model_dir = tmp_path / "pretrained-model"

    manifest = store.write_model(model, model_dir)
    loaded = store.load_checkpoint(model_dir)

    assert {path.name for path in model_dir.iterdir()} == {"manifest.json"}
    assert manifest == {
        "format_version": 1,
        "family": "pretrained",
        "model_name": "timesfm_2p5_200m",
        "history": 168,
        "horizon": 72,
        "feature_columns": ["Debi"],
        "pretrained": {
            "name": "timesfm_2p5_200m",
            "model_id": "google/timesfm-2.5-200m-pytorch",
            "revision": "release",
            "cache_dir": "/cache/timesfm",
            "local_files_only": True,
            "torch_compile": False,
            "normalize_inputs": False,
            "infer_is_positive": True,
            "fix_quantile_crossing": True,
            "neural_context": 168,
            "xreg_mode": None,
            "xreg_ridge": 1e-3,
            "xreg_force_on_cpu": True,
            "rainfall_windows": (3, 6, 12, 24, 48),
        },
    }
    assert isinstance(loaded, TimesFMForecaster)
    assert loaded.spec == spec
    assert loaded.history == 168
    assert loaded.horizon == 72
    assert loaded.feature_columns == ("Debi",)
    assert loaded._backend is None


def test_pretrained_checkpoint_rejects_malformed_manifest(tmp_path: Path) -> None:
    model_dir = tmp_path / "broken-pretrained"
    model_dir.mkdir()
    (model_dir / "manifest.json").write_text(
        json.dumps(
            {
                "family": "pretrained",
                "model_name": "timesfm_2p5_200m",
                "history": 168,
                "horizon": 72,
                "feature_columns": ["Debi"],
            }
        )
    )

    with pytest.raises(ValueError, match="Malformed pretrained checkpoint"):
        ArtifactStore().load_checkpoint(model_dir)


def test_torch_model_round_trips_with_scaler_and_registry_metadata(
    tmp_path: Path,
) -> None:
    data = pl.DataFrame(
        {
            "Tarih": pl.datetime_range(
                start=pl.datetime(2024, 1, 1),
                end=pl.datetime(2024, 1, 1, 15),
                interval="1h",
                eager=True,
            ),
            "Debi": np.linspace(10.0, 20.0, 16),
            "Yagis": np.arange(16, dtype=float) % 4,
        }
    )
    windows = make_direct_forecast_windows(data, history=3, horizon=2)
    fitted = train_torch_model(
        spec=TorchModelRegistry().create("mlp", hidden_dim=4),
        windows=windows,
        training=TorchTrainingConfig(
            epochs=1,
            batch_size=4,
            validation_fraction=0.2,
            patience=1,
            seed=7,
            device="cpu",
            progress=False,
        ),
    )
    history_values = data.tail(3).select("Debi", "Yagis").to_numpy()
    history_times = data.tail(3)["Tarih"].to_numpy()
    future_times = np.array(
        [np.datetime64("2024-01-01T16:00"), np.datetime64("2024-01-01T17:00")]
    )
    future_covariates = np.array([[0.0], [1.0]])
    store = ArtifactStore(
        ArtifactConfig(
            runs_dir=tmp_path / "runs",
            checkpoints_dir=tmp_path / "checkpoints",
        )
    )
    model_dir = tmp_path / "torch-model"

    manifest = store.write_model(fitted, model_dir)
    loaded = store.load_checkpoint(model_dir)

    assert manifest["family"] == "torch"
    assert manifest["model_name"] == "mlp"
    assert manifest["preprocessing"]["feature_columns"] == ["Debi", "Yagis"]
    assert manifest["preprocessing"]["log1p_columns"] == ["Debi", "Yagis"]
    assert manifest["preprocessing"]["calendar_features"] is True
    assert manifest["preprocessing"]["calendar_columns"] == [
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
    ]
    assert len(manifest["training_history"]) == 1
    assert manifest["training_history"][0]["epoch"] == 1
    assert manifest["mixed_precision_used"] is False
    assert isinstance(loaded, FittedTorchModel)
    assert loaded.mixed_precision_used is False
    assert loaded.training_history == fitted.training_history
    np.testing.assert_allclose(
        loaded.forecast(
            history_values,
            future_covariates,
            history_times=history_times,
            future_times=future_times,
        ),
        fitted.forecast(
            history_values,
            future_covariates,
            history_times=history_times,
            future_times=future_times,
        ),
    )


def test_legacy_torch_manifest_loads_without_preprocessing_metadata(
    tmp_path: Path,
) -> None:
    data = pl.DataFrame(
        {
            "Tarih": pl.datetime_range(
                start=pl.datetime(2024, 1, 1),
                end=pl.datetime(2024, 1, 1, 15),
                interval="1h",
                eager=True,
            ),
            "Debi": np.linspace(10.0, 20.0, 16),
            "Yagis": np.arange(16, dtype=float) % 4,
        }
    )
    fitted = train_torch_model(
        spec=TorchModelRegistry().create("mlp", hidden_dim=4),
        windows=make_direct_forecast_windows(data, history=3, horizon=2),
        training=TorchTrainingConfig(
            epochs=1,
            batch_size=4,
            validation_fraction=0.2,
            patience=1,
            device="cpu",
            progress=False,
            log1p_target=False,
            log1p_covariate_cols=(),
            calendar_features=False,
        ),
    )
    model_dir = tmp_path / "legacy-torch"
    store = ArtifactStore(
        ArtifactConfig(
            runs_dir=tmp_path / "runs",
            checkpoints_dir=tmp_path / "checkpoints",
        )
    )
    store.write_model(fitted, model_dir)
    manifest_path = model_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("preprocessing")
    manifest_path.write_text(json.dumps(manifest))

    loaded = store.load_checkpoint(model_dir)
    history_values = data.tail(3).select("Debi", "Yagis").to_numpy()
    future_covariates = np.array([[0.0], [1.0]])

    np.testing.assert_allclose(
        loaded.forecast(history_values, future_covariates),
        fitted.forecast(history_values, future_covariates),
    )


def assert_complete_run_artifacts(
    result, *, family: str, model_name: str
) -> tuple[Path, dict[str, object]]:
    assert result.artifacts is not None
    run_dir = result.artifacts.run_dir
    manifest = json.loads((run_dir / "manifest.json").read_text())

    assert manifest["family"] == family
    assert manifest["model_name"] == model_name
    assert manifest["dataset"]["label"] == "D08A084"
    assert len(manifest["dataset"]["fingerprint"]) == 64
    assert manifest["history"] == 24
    assert manifest["horizon"] == 72
    assert manifest["input_contract"] == {
        "input_mode": "multivariate",
        "target_column": "Debi",
        "required_covariates": ["Yagis"],
        "feature_columns": ["Debi", "Yagis"],
    }
    assert manifest["events"][0]["mape"] is not None
    assert manifest["events"][0]["mape_count"] > 0
    assert manifest["events"][0]["discharge_threshold"] == pytest.approx(
        event_frame()["Debi"].quantile(0.98)
    )
    for table in ("events", "predictions", "metrics"):
        assert (run_dir / f"{table}.parquet").is_file()
        assert (run_dir / f"{table}.csv").is_file()
    assert (run_dir / "metrics.png").is_file()
    event_id = manifest["events"][0]["event_id"]
    assert (run_dir / "events" / event_id / "forecast.png").is_file()
    assert (run_dir / "models" / event_id / "manifest.json").is_file()
    if family == "torch":
        event_manifest = manifest["events"][0]
        assert (run_dir / event_manifest["training_history_parquet"]).is_file()
        assert (run_dir / event_manifest["training_history_csv"]).is_file()
        assert (run_dir / event_manifest["training_plot"]).is_file()
    assert len(result.artifacts.promoted_checkpoints) == 1
    checkpoint = result.artifacts.promoted_checkpoints[0]
    assert (checkpoint / "manifest.json").is_file()
    assert (checkpoint / "predictions.parquet").is_file()
    checkpoint_manifest = json.loads((checkpoint / "manifest.json").read_text())
    assert checkpoint_manifest["input_contract"] == manifest["input_contract"]
    run_model_manifest = json.loads(
        (run_dir / "models" / event_id / "manifest.json").read_text()
    )
    assert run_model_manifest["input_contract"] == manifest["input_contract"]
    assert {path.name for path in result.artifacts.comparison_paths} == {
        "comparison.png",
        "comparison.parquet",
        "comparison.json",
    }
    assert result.artifacts.report_path == run_dir / "report.html"
    assert result.artifacts.report_path.is_file()
    report = result.artifacts.report_path.read_text(encoding="utf-8")
    assert model_name in report
    assert "Thresholded MAPE" in report
    assert "Input mode" in report
    assert "multivariate" in report
    assert "Yagis" in report
    assert 'src="metrics.png"' in report
    assert f'src="events/{event_id}/forecast.png"' in report
    assert "Event predictions" in report
    if family == "torch":
        assert "Training history" in report
        assert f'src="events/{event_id}/training.png"' in report
    assert result.artifacts.checkpoint_dashboard_path == (
        result.artifacts.promoted_checkpoints[0].parents[3] / "index.html"
    )
    assert result.artifacts.checkpoint_dashboard_path.is_file()
    return run_dir, manifest


def test_ml_runner_archives_complete_successful_run(tmp_path: Path) -> None:
    config = ArtifactConfig(
        runs_dir=tmp_path / "runs",
        checkpoints_dir=tmp_path / "checkpoints",
        dataset_label="D08A084",
    )

    result = run_ml_experiment(
        model=LinearRegression(),
        data=event_frame(),
        history=24,
        horizon=72,
        backtest_count=1,
        peak_quantile=0.98,
        progress=False,
        artifacts=config,
    )

    run_dir, manifest = assert_complete_run_artifacts(
        result, family="ml", model_name="LinearRegression"
    )
    loaded = ArtifactStore(config).load_checkpoint(
        run_dir / "models" / manifest["events"][0]["event_id"]
    )
    assert isinstance(loaded, LinearRegression)


def test_torch_runner_archives_complete_successful_run(tmp_path: Path) -> None:
    config = ArtifactConfig(
        runs_dir=tmp_path / "runs",
        checkpoints_dir=tmp_path / "checkpoints",
        dataset_label="D08A084",
    )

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
        backtest_count=1,
        peak_quantile=0.98,
        artifacts=config,
    )

    run_dir, manifest = assert_complete_run_artifacts(
        result, family="torch", model_name="mlp"
    )
    loaded = ArtifactStore(config).load_checkpoint(
        run_dir / "models" / manifest["events"][0]["event_id"]
    )
    assert isinstance(loaded, FittedTorchModel)


def test_pretrained_runner_archives_quantiles_without_copying_weights(
    tmp_path: Path,
) -> None:
    config = ArtifactConfig(
        runs_dir=tmp_path / "runs",
        checkpoints_dir=tmp_path / "checkpoints",
        dataset_label="D08A084",
    )

    class Backend:
        def forecast(self, *, horizon: int, inputs: list[np.ndarray]):
            point = np.repeat(inputs[0][-1], horizon)[None, :]
            full = np.repeat(point[..., None], 10, axis=2)
            return point, full

    def factory(spec, *, history, horizon, feature_columns):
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
        backtest_count=1,
        peak_quantile=0.98,
        progress=False,
        artifacts=config,
        forecaster_factory=factory,
    )

    assert result.artifacts is not None
    run_dir = result.artifacts.run_dir
    manifest = json.loads((run_dir / "manifest.json").read_text())
    event_id = manifest["events"][0]["event_id"]
    model_dir = run_dir / "models" / event_id
    checkpoint = result.artifacts.promoted_checkpoints[0]
    assert manifest["family"] == "pretrained"
    assert manifest["model_name"] == "timesfm_2p5_200m"
    assert manifest["input_contract"] == {
        "input_mode": "univariate",
        "target_column": "Debi",
        "required_covariates": [],
        "feature_columns": ["Debi"],
    }
    assert {path.name for path in model_dir.iterdir()} == {"manifest.json"}
    assert not {
        path.suffix
        for root in (run_dir, checkpoint)
        for path in root.rglob("*")
        if path.is_file()
    } & {".pt", ".safetensors", ".joblib"}
    predictions = pl.read_parquet(run_dir / "predictions.parquet")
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
    } <= set(predictions.columns)
    report = (run_dir / "report.html").read_text()
    assert "timesfm_2p5_200m" in report
    assert "q10" in report
    assert "q90" in report
    assert "univariate" in report
    assert "Training history" not in report
    comparison = pl.read_parquet(checkpoint.parent / "comparison.parquet")
    assert set(comparison["family"]) == {"pretrained"}
    dashboard = (config.checkpoints_dir / "index.html").read_text()
    assert "timesfm_2p5_200m" in dashboard
    assert isinstance(
        ArtifactStore(config).load_checkpoint(checkpoint), TimesFMForecaster
    )


def test_pretrained_xreg_checkpoint_round_trip_preserves_input_contract(
    tmp_path: Path,
) -> None:
    config = ArtifactConfig(
        runs_dir=tmp_path / "runs",
        checkpoints_dir=tmp_path / "checkpoints",
    )
    spec = PretrainedModelRegistry().create("timesfm_2p5_200m_xreg")
    forecaster = TimesFMForecaster.from_spec(
        spec,
        history=2160,
        horizon=72,
        feature_columns=("Debi", "Yagis"),
    )
    checkpoint = tmp_path / "xreg-checkpoint"

    manifest = ArtifactStore(config).write_model(forecaster, checkpoint)
    loaded = ArtifactStore(config).load_checkpoint(checkpoint)

    assert manifest["model_name"] == "timesfm_2p5_200m_xreg"
    assert manifest["feature_columns"] == ["Debi", "Yagis"]
    assert isinstance(loaded, TimesFMForecaster)
    assert loaded.history == 2160
    assert loaded.feature_columns == ("Debi", "Yagis")
    assert loaded.spec.required_covariates == ("Yagis",)
    assert loaded.spec.neural_context == 168


def test_best_checkpoints_use_strict_rmse_and_merge_model_families(
    tmp_path: Path,
) -> None:
    config = ArtifactConfig(
        runs_dir=tmp_path / "runs",
        checkpoints_dir=tmp_path / "checkpoints",
        dataset_label="D08A084",
    )
    arguments = {
        "data": event_frame(),
        "history": 24,
        "horizon": 72,
        "backtest_count": 1,
        "peak_quantile": 0.98,
        "progress": False,
        "artifacts": config,
    }

    first_ml = run_ml_experiment(model=LinearRegression(), **arguments)
    first_checkpoint = first_ml.artifacts.promoted_checkpoints[0]
    first_manifest = json.loads((first_checkpoint / "manifest.json").read_text())

    tied_ml = run_ml_experiment(model=LinearRegression(), **arguments)

    assert tied_ml.artifacts is not None
    assert tied_ml.artifacts.promoted_checkpoints == ()
    retained_manifest = json.loads((first_checkpoint / "manifest.json").read_text())
    assert retained_manifest["run_id"] == first_manifest["run_id"]

    torch_result = run_torch_experiment(
        model=TorchModelRegistry().create("mlp", hidden_dim=4),
        training=TorchTrainingConfig(
            epochs=1,
            batch_size=32,
            validation_fraction=0.2,
            patience=1,
            device="cpu",
            progress=False,
        ),
        data=arguments["data"],
        history=arguments["history"],
        horizon=arguments["horizon"],
        backtest_count=arguments["backtest_count"],
        peak_quantile=arguments["peak_quantile"],
        artifacts=arguments["artifacts"],
    )

    assert torch_result.artifacts is not None
    comparison_path = next(
        path
        for path in torch_result.artifacts.comparison_paths
        if path.name == "comparison.parquet"
    )
    comparison = pl.read_parquet(comparison_path)
    assert set(comparison["family"]) == {"ml", "torch"}
    assert set(comparison["model_name"]) == {"LinearRegression", "mlp"}
    assert {"mape", "mape_count", "discharge_threshold"} <= set(comparison.columns)
    assert comparison_path.with_suffix(".png").is_file()
    comparison_manifest = json.loads(comparison_path.with_suffix(".json").read_text())
    assert {entry["family"] for entry in comparison_manifest["models"]} == {
        "ml",
        "torch",
    }
    dashboard_path = torch_result.artifacts.checkpoint_dashboard_path
    dashboard = dashboard_path.read_text(encoding="utf-8")
    assert "LinearRegression" in dashboard
    assert "mlp" in dashboard
    assert "Thresholded MAPE" in dashboard
    assert "checkpoint-filter" in dashboard
    assert "input-mode-filter" in dashboard
    assert "Required inputs" in dashboard
    assert "comparison.png" in dashboard
    assert len(list(config.checkpoints_dir.rglob("*.html"))) == 1

    store = ArtifactStore(config)
    best = store.list_best(dataset_label="D08A084")
    assert best.height == 2
    assert set(best["family"]) == {"ml", "torch"}
    assert best["mape"].is_not_null().all()
    assert best["mape_count"].min() > 0
    assert best["input_mode"].to_list() == ["multivariate", "multivariate"]
    assert best["required_covariates"].to_list() == [["Yagis"], ["Yagis"]]
    loaded = store.load_best(
        dataset_label="D08A084",
        family="ml",
        model_name="LinearRegression",
        event_id=first_manifest["event_id"],
        history=24,
        horizon=72,
    )
    assert isinstance(loaded, LinearRegression)


def test_checkpoint_promotion_prefers_thresholded_mape_then_rmse(
    tmp_path: Path,
) -> None:
    config = ArtifactConfig(
        runs_dir=tmp_path / "runs",
        checkpoints_dir=tmp_path / "checkpoints",
        dataset_label="D08A084",
    )
    result = run_ml_experiment(
        model=LinearRegression(),
        data=event_frame(),
        history=24,
        horizon=72,
        backtest_count=1,
        peak_quantile=0.98,
        progress=False,
        artifacts=config,
    )
    store = ArtifactStore(config)
    checkpoint = result.artifacts.promoted_checkpoints[0]
    checkpoint_manifest_path = checkpoint / "manifest.json"
    checkpoint_manifest = json.loads(checkpoint_manifest_path.read_text())
    checkpoint_manifest["event_mape"] = 20.0
    checkpoint_manifest["event_rmse"] = 10.0
    checkpoint_manifest["event_mape_count"] = 1
    checkpoint_manifest_path.write_text(json.dumps(checkpoint_manifest))

    run_manifest_path = result.artifacts.run_dir / "manifest.json"

    def promote(*, mape: float, rmse: float, count: int = 1):
        run_manifest = json.loads(run_manifest_path.read_text())
        run_manifest["events"][0]["mape"] = mape
        run_manifest["events"][0]["rmse"] = rmse
        run_manifest["events"][0]["mape_count"] = count
        run_manifest_path.write_text(json.dumps(run_manifest))
        return store.promote_run(result.artifacts)

    promoted, _ = promote(mape=15.0, rmse=20.0)
    assert promoted == (checkpoint,)

    promoted, _ = promote(mape=15.0, rmse=19.0)
    assert promoted == (checkpoint,)

    promoted, _ = promote(mape=16.0, rmse=1.0)
    assert promoted == ()

    promoted, _ = promote(mape=10.0, rmse=1.0, count=0)
    assert promoted == ()


def test_univariate_and_multivariate_champions_are_discoverable_separately(
    tmp_path: Path,
) -> None:
    config = ArtifactConfig(
        runs_dir=tmp_path / "runs",
        checkpoints_dir=tmp_path / "checkpoints",
        dataset_label="D08A084",
    )
    common = {
        "model": LinearRegression(),
        "data": event_frame(),
        "history": 24,
        "horizon": 72,
        "backtest_count": 1,
        "peak_quantile": 0.98,
        "progress": False,
        "artifacts": config,
    }

    univariate = run_ml_experiment(covariate_cols=(), **common)
    multivariate = run_ml_experiment(covariate_cols=("Yagis",), **common)

    assert (
        univariate.artifacts.promoted_checkpoints[0]
        != (multivariate.artifacts.promoted_checkpoints[0])
    )
    store = ArtifactStore(config)
    all_best = store.list_best(model_name="LinearRegression")
    assert set(all_best["input_mode"]) == {"univariate", "multivariate"}
    univariate_best = store.list_best(
        model_name="LinearRegression",
        input_mode="univariate",
        required_covariates=(),
    )
    rain_best = store.list_best(
        model_name="LinearRegression",
        input_mode="multivariate",
        required_covariates=("Yagis",),
    )
    assert univariate_best.height == 1
    assert univariate_best["feature_columns"].to_list() == [["Debi"]]
    assert rain_best.height == 1
    assert rain_best["feature_columns"].to_list() == [["Debi", "Yagis"]]
    loaded = store.load_best(
        dataset_label="D08A084",
        family="ml",
        model_name="LinearRegression",
        event_id=univariate_best[0, "event_id"],
        history=24,
        horizon=72,
        input_mode="univariate",
        required_covariates=(),
    )
    assert isinstance(loaded, LinearRegression)

    dashboard = multivariate.artifacts.checkpoint_dashboard_path.read_text(
        encoding="utf-8"
    )
    assert "univariate" in dashboard
    assert "multivariate" in dashboard
    assert "Yagis" in dashboard


def test_artifact_persistence_can_be_disabled() -> None:
    result = run_ml_experiment(
        model=LinearRegression(),
        data=event_frame(),
        history=24,
        horizon=72,
        backtest_count=1,
        peak_quantile=0.98,
        progress=False,
        artifacts=None,
    )

    assert result.artifacts is None


def test_run_artifacts_record_requested_and_actual_backtest_counts(
    tmp_path: Path,
) -> None:
    config = ArtifactConfig(
        runs_dir=tmp_path / "runs",
        checkpoints_dir=tmp_path / "checkpoints",
        dataset_label="D08A084",
    )

    result = run_ml_experiment(
        model=LinearRegression(),
        data=event_frame(),
        history=24,
        horizon=72,
        backtest_count=50,
        peak_quantile=0.98,
        progress=False,
        artifacts=config,
    )
    manifest = json.loads(
        (result.artifacts.run_dir / "manifest.json").read_text(encoding="utf-8")
    )
    report = result.artifacts.report_path.read_text(encoding="utf-8")

    assert result.events.height == 2
    assert manifest["run_parameters"]["requested_backtest_count"] == 50
    assert manifest["run_parameters"]["actual_backtest_count"] == 2
    assert "requested_backtest_count" in report
    assert "actual_backtest_count" in report


def test_zero_qualifying_events_create_no_artifact_directories(
    tmp_path: Path,
) -> None:
    config = ArtifactConfig(
        runs_dir=tmp_path / "runs",
        checkpoints_dir=tmp_path / "checkpoints",
        dataset_label="D08A084",
    )
    data = event_frame().with_columns(pl.lit(1.0).alias("Debi"))

    with pytest.raises(ValueError, match="No qualifying events"):
        run_ml_experiment(
            model=LinearRegression(),
            data=data,
            history=24,
            horizon=72,
            backtest_count=50,
            peak_quantile=0.98,
            progress=False,
            artifacts=config,
        )

    assert not config.runs_dir.exists()
    assert not config.checkpoints_dir.exists()


def test_checkpoint_dashboard_supports_empty_and_legacy_checkpoint_roots(
    tmp_path: Path,
) -> None:
    config = ArtifactConfig(
        runs_dir=tmp_path / "runs",
        checkpoints_dir=tmp_path / "checkpoints",
        dataset_label="D08A084",
    )
    store = ArtifactStore(config)

    empty_dashboard = store.refresh_checkpoint_dashboard()

    assert "No promoted checkpoints" in empty_dashboard.read_text(encoding="utf-8")
    assert not list(config.checkpoints_dir.glob(".index.html.tmp-*"))

    result = run_ml_experiment(
        model=LinearRegression(),
        data=event_frame(),
        history=24,
        horizon=72,
        backtest_count=1,
        peak_quantile=0.98,
        progress=False,
        artifacts=config,
    )
    checkpoint_manifest_path = (
        result.artifacts.promoted_checkpoints[0] / "manifest.json"
    )
    checkpoint_manifest = json.loads(checkpoint_manifest_path.read_text())
    checkpoint_manifest.pop("event_mape")
    checkpoint_manifest.pop("event_mape_count")
    checkpoint_manifest.pop("event_discharge_threshold")
    checkpoint_manifest.pop("input_contract")
    checkpoint_manifest_path.write_text(json.dumps(checkpoint_manifest))

    dashboard = store.refresh_checkpoint_dashboard().read_text(encoding="utf-8")

    assert "LinearRegression" in dashboard
    assert "N/A" in dashboard
    assert "multivariate" in dashboard
    assert "Yagis" in dashboard
    assert len(list(config.checkpoints_dir.rglob("*.html"))) == 1
    legacy_best = store.list_best(model_name="LinearRegression")
    assert legacy_best[0, "input_mode"] == "multivariate"
    assert legacy_best["required_covariates"].to_list() == [["Yagis"]]
