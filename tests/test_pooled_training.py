import json
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
import torch

from teus.experiments import (
    ArtifactConfig,
    ArtifactStore,
    FittedTorchModel,
    PoolingConfig,
    TorchTrainingConfig,
    run_torch_experiment,
    train_pooled_torch_model,
)
from teus.experiments.torch_preprocessing import (
    fit_preprocessing,
    fit_series_preprocessing,
    transform_series,
    transform_windows,
)
from teus.experiments.torch_training import (
    PooledWindowDataset,
    _balanced_pooled_splits,
    split_direct_windows,
    weighted_mse,
)
from teus.forecasting import (
    TorchModelRegistry,
    make_direct_forecast_windows,
    make_pooled_forecast_series,
)


def station_frame(rows: int, *, scale: float = 1.0, offset_hours: int = 0) -> pl.DataFrame:
    start = datetime(2024, 1, 1) + timedelta(hours=offset_hours)
    values = (10.0 + 5.0 * np.sin(np.arange(rows) / 5.0)) * scale
    return pl.DataFrame(
        {
            "Tarih": [start + timedelta(hours=index) for index in range(rows)],
            "Debi": values,
            "Yagis": np.arange(rows, dtype=float) % 4,
        }
    )


def tiny_training(**overrides) -> TorchTrainingConfig:
    settings = {
        "epochs": 2,
        "learning_rate": 0.01,
        "batch_size": 16,
        "validation_fraction": 0.2,
        "patience": 2,
        "seed": 7,
        "device": "cpu",
        "progress": False,
    }
    settings.update(overrides)
    return TorchTrainingConfig(**settings)


def test_pooled_series_respects_cutoff_order_and_skips_short_stations() -> None:
    cutoff = datetime(2024, 1, 1) + timedelta(hours=40)
    frames = {
        "B": station_frame(80),
        "A": station_frame(60),
        "C": station_frame(4),
    }
    with pytest.warns(UserWarning, match="Skipping station 'C'"):
        pooled = make_pooled_forecast_series(
            frames, 3, 2, cutoff=cutoff, validate=True
        )

    assert pooled.stations == ("A", "B")
    for station in pooled.stations:
        times = pooled.series[station].times
        assert times.astype("datetime64[us]").max() < np.datetime64(cutoff)
        assert pooled.series[station].values.shape[0] == 40


def test_pooled_series_rejects_universally_short_history() -> None:
    with pytest.raises(ValueError, match="No station has enough rows"):
        with pytest.warns(UserWarning):
            make_pooled_forecast_series(
                {"A": station_frame(4)},
                3,
                2,
                cutoff=datetime(2025, 1, 1),
            )


def test_series_preprocessing_matches_window_preprocessing() -> None:
    history, horizon = 3, 2
    frame = station_frame(30)
    windows = make_direct_forecast_windows(frame, history, horizon)
    train_indices, _ = split_direct_windows(
        sample_count=windows.targets.shape[0],
        horizon=horizon,
        validation_fraction=0.2,
    )
    window_state = fit_preprocessing(
        windows,
        train_indices=train_indices,
        log1p_columns=("Debi", "Yagis"),
        calendar_features=True,
    )
    values = np.asarray(frame.select("Debi", "Yagis").to_numpy(), dtype=np.float64)
    times = frame["Tarih"].to_numpy()
    series_state = fit_series_preprocessing(
        values,
        times,
        row_count=history + train_indices.size,
        feature_columns=("Debi", "Yagis"),
        log1p_columns=("Debi", "Yagis"),
        calendar_features=True,
    )

    np.testing.assert_allclose(series_state.means, window_state.means)
    np.testing.assert_allclose(series_state.scales, window_state.scales)


def test_pooled_dataset_items_match_materialized_windows() -> None:
    history, horizon = 3, 2
    frame = station_frame(30)
    windows = make_direct_forecast_windows(frame, history, horizon)
    train_indices, _ = split_direct_windows(
        sample_count=windows.targets.shape[0],
        horizon=horizon,
        validation_fraction=0.2,
    )
    state = fit_preprocessing(
        windows,
        train_indices=train_indices,
        log1p_columns=("Debi",),
        calendar_features=True,
    )
    histories, covariates, targets = transform_windows(windows, state)

    values = np.asarray(frame.select("Debi", "Yagis").to_numpy(), dtype=np.float64)
    times = frame["Tarih"].to_numpy()
    series = transform_series(values, times, state).astype(np.float32)
    onehot = np.ones((series.shape[0], 1), dtype=np.float32)
    dataset = PooledWindowDataset(
        series=(torch.as_tensor(np.concatenate((series, onehot), axis=1)),),
        raw_targets=(torch.as_tensor(values[:, 0], dtype=torch.float32),),
        thresholds=(torch.as_tensor(12.5),),
        entries=np.column_stack(
            (
                np.zeros(windows.targets.shape[0], dtype=np.int64),
                np.arange(windows.targets.shape[0], dtype=np.int64),
            )
        ),
        history=history,
        horizon=horizon,
    )

    assert len(dataset) == windows.targets.shape[0]
    for index in (0, 5, len(dataset) - 1):
        item_history, item_covariates, item_targets, item_raw, threshold = dataset[
            index
        ]
        torch.testing.assert_close(
            item_history[:, :-1], histories[index], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(item_history[:, -1], torch.ones(history))
        torch.testing.assert_close(
            item_covariates[:, :-1], covariates[index], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(item_targets, targets[index], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            item_raw,
            torch.as_tensor(windows.targets[index], dtype=torch.float32),
        )
        assert float(threshold) == 12.5


def test_weighted_mse_accepts_per_sample_thresholds() -> None:
    target = torch.zeros(2, 3)
    raw = torch.tensor([[1.0, 5.0, 1.0], [1.0, 5.0, 1.0]])
    output_error = torch.ones(2, 3)

    loss = weighted_mse(
        output_error,
        target,
        raw_targets=raw,
        peak_threshold=torch.tensor([2.0, 100.0]),
        peak_weight=10.0,
    )
    # Sample one has a single element above its threshold (weight 10); sample
    # two never crosses its threshold, so five weights stay at one.
    assert float(loss) == pytest.approx((10.0 + 5.0) / 6.0)
    scalar_loss = weighted_mse(
        output_error,
        target,
        raw_targets=raw,
        peak_threshold=2.0,
        peak_weight=10.0,
    )
    assert float(scalar_loss) == pytest.approx((20.0 + 4.0) / 6.0)


def test_pooled_split_balances_each_station_on_its_most_recent_windows() -> None:
    selected = _balanced_pooled_splits(
        {
            "short": (np.arange(10), np.arange(10, 14)),
            "long": (np.arange(20), np.arange(20, 26)),
        },
        train_stride=2,
        max_windows_per_station=None,
    )

    np.testing.assert_array_equal(selected["short"][0], [0, 2, 4, 6, 8])
    np.testing.assert_array_equal(selected["long"][0], [10, 12, 14, 16, 18])
    np.testing.assert_array_equal(selected["short"][1], [10, 12])
    np.testing.assert_array_equal(selected["long"][1], [22, 24])


def test_pooled_training_uses_station_specific_scaling() -> None:
    history, horizon = 5, 3
    frames = {
        "A": station_frame(90),
        "B": station_frame(90, scale=100.0),
        "S": station_frame(history + horizon),
    }
    cutoff = datetime(2024, 1, 1) + timedelta(hours=90)
    with pytest.warns(UserWarning, match="Skipping station 'S'"):
        pooled = make_pooled_forecast_series(frames, history, horizon, cutoff=cutoff)
        spec = TorchModelRegistry().create("mlp", hidden_dim=4)
        fitted = train_pooled_torch_model(
            spec=spec,
            pooled=pooled,
            training=tiny_training(),
            target_station="A",
            train_stride=2,
        )

    assert fitted.pooled is not None
    assert fitted.pooled.stations == ("A", "B")
    assert fitted.pooled.target_station == "A"
    assert len(set(fitted.pooled.training_windows.values())) == 1
    assert len(set(fitted.pooled.validation_windows.values())) == 1
    assert fitted.pooled.training_sample_count == sum(
        fitted.pooled.training_windows.values()
    )
    state_a = fitted.pooled.states["A"]
    state_b = fitted.pooled.states["B"]
    assert not np.array_equal(state_a.means, state_b.means)
    np.testing.assert_array_equal(fitted.preprocessing.means, state_a.means)

    feature_count = state_a.model_feature_count + 2
    covariate_count = state_a.model_feature_count - 1 + 2
    assert fitted.module.net[0].in_features == (
        history * feature_count + horizon * covariate_count
    )

    tail = frames["A"].tail(history)
    future = frames["A"].head(horizon)
    predicted = fitted.forecast(
        np.asarray(tail.select("Debi", "Yagis").to_numpy(), dtype=np.float64),
        np.asarray(future.select("Yagis").to_numpy(), dtype=np.float64),
        history_times=tail["Tarih"].to_numpy(),
        future_times=future["Tarih"].to_numpy(),
    )
    assert predicted.shape == (horizon,)
    assert np.isfinite(predicted).all()
    # Inverting with station B's scaler would land near B's 100x magnitude.
    assert predicted.max() < 10 * frames["A"]["Debi"].max()


def test_pooled_checkpoint_round_trip(tmp_path) -> None:
    history, horizon = 5, 3
    frames = {"A": station_frame(90), "B": station_frame(90, scale=100.0)}
    pooled = make_pooled_forecast_series(
        frames, history, horizon, cutoff=datetime(2024, 1, 1) + timedelta(hours=90)
    )
    spec = TorchModelRegistry().create("mlp", hidden_dim=4)
    fitted = train_pooled_torch_model(
        spec=spec,
        pooled=pooled,
        training=tiny_training(),
        target_station="B",
    )
    store = ArtifactStore(
        ArtifactConfig(
            runs_dir=tmp_path / "runs",
            checkpoints_dir=tmp_path / "checkpoints",
            dataset_label="B",
        )
    )
    manifest = store.write_model(fitted, tmp_path / "model")
    assert manifest["pooled"]["stations"] == ["A", "B"]
    assert manifest["pooled"]["target_station"] == "B"
    assert manifest["pooled"]["training_windows"] == fitted.pooled.training_windows
    assert manifest["pooled"]["validation_windows"] == fitted.pooled.validation_windows

    loaded = store.load_checkpoint(tmp_path / "model")
    assert isinstance(loaded, FittedTorchModel)
    assert loaded.pooled is not None
    assert loaded.pooled.stations == ("A", "B")
    assert loaded.pooled.training_windows == fitted.pooled.training_windows
    assert loaded.pooled.validation_windows == fitted.pooled.validation_windows
    np.testing.assert_allclose(
        loaded.pooled.states["A"].means, fitted.pooled.states["A"].means
    )

    tail = frames["B"].tail(history)
    future = frames["B"].head(horizon)
    arguments = (
        np.asarray(tail.select("Debi", "Yagis").to_numpy(), dtype=np.float64),
        np.asarray(future.select("Yagis").to_numpy(), dtype=np.float64),
    )
    times = {
        "history_times": tail["Tarih"].to_numpy(),
        "future_times": future["Tarih"].to_numpy(),
    }
    np.testing.assert_allclose(
        loaded.forecast(*arguments, **times),
        fitted.forecast(*arguments, **times),
        rtol=1e-6,
    )


def event_frame(*, scale: float = 1.0) -> pl.DataFrame:
    rows = 24 * 18
    start = datetime(2024, 1, 1)
    target = np.ones(rows, dtype=float) * scale
    target[10 * 24 + 12] = 100.0 * scale
    return pl.DataFrame(
        {
            "Tarih": [start + timedelta(hours=index) for index in range(rows)],
            "Debi": target,
            "Yagis": np.arange(rows, dtype=float) % 7,
        }
    )


def test_run_torch_experiment_pooled_pipeline(tmp_path) -> None:
    frames = {"A": event_frame(), "B": event_frame(scale=50.0)}
    spec = TorchModelRegistry().create("mlp", hidden_dim=4)
    result = run_torch_experiment(
        model=spec,
        training=tiny_training(epochs=1, batch_size=32),
        data=frames["A"],
        history=24,
        horizon=72,
        backtest_count=1,
        peak_quantile=0.98,
        artifacts=ArtifactConfig(
            runs_dir=tmp_path / "runs",
            checkpoints_dir=tmp_path / "checkpoints",
            dataset_label="A",
        ),
        pooling=PoolingConfig(frames=frames, train_stride=2),
        station_label="A",
    )

    assert result.events.height == 1
    fitted = result.models[0]
    assert fitted.pooled is not None
    assert fitted.pooled.stations == ("A", "B")
    # Both stations contribute the same number of stride-selected windows.
    assert fitted.pooled.training_windows["A"] == fitted.pooled.training_windows["B"]

    manifest = json.loads(
        (result.artifacts.run_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["model_name"] == "mlp_pool"
    run_parameters = manifest["run_parameters"]
    assert run_parameters["pooled_stations"] == ["A", "B"]
    assert run_parameters["pooled_train_stride"] == 2
    assert run_parameters["target_station"] == "A"
    assert run_parameters["training_scope"] == "pooled"
    assert result.events[0, "train_samples"] == fitted.pooled.training_sample_count

    event_model_manifest = json.loads(
        (
            result.artifacts.run_dir
            / manifest["events"][0]["model_path"]
            / "manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert event_model_manifest["model_name"] == "mlp_pool"
    checkpoint_manifest = json.loads(
        (
            result.artifacts.promoted_checkpoints[0] / "manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert checkpoint_manifest["model_name"] == "mlp_pool"
    loaded = ArtifactStore().load_checkpoint(
        result.artifacts.promoted_checkpoints[0]
    )
    assert loaded.pooled is not None
    assert loaded.pooled.training_windows == fitted.pooled.training_windows


def test_run_torch_experiment_pooled_requires_matching_station() -> None:
    frames = {"A": event_frame()}
    spec = TorchModelRegistry().create("mlp", hidden_dim=4)
    with pytest.raises(ValueError, match="station_label"):
        run_torch_experiment(
            model=spec,
            training=tiny_training(),
            data=frames["A"],
            history=24,
            horizon=72,
            backtest_count=1,
            peak_quantile=0.98,
            artifacts=None,
            pooling=PoolingConfig(frames=frames),
            station_label="missing",
        )
