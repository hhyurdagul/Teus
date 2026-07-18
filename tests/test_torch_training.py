from datetime import datetime, timedelta
from importlib.util import find_spec

import numpy as np
import polars as pl
import pytest
import torch
from torch import nn

import teus.experiments.torch_training as torch_training
import teus.experiments.torch_preprocessing as torch_preprocessing
from teus.experiments import FittedTorchModel, TorchTrainingConfig
from teus.experiments.torch_training import (
    StandardizationStats,
    _cuda_training_options,
    split_direct_windows,
    train_torch_model,
)
from teus.forecasting import TorchModelRegistry, make_direct_forecast_windows


class RecordingProgress:
    instances: list["RecordingProgress"] = []

    def __init__(self, iterable, **kwargs) -> None:
        self.iterable = iterable
        self.kwargs = kwargs
        self.postfixes: list[dict[str, str]] = []
        self.messages: list[str] = []
        self.instances.append(self)

    def __iter__(self):
        return iter(self.iterable)

    def set_postfix(self, **kwargs) -> None:
        self.postfixes.append(kwargs)

    def write(self, message: str) -> None:
        self.messages.append(message)


def training_frame(rows: int = 16) -> pl.DataFrame:
    start = datetime(2024, 1, 1)
    return pl.DataFrame(
        {
            "Tarih": [start + timedelta(hours=index) for index in range(rows)],
            "Debi": np.linspace(10.0, 20.0, rows),
            "Yagis": np.arange(rows, dtype=float) % 4,
        }
    )


def test_torch_preprocessing_module_is_available() -> None:
    assert find_spec("teus.experiments.torch_preprocessing") is not None


def test_torch_preprocessing_log_calendar_and_inverse_round_trip() -> None:
    windows = make_direct_forecast_windows(training_frame(), history=3, horizon=2)
    state = torch_preprocessing.fit_preprocessing(
        windows,
        train_indices=np.arange(6),
        log1p_columns=("Debi", "Yagis"),
        calendar_features=True,
    )

    histories, covariates, targets = torch_preprocessing.transform_windows(
        windows, state
    )

    assert state.feature_columns == ("Debi", "Yagis")
    assert state.log1p_columns == ("Debi", "Yagis")
    assert state.model_feature_count == 6
    assert histories.shape == (12, 3, 6)
    assert covariates.shape == (12, 2, 5)
    np.testing.assert_allclose(
        torch_preprocessing.inverse_target(targets.numpy(), state),
        windows.targets,
    )
    assert torch.isfinite(histories).all()
    assert torch.isfinite(covariates).all()


def test_torch_preprocessing_statistics_exclude_validation_only_extreme() -> None:
    data = training_frame(rows=20).with_columns(
        pl.when(pl.int_range(pl.len()) == 19)
        .then(1_000_000_000.0)
        .otherwise(pl.col("Debi"))
        .alias("Debi")
    )
    windows = make_direct_forecast_windows(data, history=3, horizon=2)

    state = torch_preprocessing.fit_preprocessing(
        windows,
        train_indices=np.arange(5),
        log1p_columns=("Debi",),
        calendar_features=False,
    )

    assert state.means[0] < np.log1p(100.0)


def test_torch_preprocessing_rejects_invalid_log_values() -> None:
    data = training_frame().with_columns(
        pl.when(pl.int_range(pl.len()) == 2)
        .then(-2.0)
        .otherwise(pl.col("Yagis"))
        .alias("Yagis")
    )
    windows = make_direct_forecast_windows(data, history=3, horizon=2)

    with pytest.raises(ValueError, match="greater than -1"):
        torch_preprocessing.fit_preprocessing(
            windows,
            train_indices=np.arange(6),
            log1p_columns=("Yagis",),
            calendar_features=False,
        )


def test_calendar_features_are_cyclical_and_deterministic() -> None:
    times = np.array(
        [
            np.datetime64("2024-01-01T00:00"),
            np.datetime64("2024-07-01T12:00"),
        ]
    )

    first = torch_preprocessing.make_calendar_features(times)
    second = torch_preprocessing.make_calendar_features(times)

    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(first[0], [0.0, 1.0, 0.0, 1.0], atol=1e-7)
    np.testing.assert_allclose(first[1], [0.0, -1.0, 0.0, -1.0], atol=1e-7)


def test_split_direct_windows_purges_overlapping_target_ranges() -> None:
    train_indices, validation_indices = split_direct_windows(
        sample_count=10, horizon=3, validation_fraction=0.2
    )

    np.testing.assert_array_equal(train_indices, np.arange(6))
    np.testing.assert_array_equal(validation_indices, [8, 9])


def test_training_config_rejects_invalid_values() -> None:
    defaults = TorchTrainingConfig()
    assert defaults.progress is True
    assert defaults.epochs == 300
    assert defaults.learning_rate == 0.001
    assert defaults.batch_size == 128
    assert defaults.teacher_forcing_ratio == 0.4
    assert defaults.final_teacher_forcing_ratio == 0.05
    assert defaults.peak_loss_quantile == 0.99
    assert defaults.peak_loss_weight == 10.0
    assert defaults.scheduler_patience == 2
    assert defaults.scheduler_factor == 0.5
    assert defaults.log1p_target is True
    assert defaults.log1p_covariate_cols == ("Yagis",)
    assert defaults.calendar_features is True
    assert defaults.mixed_precision is True
    with pytest.raises(ValueError, match="epochs must be at least 1"):
        TorchTrainingConfig(epochs=0)
    with pytest.raises(ValueError, match="validation_fraction"):
        TorchTrainingConfig(validation_fraction=1.0)
    with pytest.raises(ValueError, match="teacher_forcing_ratio"):
        TorchTrainingConfig(teacher_forcing_ratio=-0.1)
    with pytest.raises(ValueError, match="device"):
        TorchTrainingConfig(device="tpu")
    with pytest.raises(ValueError, match="peak_loss_quantile"):
        TorchTrainingConfig(peak_loss_quantile=1.0)
    with pytest.raises(ValueError, match="peak_loss_weight"):
        TorchTrainingConfig(peak_loss_weight=0.5)
    with pytest.raises(ValueError, match="final_teacher_forcing_ratio"):
        TorchTrainingConfig(final_teacher_forcing_ratio=0.5)
    with pytest.raises(ValueError, match="scheduler_factor"):
        TorchTrainingConfig(scheduler_factor=1.0)
    with pytest.raises(ValueError, match="mixed_precision"):
        TorchTrainingConfig(mixed_precision="yes")


def test_cuda_training_options_enable_fast_transfer_and_fused_adam() -> None:
    assert _cuda_training_options(torch.device("cpu")) == {
        "pin_memory": False,
        "fused_adam": False,
    }
    assert _cuda_training_options(torch.device("mps")) == {
        "pin_memory": False,
        "fused_adam": False,
    }
    assert _cuda_training_options(torch.device("cuda")) == {
        "pin_memory": True,
        "fused_adam": True,
    }


def test_weighted_mse_emphasizes_raw_peak_targets() -> None:
    loss = torch_training.weighted_mse(
        torch.tensor([[0.0, 0.0]]),
        torch.tensor([[1.0, 1.0]]),
        raw_targets=torch.tensor([[1.0, 10.0]]),
        peak_threshold=5.0,
        peak_weight=10.0,
    )

    assert loss.item() == pytest.approx(5.5)


def test_teacher_forcing_schedule_reaches_configured_endpoints() -> None:
    assert torch_training.teacher_forcing_for_epoch(
        epoch=0, epochs=10, initial=0.4, final=0.05
    ) == pytest.approx(0.4)
    assert torch_training.teacher_forcing_for_epoch(
        epoch=9, epochs=10, initial=0.4, final=0.05
    ) == pytest.approx(0.05)


class ZeroForecast(nn.Module):
    def forward(
        self,
        history_values: torch.Tensor,
        future_covariates: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 0.0,
    ) -> torch.Tensor:
        del future_covariates, targets, teacher_forcing_ratio
        return torch.zeros((history_values.shape[0], 2))


def test_fitted_model_scales_inputs_and_inverse_transforms_predictions() -> None:
    fitted = FittedTorchModel(
        module=ZeroForecast(),
        spec=TorchModelRegistry().create("mlp", hidden_dim=4),
        stats=StandardizationStats(
            means=np.array([10.0, 100.0]), scales=np.array([2.0, 10.0])
        ),
        history=2,
        horizon=2,
        feature_columns=("Debi", "Yagis"),
    )

    predicted = fitted.forecast(
        np.array([[8.0, 90.0], [10.0, 100.0]]),
        np.array([[110.0], [120.0]]),
    )

    np.testing.assert_array_equal(predicted, [10.0, 10.0])
    assert not fitted.module.training
    with pytest.raises(ValueError, match=r"shape \(2, 1\)"):
        fitted.forecast(
            np.array([[8.0, 90.0], [10.0, 100.0]]),
            np.array([[110.0]]),
        )


def test_calendar_enabled_fitted_model_requires_forecast_timestamps() -> None:
    preprocessing = torch_preprocessing.TorchPreprocessingState(
        feature_columns=("Debi", "Yagis"),
        log1p_columns=(),
        calendar_features=True,
        means=np.zeros(6),
        scales=np.ones(6),
    )
    fitted = FittedTorchModel(
        module=ZeroForecast(),
        spec=TorchModelRegistry().create("mlp", hidden_dim=4),
        stats=StandardizationStats(means=np.zeros(6), scales=np.ones(6)),
        history=2,
        horizon=2,
        feature_columns=("Debi", "Yagis"),
        preprocessing=preprocessing,
    )

    with pytest.raises(ValueError, match="history_times and future_times"):
        fitted.forecast(
            np.array([[8.0, 90.0], [10.0, 100.0]]),
            np.array([[110.0], [120.0]]),
        )


def test_small_cpu_training_is_deterministic_and_returns_reusable_models() -> None:
    windows = make_direct_forecast_windows(training_frame(), history=3, horizon=2)
    spec = TorchModelRegistry().create("mlp", hidden_dim=4)
    config = TorchTrainingConfig(
        epochs=2,
        learning_rate=0.01,
        batch_size=4,
        validation_fraction=0.2,
        patience=2,
        seed=7,
        device="cpu",
        progress=False,
    )

    first = train_torch_model(spec=spec, windows=windows, training=config)
    second = train_torch_model(spec=spec, windows=windows, training=config)
    history_values = training_frame().tail(3).select("Debi", "Yagis").to_numpy()
    history_times = training_frame().tail(3)["Tarih"].to_numpy()
    future_times = np.array(
        [np.datetime64("2024-01-01T16:00"), np.datetime64("2024-01-01T17:00")]
    )
    future_covariates = np.array([[0.0], [1.0]])

    np.testing.assert_allclose(
        first.forecast(
            history_values,
            future_covariates,
            history_times=history_times,
            future_times=future_times,
        ),
        second.forecast(
            history_values,
            future_covariates,
            history_times=history_times,
            future_times=future_times,
        ),
    )
    assert next(first.module.parameters()).device.type == "cpu"
    assert not first.module.training
    assert first.mixed_precision_used is False
    assert len(first.training_history) == 2
    assert [row.epoch for row in first.training_history] == [1, 2]
    assert all(np.isfinite(row.training_loss) for row in first.training_history)
    assert all(np.isfinite(row.validation_loss) for row in first.training_history)
    assert any(row.retained_best for row in first.training_history)


def test_torch_training_reports_live_epoch_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    RecordingProgress.instances.clear()
    monkeypatch.setattr(torch_training, "tqdm", RecordingProgress, raising=False)
    windows = make_direct_forecast_windows(training_frame(), history=3, horizon=2)

    train_torch_model(
        spec=TorchModelRegistry().create("mlp", hidden_dim=4),
        windows=windows,
        training=TorchTrainingConfig(
            epochs=1,
            learning_rate=0.01,
            batch_size=4,
            validation_fraction=0.2,
            patience=2,
            seed=7,
            device="cpu",
            progress=True,
        ),
    )

    epoch_progress = RecordingProgress.instances[0]
    assert epoch_progress.kwargs == {
        "desc": "Training mlp",
        "unit": "epoch",
        "leave": False,
        "disable": False,
    }
    assert set(epoch_progress.postfixes[-1]) == {
        "train_loss",
        "val_loss",
        "best_loss",
        "patience",
        "device",
        "learning_rate",
        "teacher_forcing",
        "amp",
    }
    assert epoch_progress.postfixes[-1]["amp"] == "off"
