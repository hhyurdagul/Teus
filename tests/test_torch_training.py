from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
import torch
from torch import nn

import teus.experiments.torch_training as torch_training
from teus.experiments import FittedTorchModel, TorchTrainingConfig
from teus.experiments.torch_training import (
    StandardizationStats,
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


def test_split_direct_windows_purges_overlapping_target_ranges() -> None:
    train_indices, validation_indices = split_direct_windows(
        sample_count=10, horizon=3, validation_fraction=0.2
    )

    np.testing.assert_array_equal(train_indices, np.arange(6))
    np.testing.assert_array_equal(validation_indices, [8, 9])


def test_training_config_rejects_invalid_values() -> None:
    assert TorchTrainingConfig().progress is True
    with pytest.raises(ValueError, match="epochs must be at least 1"):
        TorchTrainingConfig(epochs=0)
    with pytest.raises(ValueError, match="validation_fraction"):
        TorchTrainingConfig(validation_fraction=1.0)
    with pytest.raises(ValueError, match="teacher_forcing_ratio"):
        TorchTrainingConfig(teacher_forcing_ratio=-0.1)
    with pytest.raises(ValueError, match="device"):
        TorchTrainingConfig(device="tpu")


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
    future_covariates = np.array([[0.0], [1.0]])

    np.testing.assert_allclose(
        first.forecast(history_values, future_covariates),
        second.forecast(history_values, future_covariates),
    )
    assert next(first.module.parameters()).device.type == "cpu"
    assert not first.module.training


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
    }
