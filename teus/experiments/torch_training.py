from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from teus.forecasting.data import DirectForecastWindows
from teus.forecasting.model_registry import TorchModelSpec
from teus.forecasting.torch_models import build_torch_model


@dataclass(frozen=True)
class TorchTrainingConfig:
    """Training controls shared by all curated Torch architectures."""

    epochs: int = 300
    learning_rate: float = 0.005
    batch_size: int = 256
    validation_fraction: float = 0.2
    patience: int = 20
    min_delta: float = 1e-5
    teacher_forcing_ratio: float = 0.5
    seed: int = 42
    device: str = "auto"
    progress: bool = True

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1.")
        if self.patience < 1:
            raise ValueError("patience must be at least 1.")
        if self.min_delta < 0:
            raise ValueError("min_delta must be non-negative.")
        if not 0 <= self.teacher_forcing_ratio <= 1:
            raise ValueError("teacher_forcing_ratio must be between 0 and 1.")
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("device must be one of: auto, cpu, cuda, mps.")
        if not isinstance(self.progress, bool):
            raise ValueError("progress must be a boolean.")


@dataclass(frozen=True)
class StandardizationStats:
    """Per-feature population statistics fitted on optimizer-training rows."""

    means: np.ndarray
    scales: np.ndarray

    def __post_init__(self) -> None:
        means = np.asarray(self.means, dtype=np.float64).copy()
        scales = np.asarray(self.scales, dtype=np.float64).copy()
        if means.ndim != 1 or scales.shape != means.shape:
            raise ValueError(
                "means and scales must be matching one-dimensional arrays."
            )
        if not np.isfinite(means).all() or not np.isfinite(scales).all():
            raise ValueError("means and scales must contain only finite values.")
        if np.any(scales <= 0):
            raise ValueError("scales must be positive.")
        means.setflags(write=False)
        scales.setflags(write=False)
        object.__setattr__(self, "means", means)
        object.__setattr__(self, "scales", scales)


@dataclass(frozen=True)
class FittedTorchModel:
    """A fitted module plus the metadata required for raw-value forecasting."""

    module: nn.Module
    spec: TorchModelSpec
    stats: StandardizationStats
    history: int
    horizon: int
    feature_columns: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.history < 1 or self.horizon < 1:
            raise ValueError("history and horizon must be at least 1.")
        if len(self.feature_columns) != self.stats.means.size:
            raise ValueError("Scaling statistics must match feature_columns.")
        self.module.cpu().eval()

    def forecast(
        self,
        history_values: np.ndarray,
        future_covariates: np.ndarray | None = None,
    ) -> np.ndarray:
        """Forecast one direct horizon from raw chronological values."""

        history_array = np.asarray(history_values, dtype=np.float64)
        expected_history_shape = (self.history, len(self.feature_columns))
        if history_array.shape != expected_history_shape:
            raise ValueError(
                f"history_values must have shape {expected_history_shape}, "
                f"got {history_array.shape}."
            )
        if not np.isfinite(history_array).all():
            raise ValueError("history_values must contain only finite values.")

        covariate_count = len(self.feature_columns) - 1
        expected_covariate_shape = (self.horizon, covariate_count)
        if covariate_count:
            if future_covariates is None:
                raise ValueError("future_covariates are required for this model.")
            covariates = np.asarray(future_covariates, dtype=np.float64)
            if covariates.shape != expected_covariate_shape:
                raise ValueError(
                    f"future_covariates must have shape {expected_covariate_shape}, "
                    f"got {covariates.shape}."
                )
            if not np.isfinite(covariates).all():
                raise ValueError("future_covariates must contain only finite values.")
        else:
            if future_covariates is not None and np.asarray(future_covariates).size:
                raise ValueError(
                    "future_covariates were supplied for a target-only model."
                )
            covariates = np.empty(expected_covariate_shape, dtype=np.float64)

        scaled_history = (history_array - self.stats.means) / self.stats.scales
        scaled_covariates = (
            (covariates - self.stats.means[1:]) / self.stats.scales[1:]
            if covariate_count
            else covariates
        )
        with torch.no_grad():
            output = self.module(
                torch.as_tensor(scaled_history[None], dtype=torch.float32),
                torch.as_tensor(scaled_covariates[None], dtype=torch.float32),
                teacher_forcing_ratio=0.0,
            )
        predicted = np.asarray(output.detach().cpu().numpy(), dtype=np.float64)
        expected_output_shape = (1, self.horizon)
        if predicted.shape != expected_output_shape:
            raise ValueError(
                f"Torch model {self.spec.name!r} must return shape "
                f"{expected_output_shape}, got {predicted.shape}."
            )
        if not np.isfinite(predicted).all():
            raise RuntimeError("The Torch model produced non-finite predictions.")
        return predicted[0] * self.stats.scales[0] + self.stats.means[0]


def split_direct_windows(
    *, sample_count: int, horizon: int, validation_fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return purged optimizer indices and chronological validation indices."""

    if sample_count < 1 or horizon < 1:
        raise ValueError("sample_count and horizon must be at least 1.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    validation_count = max(1, math.ceil(sample_count * validation_fraction))
    validation_start = sample_count - validation_count
    last_train_index = validation_start - horizon
    if last_train_index < 0:
        raise ValueError(
            "Not enough direct-horizon samples for a purged chronological "
            "training and validation split."
        )
    return (
        np.arange(last_train_index + 1, dtype=np.int64),
        np.arange(validation_start, sample_count, dtype=np.int64),
    )


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise ValueError("MPS was requested but is not available.")
    return torch.device(requested)


def _fit_stats(
    windows: DirectForecastWindows, validation_start: int
) -> StandardizationStats:
    first_history = windows.history_values[0]
    following_rows = np.concatenate(
        (
            windows.targets[:validation_start, :1],
            windows.future_covariates[:validation_start, :1, :].reshape(
                validation_start, -1
            ),
        ),
        axis=1,
    )
    raw_training_rows = np.vstack((first_history, following_rows))
    means = raw_training_rows.mean(axis=0)
    scales = raw_training_rows.std(axis=0)
    scales[scales == 0] = 1.0
    return StandardizationStats(means=means, scales=scales)


def _scaled_tensors(
    windows: DirectForecastWindows, stats: StandardizationStats
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    histories = (windows.history_values - stats.means) / stats.scales
    covariates = (
        (windows.future_covariates - stats.means[1:]) / stats.scales[1:]
        if windows.future_covariates.shape[2]
        else windows.future_covariates
    )
    targets = (windows.targets - stats.means[0]) / stats.scales[0]
    return tuple(
        torch.as_tensor(values, dtype=torch.float32)
        for values in (histories, covariates, targets)
    )


def _checked_output(
    model: nn.Module,
    histories: torch.Tensor,
    covariates: torch.Tensor,
    targets: torch.Tensor,
    *,
    horizon: int,
    teacher_forcing_ratio: float,
) -> torch.Tensor:
    output = model(
        histories,
        covariates,
        targets=targets,
        teacher_forcing_ratio=teacher_forcing_ratio,
    )
    expected_shape = (histories.shape[0], horizon)
    if tuple(output.shape) != expected_shape:
        raise ValueError(
            f"Torch model must return shape {expected_shape}, got {tuple(output.shape)}."
        )
    if not torch.isfinite(output).all():
        raise RuntimeError("The Torch model produced non-finite training predictions.")
    return output


def train_torch_model(
    *,
    spec: TorchModelSpec,
    windows: DirectForecastWindows,
    training: TorchTrainingConfig,
) -> FittedTorchModel:
    """Fit one fresh curated model using purged chronological validation."""

    sample_count, history, feature_count = windows.history_values.shape
    horizon = windows.targets.shape[1]
    train_indices, validation_indices = split_direct_windows(
        sample_count=sample_count,
        horizon=horizon,
        validation_fraction=training.validation_fraction,
    )
    validation_start = int(validation_indices[0])
    stats = _fit_stats(windows, validation_start)
    histories, covariates, targets = _scaled_tensors(windows, stats)

    device = resolve_device(training.device)
    torch.manual_seed(training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training.seed)
    model = build_torch_model(
        spec,
        history=history,
        horizon=horizon,
        feature_count=feature_count,
        covariate_count=feature_count - 1,
    ).to(device)

    generator = torch.Generator().manual_seed(training.seed)
    loader = DataLoader(
        TensorDataset(
            histories[train_indices],
            covariates[train_indices],
            targets[train_indices],
        ),
        batch_size=training.batch_size,
        shuffle=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        TensorDataset(
            histories[validation_indices],
            covariates[validation_indices],
            targets[validation_indices],
        ),
        batch_size=training.batch_size,
        shuffle=False,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=training.learning_rate)
    criterion = nn.MSELoss()
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    epoch_progress = tqdm(
        range(training.epochs),
        desc=f"Training {spec.name}",
        unit="epoch",
        leave=False,
        disable=not training.progress,
    )
    for epoch in epoch_progress:
        model.train()
        training_loss = 0.0
        training_samples = 0
        for batch_histories, batch_covariates, batch_targets in loader:
            batch_histories = batch_histories.to(device)
            batch_covariates = batch_covariates.to(device)
            batch_targets = batch_targets.to(device)
            optimizer.zero_grad()
            output = _checked_output(
                model,
                batch_histories,
                batch_covariates,
                batch_targets,
                horizon=horizon,
                teacher_forcing_ratio=training.teacher_forcing_ratio,
            )
            loss = criterion(output, batch_targets)
            if not torch.isfinite(loss):
                raise RuntimeError("Torch training produced a non-finite loss.")
            loss.backward()
            optimizer.step()
            batch_size = batch_histories.shape[0]
            training_loss += float(loss.item()) * batch_size
            training_samples += batch_size

        training_loss /= training_samples

        model.eval()
        validation_loss = 0.0
        validation_samples = 0
        with torch.no_grad():
            for batch_histories, batch_covariates, batch_targets in validation_loader:
                batch_histories = batch_histories.to(device)
                batch_covariates = batch_covariates.to(device)
                batch_targets = batch_targets.to(device)
                output = _checked_output(
                    model,
                    batch_histories,
                    batch_covariates,
                    batch_targets,
                    horizon=horizon,
                    teacher_forcing_ratio=0.0,
                )
                batch_loss = criterion(output, batch_targets)
                if not torch.isfinite(batch_loss):
                    raise RuntimeError("Torch validation produced a non-finite loss.")
                batch_size = batch_histories.shape[0]
                validation_loss += float(batch_loss.item()) * batch_size
                validation_samples += batch_size
        validation_loss /= validation_samples

        should_stop = False
        if validation_loss < best_loss - training.min_delta:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= training.patience:
                should_stop = True

        epoch_progress.set_postfix(
            train_loss=f"{training_loss:.6f}",
            val_loss=f"{validation_loss:.6f}",
            best_loss=f"{best_loss:.6f}",
            patience=f"{epochs_without_improvement}/{training.patience}",
            device=device.type,
        )
        if should_stop:
            if training.progress:
                epoch_progress.write(
                    f"Early stopping {spec.name} at epoch {epoch + 1}: "
                    f"no validation improvement for {training.patience} epochs."
                )
            break

    model.load_state_dict(best_state)
    model.cpu().eval()
    return FittedTorchModel(
        module=model,
        spec=spec,
        stats=stats,
        history=history,
        horizon=horizon,
        feature_columns=windows.feature_columns,
    )
