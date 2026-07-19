from __future__ import annotations

import copy
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm.auto import tqdm

from teus.forecasting.data import DirectForecastWindows, PooledForecastSeries
from teus.forecasting.model_registry import TorchModelSpec
from teus.forecasting.torch_models import build_torch_model

from .torch_preprocessing import (
    PooledPreprocessingState,
    TorchPreprocessingState,
    append_station_onehot,
    fit_preprocessing,
    fit_series_preprocessing,
    inverse_target,
    transform_forecast_inputs,
    transform_series,
    transform_windows,
)


@dataclass(frozen=True)
class TorchTrainingConfig:
    """Training controls shared by all curated Torch architectures."""

    epochs: int = 300
    learning_rate: float = 0.001
    batch_size: int = 128
    validation_fraction: float = 0.2
    patience: int = 20
    min_delta: float = 1e-5
    teacher_forcing_ratio: float = 0.4
    final_teacher_forcing_ratio: float = 0.05
    peak_loss_quantile: float = 0.99
    peak_loss_weight: float = 10.0
    scheduler_patience: int = 2
    scheduler_factor: float = 0.5
    log1p_target: bool = True
    log1p_covariate_cols: tuple[str, ...] = ("Yagis",)
    calendar_features: bool = True
    mixed_precision: bool = True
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
        if not 0 <= self.final_teacher_forcing_ratio <= self.teacher_forcing_ratio:
            raise ValueError(
                "final_teacher_forcing_ratio must be between 0 and "
                "teacher_forcing_ratio."
            )
        if not 0 < self.peak_loss_quantile < 1:
            raise ValueError("peak_loss_quantile must be between 0 and 1.")
        if self.peak_loss_weight < 1:
            raise ValueError("peak_loss_weight must be at least 1.")
        if self.scheduler_patience < 0:
            raise ValueError("scheduler_patience must be non-negative.")
        if not 0 < self.scheduler_factor < 1:
            raise ValueError("scheduler_factor must be between 0 and 1.")
        if not isinstance(self.log1p_target, bool):
            raise ValueError("log1p_target must be a boolean.")
        covariate_logs = tuple(self.log1p_covariate_cols)
        if any(not isinstance(column, str) or not column for column in covariate_logs):
            raise ValueError("log1p_covariate_cols must contain non-empty strings.")
        if len(set(covariate_logs)) != len(covariate_logs):
            raise ValueError("log1p_covariate_cols must not contain duplicates.")
        object.__setattr__(self, "log1p_covariate_cols", covariate_logs)
        if not isinstance(self.calendar_features, bool):
            raise ValueError("calendar_features must be a boolean.")
        if not isinstance(self.mixed_precision, bool):
            raise ValueError("mixed_precision must be a boolean.")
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
class TrainingEpoch:
    """Metrics recorded after one completed optimizer epoch."""

    epoch: int
    training_loss: float
    validation_loss: float
    best_validation_loss: float
    learning_rate: float
    teacher_forcing_ratio: float
    retained_best: bool


@dataclass(frozen=True)
class FittedTorchModel:
    """A fitted module plus the metadata required for raw-value forecasting."""

    module: nn.Module
    spec: TorchModelSpec
    stats: StandardizationStats
    history: int
    horizon: int
    feature_columns: tuple[str, ...]
    preprocessing: TorchPreprocessingState | None = None
    training_history: tuple[TrainingEpoch, ...] = ()
    mixed_precision_used: bool = False
    pooled: PooledPreprocessingState | None = None

    def __post_init__(self) -> None:
        if self.history < 1 or self.horizon < 1:
            raise ValueError("history and horizon must be at least 1.")
        feature_columns = tuple(self.feature_columns)
        object.__setattr__(self, "feature_columns", feature_columns)
        object.__setattr__(self, "training_history", tuple(self.training_history))
        if not isinstance(self.mixed_precision_used, bool):
            raise ValueError("mixed_precision_used must be a boolean.")
        preprocessing = self.preprocessing
        if preprocessing is None:
            preprocessing = TorchPreprocessingState(
                feature_columns=feature_columns,
                log1p_columns=(),
                calendar_features=False,
                means=self.stats.means,
                scales=self.stats.scales,
            )
            object.__setattr__(self, "preprocessing", preprocessing)
        if preprocessing.feature_columns != feature_columns:
            raise ValueError(
                "Preprocessing feature columns must match feature_columns."
            )
        if (
            self.stats.means.size != preprocessing.model_feature_count
            or not np.array_equal(self.stats.means, preprocessing.means)
            or not np.array_equal(self.stats.scales, preprocessing.scales)
        ):
            raise ValueError("Scaling statistics must match preprocessing.")
        if self.pooled is not None:
            if self.pooled.target_state.feature_columns != feature_columns:
                raise ValueError(
                    "Pooled target-station columns must match feature_columns."
                )
            if not np.array_equal(self.pooled.target_state.means, preprocessing.means):
                raise ValueError(
                    "Pooled target-station scaling must match preprocessing."
                )
        self.module.cpu().eval()

    def forecast(
        self,
        history_values: np.ndarray,
        future_covariates: np.ndarray | None = None,
        *,
        history_times: np.ndarray | None = None,
        future_times: np.ndarray | None = None,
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

        scaled_history, scaled_covariates = transform_forecast_inputs(
            history_array,
            covariates,
            history_times=history_times,
            future_times=future_times,
            state=self.preprocessing,
        )
        if self.pooled is not None:
            station_index = self.pooled.station_index(self.pooled.target_station)
            scaled_history = append_station_onehot(
                scaled_history,
                station_index=station_index,
                station_count=self.pooled.station_count,
            )
            scaled_covariates = append_station_onehot(
                scaled_covariates,
                station_index=station_index,
                station_count=self.pooled.station_count,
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
        return inverse_target(predicted[0], self.preprocessing)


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


def _cuda_training_options(device: torch.device) -> dict[str, bool]:
    """Return transfer and optimizer flags supported by the resolved device."""

    enabled = device.type == "cuda"
    return {
        "pin_memory": enabled,
        "fused_adam": enabled,
    }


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


def weighted_mse(
    output: torch.Tensor,
    target: torch.Tensor,
    *,
    raw_targets: torch.Tensor,
    peak_threshold: float | torch.Tensor,
    peak_weight: float,
) -> torch.Tensor:
    """Return element-wise MSE with extra weight above a raw target threshold.

    ``peak_threshold`` may be a scalar shared by the whole batch or a
    one-dimensional per-sample tensor (pooled training uses each station's
    own threshold).
    """

    if output.shape != target.shape or raw_targets.shape != target.shape:
        raise ValueError("output, target, and raw_targets must have matching shapes.")
    if isinstance(peak_threshold, torch.Tensor):
        threshold = peak_threshold.to(device=target.device, dtype=target.dtype)
        if threshold.ndim == 1:
            threshold = threshold.view(-1, *([1] * (target.ndim - 1)))
    else:
        threshold = torch.as_tensor(
            peak_threshold, dtype=target.dtype, device=target.device
        )
    weights = torch.where(
        raw_targets > threshold,
        torch.as_tensor(peak_weight, dtype=target.dtype, device=target.device),
        torch.ones((), dtype=target.dtype, device=target.device),
    )
    return (torch.square(output - target) * weights).mean()


def teacher_forcing_for_epoch(
    *,
    epoch: int,
    epochs: int,
    initial: float,
    final: float,
) -> float:
    """Linearly decay teacher forcing across the configured epoch range."""

    if epochs < 1 or not 0 <= epoch < epochs:
        raise ValueError("epoch must be within the configured epoch count.")
    if epochs == 1:
        return float(final)
    progress = epoch / (epochs - 1)
    return float(initial + (final - initial) * progress)


def _optimize_model(
    *,
    model: nn.Module,
    spec: TorchModelSpec,
    training: TorchTrainingConfig,
    horizon: int,
    device: torch.device,
    cuda_options: dict[str, bool],
    loader: DataLoader,
    validation_loader: DataLoader,
) -> tuple[list[TrainingEpoch], bool]:
    """Run the shared epoch loop over five-tuple batches, loading best weights.

    Batches are ``(histories, covariates, targets, raw_targets, thresholds)``
    where thresholds hold each sample's raw peak-loss cutoff.
    """

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training.learning_rate,
        fused=cuda_options["fused_adam"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=training.scheduler_patience,
        factor=training.scheduler_factor,
    )
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    training_history: list[TrainingEpoch] = []
    amp_enabled = training.mixed_precision and device.type == "cuda"
    grad_scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    epoch_progress = tqdm(
        range(training.epochs),
        desc=f"Training {spec.name}",
        unit="epoch",
        leave=False,
        disable=not training.progress,
    )
    for epoch in epoch_progress:
        teacher_forcing = teacher_forcing_for_epoch(
            epoch=epoch,
            epochs=training.epochs,
            initial=training.teacher_forcing_ratio,
            final=training.final_teacher_forcing_ratio,
        )
        model.train()
        training_loss = 0.0
        training_samples = 0
        for batch in loader:
            (
                batch_histories,
                batch_covariates,
                batch_targets,
                batch_raw_targets,
                batch_thresholds,
            ) = (
                tensor.to(device, non_blocking=cuda_options["pin_memory"])
                for tensor in batch
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                output = _checked_output(
                    model,
                    batch_histories,
                    batch_covariates,
                    batch_targets,
                    horizon=horizon,
                    teacher_forcing_ratio=teacher_forcing,
                )
                loss = weighted_mse(
                    output,
                    batch_targets,
                    raw_targets=batch_raw_targets,
                    peak_threshold=batch_thresholds,
                    peak_weight=training.peak_loss_weight,
                )
            if not torch.isfinite(loss):
                raise RuntimeError("Torch training produced a non-finite loss.")
            grad_scaler.scale(loss).backward()
            grad_scaler.step(optimizer)
            grad_scaler.update()
            batch_size = batch_histories.shape[0]
            training_loss += float(loss.item()) * batch_size
            training_samples += batch_size

        training_loss /= training_samples

        model.eval()
        validation_loss = 0.0
        validation_samples = 0
        with torch.no_grad():
            for batch in validation_loader:
                (
                    batch_histories,
                    batch_covariates,
                    batch_targets,
                    batch_raw_targets,
                    batch_thresholds,
                ) = (
                    tensor.to(device, non_blocking=cuda_options["pin_memory"])
                    for tensor in batch
                )
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    output = _checked_output(
                        model,
                        batch_histories,
                        batch_covariates,
                        batch_targets,
                        horizon=horizon,
                        teacher_forcing_ratio=0.0,
                    )
                    batch_loss = weighted_mse(
                        output,
                        batch_targets,
                        raw_targets=batch_raw_targets,
                        peak_threshold=batch_thresholds,
                        peak_weight=training.peak_loss_weight,
                    )
                if not torch.isfinite(batch_loss):
                    raise RuntimeError("Torch validation produced a non-finite loss.")
                batch_size = batch_histories.shape[0]
                validation_loss += float(batch_loss.item()) * batch_size
                validation_samples += batch_size
        validation_loss /= validation_samples
        scheduler.step(validation_loss)

        should_stop = False
        retained_best = validation_loss < best_loss - training.min_delta
        if retained_best:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= training.patience:
                should_stop = True
        training_history.append(
            TrainingEpoch(
                epoch=epoch + 1,
                training_loss=training_loss,
                validation_loss=validation_loss,
                best_validation_loss=best_loss,
                learning_rate=float(optimizer.param_groups[0]["lr"]),
                teacher_forcing_ratio=teacher_forcing,
                retained_best=retained_best,
            )
        )

        epoch_progress.set_postfix(
            train_loss=f"{training_loss:.6f}",
            val_loss=f"{validation_loss:.6f}",
            best_loss=f"{best_loss:.6f}",
            patience=f"{epochs_without_improvement}/{training.patience}",
            device=device.type,
            learning_rate=f"{optimizer.param_groups[0]['lr']:.6g}",
            teacher_forcing=f"{teacher_forcing:.3f}",
            amp="on" if amp_enabled else "off",
        )
        if should_stop:
            if training.progress:
                epoch_progress.write(
                    f"Early stopping {spec.name} at epoch {epoch + 1}: "
                    f"no validation improvement for {training.patience} epochs."
                )
            break

    model.load_state_dict(best_state)
    return training_history, amp_enabled


def _training_log1p_columns(
    feature_columns: tuple[str, ...], training: TorchTrainingConfig
) -> tuple[str, ...]:
    return ((feature_columns[0],) if training.log1p_target else ()) + tuple(
        column
        for column in training.log1p_covariate_cols
        if column in feature_columns[1:]
    )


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
    preprocessing = fit_preprocessing(
        windows,
        train_indices=train_indices,
        log1p_columns=_training_log1p_columns(windows.feature_columns, training),
        calendar_features=training.calendar_features,
    )
    stats = StandardizationStats(
        means=preprocessing.means,
        scales=preprocessing.scales,
    )
    histories, covariates, targets = transform_windows(windows, preprocessing)
    raw_targets = torch.as_tensor(windows.targets, dtype=torch.float32)
    peak_threshold = float(
        np.quantile(
            windows.targets[train_indices],
            training.peak_loss_quantile,
        )
    )
    thresholds = torch.full((sample_count,), peak_threshold, dtype=torch.float32)

    device = resolve_device(training.device)
    cuda_options = _cuda_training_options(device)
    torch.manual_seed(training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training.seed)
    model = build_torch_model(
        spec,
        history=history,
        horizon=horizon,
        feature_count=preprocessing.model_feature_count,
        covariate_count=preprocessing.model_feature_count - 1,
    ).to(device)

    generator = torch.Generator().manual_seed(training.seed)
    loader = DataLoader(
        TensorDataset(
            histories[train_indices],
            covariates[train_indices],
            targets[train_indices],
            raw_targets[train_indices],
            thresholds[train_indices],
        ),
        batch_size=training.batch_size,
        shuffle=True,
        generator=generator,
        pin_memory=cuda_options["pin_memory"],
    )
    validation_loader = DataLoader(
        TensorDataset(
            histories[validation_indices],
            covariates[validation_indices],
            targets[validation_indices],
            raw_targets[validation_indices],
            thresholds[validation_indices],
        ),
        batch_size=training.batch_size,
        shuffle=False,
        pin_memory=cuda_options["pin_memory"],
    )
    training_history, amp_enabled = _optimize_model(
        model=model,
        spec=spec,
        training=training,
        horizon=horizon,
        device=device,
        cuda_options=cuda_options,
        loader=loader,
        validation_loader=validation_loader,
    )
    model.cpu().eval()
    return FittedTorchModel(
        module=model,
        spec=spec,
        stats=stats,
        history=history,
        horizon=horizon,
        feature_columns=windows.feature_columns,
        preprocessing=preprocessing,
        training_history=tuple(training_history),
        mixed_precision_used=amp_enabled,
    )


class PooledWindowDataset(Dataset):
    """Lazy stride-1 windows over transformed multi-station series tensors.

    Stores each station's transformed series once (station one-hot already
    appended) and slices windows on demand, so pooled training never
    materializes the full window tensor.
    """

    def __init__(
        self,
        *,
        series: tuple[torch.Tensor, ...],
        raw_targets: tuple[torch.Tensor, ...],
        thresholds: tuple[torch.Tensor, ...],
        entries: np.ndarray,
        history: int,
        horizon: int,
    ) -> None:
        if entries.ndim != 2 or entries.shape[1] != 2:
            raise ValueError("entries must be an (N, 2) station/offset array.")
        self._series = series
        self._raw_targets = raw_targets
        self._thresholds = thresholds
        self._entries = entries
        self._history = history
        self._horizon = horizon

    def __len__(self) -> int:
        return self._entries.shape[0]

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        station, offset = self._entries[index]
        series = self._series[station]
        history_end = offset + self._history
        future_end = history_end + self._horizon
        return (
            series[offset:history_end],
            series[history_end:future_end, 1:],
            series[history_end:future_end, 0],
            self._raw_targets[station][history_end:future_end],
            self._thresholds[station],
        )


def _balanced_pooled_splits(
    splits: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    train_stride: int,
    max_windows_per_station: int | None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Select equally sized recent train/validation windows for each station."""

    if not splits:
        raise ValueError("splits must contain at least one station.")
    if train_stride < 1:
        raise ValueError("train_stride must be at least 1.")
    if max_windows_per_station is not None and max_windows_per_station < 1:
        raise ValueError("max_windows_per_station must be at least 1.")

    candidates: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for station, (train_indices, validation_indices) in splits.items():
        selected_train = np.asarray(train_indices, dtype=np.int64)[::train_stride]
        if max_windows_per_station is not None:
            selected_train = selected_train[-max_windows_per_station:]
        selected_validation = np.asarray(validation_indices, dtype=np.int64)[
            ::train_stride
        ]
        if not selected_train.size or not selected_validation.size:
            raise ValueError(
                f"Station {station!r} has no windows after pooled subsampling."
            )
        candidates[station] = (selected_train, selected_validation)

    train_count = min(indices[0].size for indices in candidates.values())
    validation_count = min(indices[1].size for indices in candidates.values())
    return {
        station: (
            train_indices[-train_count:],
            validation_indices[-validation_count:],
        )
        for station, (train_indices, validation_indices) in candidates.items()
    }


def train_pooled_torch_model(
    *,
    spec: TorchModelSpec,
    pooled: PooledForecastSeries,
    training: TorchTrainingConfig,
    target_station: str,
    train_stride: int = 1,
    max_windows_per_station: int | None = None,
) -> FittedTorchModel:
    """Fit one global model on every pooled station's pre-cutoff windows.

    Each station keeps its own log1p + z-score statistics and peak-loss
    threshold; a station one-hot appended to every input identifies the
    series. The returned model forecasts ``target_station`` only.
    """

    if target_station not in pooled.stations:
        raise ValueError(
            f"target_station {target_station!r} is not among the pooled stations."
        )
    if train_stride < 1:
        raise ValueError("train_stride must be at least 1.")
    if max_windows_per_station is not None and max_windows_per_station < 1:
        raise ValueError("max_windows_per_station must be at least 1.")

    history = pooled.history
    horizon = pooled.horizon
    log1p_columns = _training_log1p_columns(pooled.feature_columns, training)

    splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for station in pooled.stations:
        window_count = pooled.series[station].window_count(history, horizon)
        try:
            splits[station] = split_direct_windows(
                sample_count=window_count,
                horizon=horizon,
                validation_fraction=training.validation_fraction,
            )
        except ValueError:
            if station == target_station:
                raise
            warnings.warn(
                f"Skipping station {station!r} for this event's pooled training: "
                "not enough pre-cutoff windows for a purged train/validation "
                "split. The evaluated station still runs.",
                stacklevel=2,
            )
    stations = tuple(station for station in pooled.stations if station in splits)
    selected_splits = _balanced_pooled_splits(
        {station: splits[station] for station in stations},
        train_stride=train_stride,
        max_windows_per_station=max_windows_per_station,
    )

    states: dict[str, TorchPreprocessingState] = {}
    series_tensors: list[torch.Tensor] = []
    raw_target_tensors: list[torch.Tensor] = []
    threshold_tensors: list[torch.Tensor] = []
    train_entries: list[np.ndarray] = []
    validation_entries: list[np.ndarray] = []
    for station_index, station in enumerate(stations):
        station_series = pooled.series[station]
        train_indices, validation_indices = splits[station]
        selected_train, selected_validation = selected_splits[station]
        state = fit_series_preprocessing(
            station_series.values,
            station_series.times,
            row_count=history + train_indices.size,
            feature_columns=pooled.feature_columns,
            log1p_columns=log1p_columns,
            calendar_features=training.calendar_features,
        )
        states[station] = state
        transformed = transform_series(
            station_series.values, station_series.times, state
        )
        transformed = append_station_onehot(
            transformed.astype(np.float32),
            station_index=station_index,
            station_count=len(stations),
        )
        series_tensors.append(torch.as_tensor(transformed))
        raw_target_tensors.append(
            torch.as_tensor(station_series.values[:, 0], dtype=torch.float32)
        )
        train_target_rows = station_series.values[
            history : history + train_indices.size + horizon - 1, 0
        ]
        threshold_tensors.append(
            torch.as_tensor(
                float(np.quantile(train_target_rows, training.peak_loss_quantile)),
                dtype=torch.float32,
            )
        )
        train_entries.append(
            np.column_stack(
                (np.full(selected_train.size, station_index), selected_train)
            )
        )
        validation_entries.append(
            np.column_stack(
                (
                    np.full(selected_validation.size, station_index),
                    selected_validation,
                )
            )
        )

    target_state = states[target_station]
    pooled_state = PooledPreprocessingState(
        stations=stations,
        states=states,
        target_station=target_station,
        training_windows={
            station: int(selected_splits[station][0].size) for station in stations
        },
        validation_windows={
            station: int(selected_splits[station][1].size) for station in stations
        },
    )
    device = resolve_device(training.device)
    cuda_options = _cuda_training_options(device)
    torch.manual_seed(training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training.seed)
    model = build_torch_model(
        spec,
        history=history,
        horizon=horizon,
        feature_count=target_state.model_feature_count + len(stations),
        covariate_count=target_state.model_feature_count - 1 + len(stations),
    ).to(device)

    dataset_arguments = {
        "series": tuple(series_tensors),
        "raw_targets": tuple(raw_target_tensors),
        "thresholds": tuple(threshold_tensors),
        "history": history,
        "horizon": horizon,
    }
    generator = torch.Generator().manual_seed(training.seed)
    loader = DataLoader(
        PooledWindowDataset(
            entries=np.vstack(train_entries).astype(np.int64), **dataset_arguments
        ),
        batch_size=training.batch_size,
        shuffle=True,
        generator=generator,
        pin_memory=cuda_options["pin_memory"],
    )
    validation_loader = DataLoader(
        PooledWindowDataset(
            entries=np.vstack(validation_entries).astype(np.int64),
            **dataset_arguments,
        ),
        batch_size=training.batch_size,
        shuffle=False,
        pin_memory=cuda_options["pin_memory"],
    )
    training_history, amp_enabled = _optimize_model(
        model=model,
        spec=spec,
        training=training,
        horizon=horizon,
        device=device,
        cuda_options=cuda_options,
        loader=loader,
        validation_loader=validation_loader,
    )
    model.cpu().eval()
    return FittedTorchModel(
        module=model,
        spec=spec,
        stats=StandardizationStats(
            means=target_state.means,
            scales=target_state.scales,
        ),
        history=history,
        horizon=horizon,
        feature_columns=pooled.feature_columns,
        preprocessing=target_state,
        training_history=tuple(training_history),
        mixed_precision_used=amp_enabled,
        pooled=pooled_state,
    )
