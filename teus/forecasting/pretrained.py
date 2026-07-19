from __future__ import annotations

import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np


TIMESFM_QUANTILE_LEVELS = (
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
)


class TimesFMBackend(Protocol):
    def forecast(
        self, *, horizon: int, inputs: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def forecast_with_covariates(
        self,
        *,
        inputs: list[np.ndarray],
        dynamic_numerical_covariates: dict[str, list[np.ndarray]],
        xreg_mode: str,
        ridge: float,
        force_on_cpu: bool,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]: ...


@dataclass(frozen=True)
class TimesFMModelSpec:
    """Immutable identity and inference options for TimesFM 2.5."""

    name: str = "timesfm_2p5_200m"
    model_id: str = "google/timesfm-2.5-200m-pytorch"
    revision: str | None = None
    cache_dir: str | None = None
    local_files_only: bool = False
    torch_compile: bool = False
    normalize_inputs: bool = False
    infer_is_positive: bool = True
    fix_quantile_crossing: bool = True
    neural_context: int = 168
    xreg_mode: str | None = None
    xreg_ridge: float = 1e-3
    xreg_force_on_cpu: bool = True
    rainfall_windows: tuple[int, ...] = (3, 6, 12, 24, 48)

    def __post_init__(self) -> None:
        object.__setattr__(self, "rainfall_windows", tuple(self.rainfall_windows))
        if self.name not in {"timesfm_2p5_200m", "timesfm_2p5_200m_xreg"}:
            raise ValueError(
                "TimesFM model name must be 'timesfm_2p5_200m' or "
                "'timesfm_2p5_200m_xreg'."
            )
        if not self.model_id:
            raise ValueError("model_id must not be empty.")
        if self.revision is not None and not self.revision:
            raise ValueError("revision must be non-empty when supplied.")
        if self.cache_dir is not None and not self.cache_dir:
            raise ValueError("cache_dir must be non-empty when supplied.")
        for field_name in (
            "local_files_only",
            "torch_compile",
            "normalize_inputs",
            "infer_is_positive",
            "fix_quantile_crossing",
            "xreg_force_on_cpu",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise TypeError(f"{field_name} must be a bool.")
        if self.neural_context < 1:
            raise ValueError("neural_context must be at least 1.")
        if not np.isfinite(self.xreg_ridge) or self.xreg_ridge < 0:
            raise ValueError("xreg_ridge must be finite and non-negative.")
        if (
            not self.rainfall_windows
            or any(window < 1 for window in self.rainfall_windows)
            or len(set(self.rainfall_windows)) != len(self.rainfall_windows)
        ):
            raise ValueError("rainfall_windows must contain unique positive values.")
        if self.is_xreg and self.xreg_mode != "xreg + timesfm":
            raise ValueError(
                "timesfm_2p5_200m_xreg requires xreg_mode='xreg + timesfm'."
            )
        if not self.is_xreg and self.xreg_mode is not None:
            raise ValueError("Univariate TimesFM does not accept xreg_mode.")

    @property
    def is_xreg(self) -> bool:
        return self.name == "timesfm_2p5_200m_xreg"

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return ("Debi", "Yagis") if self.is_xreg else ("Debi",)

    @property
    def required_covariates(self) -> tuple[str, ...]:
        return ("Yagis",) if self.is_xreg else ()

    @property
    def default_history(self) -> int:
        return 2160 if self.is_xreg else 168


@dataclass(frozen=True)
class TimesFMForecast:
    """Point and quantile outputs from one TimesFM forecast."""

    point: np.ndarray
    quantiles: np.ndarray
    quantile_levels: tuple[float, ...] = TIMESFM_QUANTILE_LEVELS


BackendFactory = Callable[[TimesFMModelSpec, int, int], TimesFMBackend]


def build_rainfall_covariates(
    history_rain: np.ndarray,
    future_rain: np.ndarray,
    *,
    windows: tuple[int, ...] = (3, 6, 12, 24, 48),
) -> dict[str, np.ndarray]:
    """Build causal log-rainfall features over history and known future rain."""

    history_array = np.asarray(history_rain, dtype=np.float64)
    future_array = np.asarray(future_rain, dtype=np.float64)
    if history_array.ndim != 1 or future_array.ndim != 1:
        raise ValueError("Rainfall history and future values must be one-dimensional.")
    if history_array.size == 0 or future_array.size == 0:
        raise ValueError("Rainfall history and future values must not be empty.")
    rain = np.concatenate((history_array, future_array))
    if not np.isfinite(rain).all():
        raise ValueError("Rainfall values must be finite.")
    if np.any(rain < 0):
        raise ValueError("Rainfall values must be non-negative.")
    if not windows or any(window < 1 for window in windows):
        raise ValueError("Rainfall windows must contain positive values.")

    features = {"rain": np.log1p(rain)}
    cumulative = np.concatenate(([0.0], np.cumsum(rain)))
    ends = np.arange(rain.size) + 1
    for window in windows:
        starts = np.maximum(ends - window, 0)
        rolling = cumulative[ends] - cumulative[starts]
        features[f"rain_{window}h"] = np.log1p(rolling)
    return features


def _load_timesfm_backend(
    spec: TimesFMModelSpec,
    history: int,
    horizon: int,
) -> TimesFMBackend:
    import timesfm

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        spec.model_id,
        revision=spec.revision,
        cache_dir=spec.cache_dir,
        local_files_only=spec.local_files_only,
        torch_compile=spec.torch_compile,
    )
    model.compile(
        timesfm.ForecastConfig(
            max_context=spec.neural_context,
            max_horizon=horizon,
            return_backcast=spec.is_xreg,
            normalize_inputs=spec.normalize_inputs,
            per_core_batch_size=1,
            infer_is_positive=spec.infer_is_positive,
            fix_quantile_crossing=spec.fix_quantile_crossing,
        )
    )
    return model


class TimesFMForecaster:
    """Lazy zero-shot TimesFM wrapper with a stable Teus forecast contract."""

    def __init__(
        self,
        *,
        spec: TimesFMModelSpec,
        history: int,
        horizon: int,
        feature_columns: tuple[str, ...] = ("Debi",),
        backend_factory: BackendFactory = _load_timesfm_backend,
    ) -> None:
        if history < 1:
            raise ValueError("history must be at least 1.")
        if horizon < 1:
            raise ValueError("horizon must be at least 1.")
        if feature_columns != spec.feature_columns:
            raise ValueError(
                f"{spec.name} requires exactly the {spec.feature_columns!r} "
                "input contract."
            )
        self.spec = spec
        self.history = history
        self.horizon = horizon
        self.feature_columns = feature_columns
        self._backend_factory = backend_factory
        self._backend: TimesFMBackend | None = None
        self._lock = threading.RLock()

    @classmethod
    def from_spec(
        cls,
        spec: TimesFMModelSpec,
        *,
        history: int,
        horizon: int,
        feature_columns: tuple[str, ...] = ("Debi",),
        backend_factory: BackendFactory = _load_timesfm_backend,
    ) -> TimesFMForecaster:
        return cls(
            spec=spec,
            history=history,
            horizon=horizon,
            feature_columns=feature_columns,
            backend_factory=backend_factory,
        )

    def forecast(
        self,
        history_values: np.ndarray,
        future_covariates: np.ndarray | None = None,
    ) -> TimesFMForecast:
        history_array = np.asarray(history_values, dtype=np.float64)
        expected_shape = (self.history, len(self.feature_columns))
        if history_array.shape != expected_shape:
            raise ValueError(
                f"history_values must have shape {expected_shape}, "
                f"got {history_array.shape}."
            )
        if not np.isfinite(history_array).all():
            raise ValueError("history_values must contain only finite values.")

        if self.spec.is_xreg and self.spec.xreg_force_on_cpu:
            os.environ.setdefault("JAX_PLATFORMS", "cpu")
        backend = self._get_backend()
        if self.spec.is_xreg:
            future_array = (
                np.asarray(future_covariates, dtype=np.float64)
                if future_covariates is not None
                else np.empty((0, 0), dtype=np.float64)
            )
            expected_future_shape = (self.horizon, 1)
            if future_array.shape != expected_future_shape:
                raise ValueError(
                    f"future_covariates must have shape {expected_future_shape}, "
                    f"got {future_array.shape}."
                )
            rainfall_features = build_rainfall_covariates(
                history_array[:, 1],
                future_array[:, 0],
                windows=self.spec.rainfall_windows,
            )
            point, full_quantiles = backend.forecast_with_covariates(
                inputs=[history_array[:, 0]],
                dynamic_numerical_covariates={
                    name: [values] for name, values in rainfall_features.items()
                },
                xreg_mode=self.spec.xreg_mode,
                ridge=self.spec.xreg_ridge,
                force_on_cpu=self.spec.xreg_force_on_cpu,
            )
        else:
            if future_covariates is not None:
                raise ValueError(
                    "Univariate TimesFM does not accept future covariates."
                )
            point, full_quantiles = backend.forecast(
                horizon=self.horizon,
                inputs=[history_array[:, 0]],
            )
        point_array = np.asarray(point, dtype=np.float64)
        quantile_array = np.asarray(full_quantiles, dtype=np.float64)
        if point_array.shape != (1, self.horizon):
            raise RuntimeError(
                "TimesFM point forecast must have shape "
                f"(1, {self.horizon}), got {point_array.shape}."
            )
        if quantile_array.shape != (1, self.horizon, 10):
            raise RuntimeError(
                "TimesFM quantile forecast must have shape "
                f"(1, {self.horizon}, 10), got {quantile_array.shape}."
            )
        if not np.isfinite(point_array).all() or not np.isfinite(quantile_array).all():
            raise RuntimeError("TimesFM forecasts must contain only finite values.")
        return TimesFMForecast(
            point=point_array[0].copy(),
            quantiles=quantile_array[0, :, 1:].copy(),
        )

    def _get_backend(self) -> TimesFMBackend:
        with self._lock:
            if self._backend is None:
                self._backend = self._backend_factory(
                    self.spec,
                    self.history,
                    self.horizon,
                )
            return self._backend


class PretrainedModelRegistry:
    """Registry for supported zero-shot pretrained forecasting models."""

    def list(self) -> tuple[str, ...]:
        return ("timesfm_2p5_200m", "timesfm_2p5_200m_xreg")

    def create(self, name: str, **overrides: object) -> TimesFMModelSpec:
        if name not in self.list():
            raise KeyError(
                f"Unknown pretrained model {name!r}. Available models: "
                f"{', '.join(self.list())}."
            )
        if name == "timesfm_2p5_200m_xreg":
            overrides = {"xreg_mode": "xreg + timesfm", **overrides}
        return TimesFMModelSpec(name=name, **overrides)
