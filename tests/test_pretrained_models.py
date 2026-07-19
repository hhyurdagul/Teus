from __future__ import annotations

import os
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from teus.forecasting import (
    PretrainedModelRegistry,
    TimesFMForecaster,
    TimesFMModelSpec,
    build_rainfall_covariates,
)


class FakeTimesFMBackend:
    def __init__(self, *, point: np.ndarray, quantiles: np.ndarray) -> None:
        self.point = point
        self.quantiles = quantiles
        self.calls: list[tuple[int, list[np.ndarray]]] = []
        self.xreg_calls: list[dict[str, object]] = []

    def forecast(
        self, *, horizon: int, inputs: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        self.calls.append((horizon, inputs))
        return self.point, self.quantiles

    def forecast_with_covariates(self, **kwargs: object) -> tuple[list, list]:
        self.xreg_calls.append(kwargs)
        return [self.point[0]], [self.quantiles[0]]


def test_pretrained_registry_creates_the_supported_timesfm_spec() -> None:
    registry = PretrainedModelRegistry()

    spec = registry.create("timesfm_2p5_200m")

    assert registry.list() == ("timesfm_2p5_200m", "timesfm_2p5_200m_xreg")
    assert spec == TimesFMModelSpec()
    assert spec.model_id == "google/timesfm-2.5-200m-pytorch"
    assert spec.revision is None
    assert spec.cache_dir is None
    assert spec.local_files_only is False
    assert spec.torch_compile is False
    assert spec.normalize_inputs is False
    assert spec.infer_is_positive is True
    assert spec.fix_quantile_crossing is True
    assert spec.feature_columns == ("Debi",)
    assert spec.required_covariates == ()
    assert spec.default_history == 168
    with pytest.raises(FrozenInstanceError):
        spec.model_id = "replacement"


def test_pretrained_registry_creates_rainfall_xreg_spec() -> None:
    spec = PretrainedModelRegistry().create("timesfm_2p5_200m_xreg")

    assert spec.feature_columns == ("Debi", "Yagis")
    assert spec.required_covariates == ("Yagis",)
    assert spec.default_history == 2160
    assert spec.neural_context == 168
    assert spec.xreg_mode == "xreg + timesfm"
    assert spec.xreg_ridge == pytest.approx(1e-3)
    assert spec.xreg_force_on_cpu is True
    assert spec.rainfall_windows == (3, 6, 12, 24, 48)


def test_rainfall_covariates_are_causal_rolling_log_sums() -> None:
    features = build_rainfall_covariates(
        np.array([0.0, 1.0, 0.0, 2.0]),
        np.array([0.0, 4.0]),
        windows=(3,),
    )

    assert tuple(features) == ("rain", "rain_3h")
    np.testing.assert_allclose(
        features["rain"],
        np.log1p([0.0, 1.0, 0.0, 2.0, 0.0, 4.0]),
    )
    np.testing.assert_allclose(
        features["rain_3h"],
        np.log1p([0.0, 1.0, 1.0, 3.0, 2.0, 6.0]),
    )


@pytest.mark.parametrize(
    ("history_rain", "future_rain", "match"),
    [
        (np.ones((2, 1)), np.ones(2), "one-dimensional"),
        (np.ones(2), np.ones((2, 1)), "one-dimensional"),
        (np.array([-1.0, 0.0]), np.ones(2), "non-negative"),
        (np.ones(2), np.array([np.inf, 0.0]), "finite"),
        (np.array([]), np.ones(2), "must not be empty"),
    ],
)
def test_rainfall_covariates_reject_invalid_values(
    history_rain: np.ndarray,
    future_rain: np.ndarray,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        build_rainfall_covariates(history_rain, future_rain)


def test_pretrained_registry_accepts_local_offline_overrides() -> None:
    spec = PretrainedModelRegistry().create(
        "timesfm_2p5_200m",
        model_id="/models/timesfm",
        revision="release",
        cache_dir="/cache/huggingface",
        local_files_only=True,
        torch_compile=True,
    )

    assert spec.model_id == "/models/timesfm"
    assert spec.revision == "release"
    assert spec.cache_dir == "/cache/huggingface"
    assert spec.local_files_only is True
    assert spec.torch_compile is True


def test_pretrained_registry_rejects_unknown_models() -> None:
    with pytest.raises(KeyError, match="Unknown pretrained model"):
        PretrainedModelRegistry().create("unknown")


def test_timesfm_forecaster_returns_point_and_nine_quantiles() -> None:
    point = np.arange(72, dtype=np.float64).reshape(1, 72)
    full = np.stack(
        [np.arange(72, dtype=np.float64) + index for index in range(10)],
        axis=-1,
    )[None, ...]
    backend = FakeTimesFMBackend(point=point, quantiles=full)
    created: list[tuple[TimesFMModelSpec, int, int]] = []

    def create_backend(
        spec: TimesFMModelSpec, history: int, horizon: int
    ) -> FakeTimesFMBackend:
        created.append((spec, history, horizon))
        return backend

    forecaster = TimesFMForecaster.from_spec(
        TimesFMModelSpec(),
        history=168,
        horizon=72,
        feature_columns=("Debi",),
        backend_factory=create_backend,
    )
    history_values = np.arange(168, dtype=np.float64).reshape(168, 1)

    forecast = forecaster.forecast(history_values)
    second = forecaster.forecast(history_values)

    assert created == [(TimesFMModelSpec(), 168, 72)]
    assert len(backend.calls) == 2
    assert backend.calls[0][0] == 72
    np.testing.assert_array_equal(backend.calls[0][1][0], history_values[:, 0])
    np.testing.assert_array_equal(forecast.point, point[0])
    np.testing.assert_array_equal(forecast.quantiles, full[0, :, 1:])
    assert forecast.quantile_levels == (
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
    np.testing.assert_array_equal(second.point, forecast.point)


def test_timesfm_xreg_forecaster_uses_future_rainfall_features(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    point = np.arange(72, dtype=np.float64).reshape(1, 72)
    full = np.stack(
        [np.arange(72, dtype=np.float64) + index for index in range(10)],
        axis=-1,
    )[None, ...]
    backend = FakeTimesFMBackend(point=point, quantiles=full)
    spec = PretrainedModelRegistry().create("timesfm_2p5_200m_xreg")
    forecaster = TimesFMForecaster.from_spec(
        spec,
        history=2160,
        horizon=72,
        feature_columns=("Debi", "Yagis"),
        backend_factory=lambda *_: backend,
    )
    history_values = np.column_stack(
        (np.arange(2160, dtype=np.float64), np.zeros(2160))
    )
    future_rain = np.ones((72, 1), dtype=np.float64)

    forecast = forecaster.forecast(history_values, future_rain)

    assert os.environ["JAX_PLATFORMS"] == "cpu"
    assert backend.calls == []
    assert len(backend.xreg_calls) == 1
    call = backend.xreg_calls[0]
    np.testing.assert_array_equal(call["inputs"][0], history_values[:, 0])
    assert call["xreg_mode"] == "xreg + timesfm"
    assert call["ridge"] == pytest.approx(1e-3)
    assert call["force_on_cpu"] is True
    covariates = call["dynamic_numerical_covariates"]
    assert tuple(covariates) == (
        "rain",
        "rain_3h",
        "rain_6h",
        "rain_12h",
        "rain_24h",
        "rain_48h",
    )
    assert all(len(values[0]) == 2232 for values in covariates.values())
    np.testing.assert_array_equal(forecast.point, point[0])
    np.testing.assert_array_equal(forecast.quantiles, full[0, :, 1:])


def test_timesfm_xreg_forecaster_requires_exact_future_rainfall() -> None:
    spec = PretrainedModelRegistry().create("timesfm_2p5_200m_xreg")
    forecaster = TimesFMForecaster.from_spec(
        spec,
        history=2160,
        horizon=72,
        feature_columns=("Debi", "Yagis"),
        backend_factory=lambda *_: FakeTimesFMBackend(
            point=np.zeros((1, 72)),
            quantiles=np.zeros((1, 72, 10)),
        ),
    )
    history_values = np.ones((2160, 2))

    with pytest.raises(ValueError, match=r"shape \(72, 1\)"):
        forecaster.forecast(history_values)
    with pytest.raises(ValueError, match=r"shape \(72, 1\)"):
        forecaster.forecast(history_values, np.ones((71, 1)))


def test_univariate_timesfm_rejects_future_covariates() -> None:
    forecaster = TimesFMForecaster.from_spec(
        TimesFMModelSpec(),
        history=168,
        horizon=72,
        backend_factory=lambda *_: FakeTimesFMBackend(
            point=np.zeros((1, 72)),
            quantiles=np.zeros((1, 72, 10)),
        ),
    )

    with pytest.raises(ValueError, match="does not accept future covariates"):
        forecaster.forecast(np.ones((168, 1)), np.ones((72, 1)))


@pytest.mark.parametrize(
    ("history_values", "match"),
    [
        (np.ones((167, 1)), r"shape \(168, 1\)"),
        (np.ones((168, 2)), r"shape \(168, 1\)"),
        (np.ones(168), r"shape \(168, 1\)"),
        (
            np.concatenate((np.ones((167, 1)), np.array([[np.nan]]))),
            "finite",
        ),
    ],
)
def test_timesfm_forecaster_rejects_invalid_history(
    history_values: np.ndarray, match: str
) -> None:
    backend = FakeTimesFMBackend(
        point=np.zeros((1, 72)),
        quantiles=np.zeros((1, 72, 10)),
    )
    forecaster = TimesFMForecaster.from_spec(
        TimesFMModelSpec(),
        history=168,
        horizon=72,
        feature_columns=("Debi",),
        backend_factory=lambda *_: backend,
    )

    with pytest.raises(ValueError, match=match):
        forecaster.forecast(history_values)


@pytest.mark.parametrize(
    ("point", "quantiles", "match"),
    [
        (np.zeros((72,)), np.zeros((1, 72, 10)), "point"),
        (np.zeros((1, 71)), np.zeros((1, 72, 10)), "point"),
        (np.zeros((1, 72)), np.zeros((72, 10)), "quantile"),
        (np.zeros((1, 72)), np.zeros((1, 72, 9)), "quantile"),
        (
            np.full((1, 72), np.inf),
            np.zeros((1, 72, 10)),
            "finite",
        ),
    ],
)
def test_timesfm_forecaster_rejects_invalid_backend_output(
    point: np.ndarray, quantiles: np.ndarray, match: str
) -> None:
    forecaster = TimesFMForecaster.from_spec(
        TimesFMModelSpec(),
        history=168,
        horizon=72,
        feature_columns=("Debi",),
        backend_factory=lambda *_: FakeTimesFMBackend(
            point=point,
            quantiles=quantiles,
        ),
    )

    with pytest.raises(RuntimeError, match=match):
        forecaster.forecast(np.ones((168, 1)))


def test_timesfm_forecaster_requires_univariate_debi_contract() -> None:
    with pytest.raises(ValueError, match="exactly"):
        TimesFMForecaster.from_spec(
            TimesFMModelSpec(),
            history=168,
            horizon=72,
            feature_columns=("Debi", "Yagis"),
        )
