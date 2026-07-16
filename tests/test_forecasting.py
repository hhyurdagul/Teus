from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from teus.forecasting import (
    DatasetRegistry,
    make_autoregressive_windows,
    recursive_forecast,
    validate_time_series,
)


def frame(rows: int = 5) -> pl.DataFrame:
    start = datetime(2024, 1, 1)
    return pl.DataFrame(
        {
            "Tarih": [start + timedelta(hours=index) for index in range(rows)],
            "Debi": [10.0 + index for index in range(rows)],
            "Yagis": [20.0 + index for index in range(rows)],
        }
    )


def test_windows_are_one_step_and_chronological() -> None:
    windows = make_autoregressive_windows(frame(), history=2)

    np.testing.assert_array_equal(
        windows.features,
        np.array(
            [
                [10.0, 20.0, 11.0, 21.0],
                [11.0, 21.0, 12.0, 22.0],
                [12.0, 22.0, 13.0, 23.0],
            ]
        ),
    )
    np.testing.assert_array_equal(windows.targets, [12.0, 13.0, 14.0])
    assert windows.feature_columns == ("Debi", "Yagis")


def test_target_only_windows() -> None:
    windows = make_autoregressive_windows(
        frame(), history=2, covariate_cols=()
    )
    np.testing.assert_array_equal(
        windows.features, [[10.0, 11.0], [11.0, 12.0], [12.0, 13.0]]
    )


class LastValuePlusOne(RegressorMixin, BaseEstimator):
    def fit(self, X: np.ndarray, y: np.ndarray) -> "LastValuePlusOne":
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X[:, -1] + 1


class LastCovariate(RegressorMixin, BaseEstimator):
    def fit(self, X: np.ndarray, y: np.ndarray) -> "LastCovariate":
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X[:, -1]


def test_recursive_target_only_forecast() -> None:
    predicted = recursive_forecast(
        LastValuePlusOne(), np.array([[1.0], [2.0]]), horizon=3
    )
    np.testing.assert_array_equal(predicted, [3.0, 4.0, 5.0])


def test_recursive_forecast_advances_known_covariates() -> None:
    predicted = recursive_forecast(
        LastCovariate(),
        np.array([[1.0, 10.0], [2.0, 20.0]]),
        horizon=3,
        future_covariates=np.array([[30.0], [40.0], [50.0]]),
    )
    np.testing.assert_array_equal(predicted, [20.0, 30.0, 40.0])


def test_validation_rejects_hourly_gaps_and_invalid_columns() -> None:
    broken = frame().filter(pl.int_range(pl.len()) != 3)
    with pytest.raises(ValueError, match="continuous hourly"):
        validate_time_series(broken)
    with pytest.raises(ValueError, match="must not also appear"):
        validate_time_series(frame(), covariate_cols=("Debi",))


def test_registry_is_a_separate_polars_loader(tmp_path) -> None:
    frame().write_parquet(tmp_path / "station_b.parquet")
    frame().write_parquet(tmp_path / "station_a.parquet")
    registry = DatasetRegistry(tmp_path)

    assert registry.list() == ("station_a", "station_b")
    loaded = registry.load("station_a")
    assert isinstance(loaded, pl.DataFrame)
    assert loaded.equals(frame())
    with pytest.raises(KeyError, match="Unknown dataset"):
        registry.load("missing")
