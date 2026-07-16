from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import LinearRegression

from teus.detect_discharge_times import build_peak_date_ranges
from teus.experiments import run_experiment


def event_frame() -> pl.DataFrame:
    rows = 24 * 12
    start = datetime(2024, 1, 1)
    target = np.ones(rows, dtype=float)
    target[4 * 24 + 12] = 100.0
    target[8 * 24 + 12] = 50.0
    return pl.DataFrame(
        {
            "Tarih": [start + timedelta(hours=index) for index in range(rows)],
            "Debi": target,
            "Yagis": np.arange(rows, dtype=float) % 7,
        }
    )


def test_peak_ranges_are_unlimited_non_overlapping_and_chronological() -> None:
    df = event_frame().with_columns(
        pl.when(pl.int_range(pl.len()) == 5 * 24 + 12)
        .then(90.0)
        .otherwise(pl.col("Debi"))
        .alias("Debi")
    )
    ranges = build_peak_date_ranges(
        df, range_days=3, n_ranges=None, peak_quantile=0.98
    )

    assert ranges.height == 2
    assert ranges["peak_value"].to_list() == [100.0, 50.0]
    assert ranges[0, "range_end"] < ranges[1, "range_start"]
    limited = build_peak_date_ranges(
        df, range_days=3, n_ranges=1, peak_quantile=0.98
    )
    assert limited[0, "peak_value"] == 100.0


def test_run_experiment_selects_latest_event_not_largest() -> None:
    estimator = LinearRegression()
    result = run_experiment(
        model=estimator,
        data=event_frame(),
        history=24,
        horizon=24,
        backtest_count=1,
        peak_quantile=0.98,
    )

    assert result.events.height == 1
    assert result.events[0, "peak_value"] == 50.0
    assert result.predictions.height == 24
    assert result.predictions["step"].to_list() == list(range(1, 25))
    assert result.metrics["scope"].to_list() == ["event", "overall"]
    assert len(result.models) == 1
    assert hasattr(result.models[0], "coef_")
    assert not hasattr(estimator, "coef_")


def test_multiple_events_use_expanding_training_windows() -> None:
    result = run_experiment(
        model=LinearRegression(),
        data=event_frame(),
        history=24,
        horizon=24,
        backtest_count=2,
        peak_quantile=0.98,
        covariate_cols=(),
    )

    assert result.predictions.height == 48
    assert result.events["train_rows"].to_list() == [4 * 24, 8 * 24]
    assert result.events["train_samples"].to_list() == [3 * 24, 7 * 24]
    assert len(result.models) == 2
    assert result.metrics.height == 3


def test_run_experiment_rejects_invalid_horizon_and_event_count() -> None:
    with pytest.raises(ValueError, match="multiple of 24"):
        run_experiment(
            model=LinearRegression(), data=event_frame(), history=24, horizon=12
        )
    with pytest.raises(ValueError, match="only 2"):
        run_experiment(
            model=LinearRegression(),
            data=event_frame(),
            history=24,
            horizon=24,
            backtest_count=3,
            peak_quantile=0.98,
        )


def test_run_experiment_rejects_non_polars_data() -> None:
    with pytest.raises(TypeError, match="Polars DataFrame"):
        run_experiment(model=LinearRegression(), data="river")
