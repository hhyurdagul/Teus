from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from teus.api.catalog import ChampionCatalog, ModelUnavailableError
from teus.experiments.artifacts import fingerprint_dataframe
from teus.forecasting import DatasetRegistry


def _dataset(root: Path, name: str = "station") -> tuple[pl.DataFrame, str]:
    start = datetime(2024, 1, 1)
    frame = pl.DataFrame(
        {
            "Tarih": [start + timedelta(hours=index) for index in range(12)],
            "Debi": [float(index) for index in range(12)],
            "Yagis": [float(index % 3) for index in range(12)],
        }
    )
    root.mkdir()
    frame.write_parquet(root / f"{name}.parquet")
    return frame, fingerprint_dataframe(frame)


def _checkpoint(
    root: Path,
    *,
    fingerprint: str,
    model_name: str,
    event_id: str,
    forecast_start: datetime,
    mape: float,
    mape_count: int,
    rmse: float,
    covariates: tuple[str, ...] = (),
) -> Path:
    checkpoint = root / event_id / f"ml-{model_name}"
    checkpoint.mkdir(parents=True)
    manifest = {
        "checkpoint_kind": "best_model",
        "format_version": 1,
        "family": "ml",
        "model_name": model_name,
        "model_file": "model.joblib",
        "dataset": {"label": "station", "fingerprint": fingerprint},
        "event_id": event_id,
        "forecast_start": forecast_start.isoformat(),
        "forecast_end": (forecast_start + timedelta(hours=71)).isoformat(),
        "event_mape": mape,
        "event_mape_count": mape_count,
        "event_rmse": rmse,
        "history": 4,
        "horizon": 72,
        "run_id": f"run-{model_name}-{event_id}",
        "input_contract": {
            "input_mode": "multivariate" if covariates else "univariate",
            "target_column": "Debi",
            "required_covariates": list(covariates),
            "feature_columns": ["Debi", *covariates],
        },
    }
    (checkpoint / "manifest.json").write_text(json.dumps(manifest))
    return checkpoint


def test_catalog_aggregates_event_mape_and_uses_newest_winning_checkpoint(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    checkpoints_dir = tmp_path / "checkpoints"
    _, fingerprint = _dataset(data_dir)
    start = datetime(2024, 2, 1)
    _checkpoint(
        checkpoints_dir,
        fingerprint=fingerprint,
        model_name="A",
        event_id="event-1",
        forecast_start=start,
        mape=10.0,
        mape_count=1,
        rmse=4.0,
    )
    _checkpoint(
        checkpoints_dir,
        fingerprint=fingerprint,
        model_name="A",
        event_id="event-2",
        forecast_start=start + timedelta(days=1),
        mape=30.0,
        mape_count=3,
        rmse=6.0,
    )
    _checkpoint(
        checkpoints_dir,
        fingerprint=fingerprint,
        model_name="B",
        event_id="event-1",
        forecast_start=start,
        mape=20.0,
        mape_count=2,
        rmse=8.0,
    )
    newest_b = _checkpoint(
        checkpoints_dir,
        fingerprint=fingerprint,
        model_name="B",
        event_id="event-2",
        forecast_start=start + timedelta(days=2),
        mape=20.0,
        mape_count=2,
        rmse=8.0,
    )

    champion = ChampionCatalog(
        DatasetRegistry(data_dir), checkpoints_dir, horizon=72
    ).resolve("station", history_fields={"Debi"}, future_fields=set())

    assert champion.model_name == "B"
    assert champion.aggregate_mape == pytest.approx(20.0)
    assert champion.event_count == 2
    assert champion.checkpoint_path == newest_b


def test_catalog_excludes_model_with_partial_event_coverage(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    checkpoints_dir = tmp_path / "checkpoints"
    _, fingerprint = _dataset(data_dir)
    start = datetime(2024, 2, 1)
    for index in range(2):
        _checkpoint(
            checkpoints_dir,
            fingerprint=fingerprint,
            model_name="complete",
            event_id=f"event-{index}",
            forecast_start=start + timedelta(days=index),
            mape=40.0,
            mape_count=2,
            rmse=5.0,
        )
    _checkpoint(
        checkpoints_dir,
        fingerprint=fingerprint,
        model_name="partial",
        event_id="event-1",
        forecast_start=start,
        mape=1.0,
        mape_count=2,
        rmse=1.0,
    )

    champion = ChampionCatalog(
        DatasetRegistry(data_dir), checkpoints_dir, horizon=72
    ).resolve("station", history_fields={"Debi"}, future_fields=set())

    assert champion.model_name == "complete"


def test_catalog_selects_best_model_compatible_with_supplied_covariates(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    checkpoints_dir = tmp_path / "checkpoints"
    _, fingerprint = _dataset(data_dir)
    start = datetime(2024, 2, 1)
    _checkpoint(
        checkpoints_dir,
        fingerprint=fingerprint,
        model_name="univariate",
        event_id="event-1",
        forecast_start=start,
        mape=20.0,
        mape_count=2,
        rmse=4.0,
    )
    _checkpoint(
        checkpoints_dir,
        fingerprint=fingerprint,
        model_name="with-rain",
        event_id="event-1",
        forecast_start=start,
        mape=5.0,
        mape_count=2,
        rmse=2.0,
        covariates=("Yagis",),
    )
    catalog = ChampionCatalog(
        DatasetRegistry(data_dir), checkpoints_dir, horizon=72
    )

    without_rain = catalog.resolve(
        "station", history_fields={"Debi"}, future_fields=set()
    )
    with_rain = catalog.resolve(
        "station",
        history_fields={"Debi", "Yagis"},
        future_fields={"Yagis"},
    )
    description = catalog.describe("station")[0]

    assert without_rain.model_name == "univariate"
    assert with_rain.model_name == "with-rain"
    assert description["status"] == "ready"
    assert len(description["champions"]) == 2


def test_catalog_refuses_checkpoint_after_registered_data_changes(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    checkpoints_dir = tmp_path / "checkpoints"
    frame, fingerprint = _dataset(data_dir)
    _checkpoint(
        checkpoints_dir,
        fingerprint=fingerprint,
        model_name="model",
        event_id="event-1",
        forecast_start=datetime(2024, 2, 1),
        mape=10.0,
        mape_count=2,
        rmse=2.0,
    )
    catalog = ChampionCatalog(
        DatasetRegistry(data_dir), checkpoints_dir, horizon=72
    )
    assert (
        catalog.resolve("station", history_fields={"Debi"}, future_fields=set())
        .model_name
        == "model"
    )

    frame.with_columns((pl.col("Debi") + 100).alias("Debi")).write_parquet(
        data_dir / "station.parquet"
    )

    with pytest.raises(ModelUnavailableError, match="No compatible"):
        catalog.resolve("station", history_fields={"Debi"}, future_fields=set())


def test_catalog_reports_malformed_new_manifest_without_losing_valid_models(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    checkpoints_dir = tmp_path / "checkpoints"
    _, fingerprint = _dataset(data_dir)
    _checkpoint(
        checkpoints_dir,
        fingerprint=fingerprint,
        model_name="valid",
        event_id="event-1",
        forecast_start=datetime(2024, 2, 1),
        mape=10.0,
        mape_count=2,
        rmse=2.0,
    )
    broken = checkpoints_dir / "broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{")
    catalog = ChampionCatalog(
        DatasetRegistry(data_dir), checkpoints_dir, horizon=72
    )

    champion = catalog.resolve(
        "station", history_fields={"Debi"}, future_fields=set()
    )

    assert champion.model_name == "valid"
    assert catalog.refresh_errors
    assert "broken/manifest.json" in catalog.refresh_errors[0]
