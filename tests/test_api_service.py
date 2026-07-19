from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.dummy import DummyRegressor

from teus.api.catalog import ChampionCatalog
from teus.api.service import (
    ForecastInputError,
    ForecastService,
    SeriesRecord,
)
from teus.experiments.artifacts import ArtifactConfig, ArtifactStore, fingerprint_dataframe
from teus.forecasting import DatasetRegistry


def _setup_ml_checkpoint(
    tmp_path: Path,
    *,
    model_name: str = "DummyRegressor",
    mape: float = 10.0,
    forecast_start: datetime = datetime(2024, 2, 1),
) -> tuple[ChampionCatalog, Path]:
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    start = datetime(2024, 1, 1)
    frame = pl.DataFrame(
        {
            "Tarih": [start + timedelta(hours=index) for index in range(12)],
            "Debi": [float(index) for index in range(12)],
            "Yagis": [float(index % 3) for index in range(12)],
        }
    )
    frame.write_parquet(data_dir / "station.parquet")
    checkpoint = tmp_path / "checkpoints" / "event-1" / f"ml-{model_name}"
    model = DummyRegressor(strategy="constant", constant=7.5).fit(
        np.zeros((2, 4)), np.array([7.5, 7.5])
    )
    store = ArtifactStore(
        ArtifactConfig(
            runs_dir=tmp_path / "runs",
            checkpoints_dir=tmp_path / "checkpoints",
        )
    )
    manifest = store.write_model(model, checkpoint)
    manifest.update(
        {
            "checkpoint_kind": "best_model",
            "model_name": model_name,
            "dataset": {
                "label": "station",
                "fingerprint": fingerprint_dataframe(frame),
            },
            "event_id": "event-1",
            "forecast_start": forecast_start.isoformat(),
            "forecast_end": (forecast_start + timedelta(hours=71)).isoformat(),
            "event_mape": mape,
            "event_mape_count": 4,
            "event_rmse": 2.0,
            "history": 4,
            "horizon": 72,
            "run_id": f"run-{model_name}",
            "input_contract": {
                "input_mode": "univariate",
                "target_column": "Debi",
                "required_covariates": [],
                "feature_columns": ["Debi"],
            },
        }
    )
    (checkpoint / "manifest.json").write_text(json.dumps(manifest))
    return (
        ChampionCatalog(
            DatasetRegistry(data_dir), tmp_path / "checkpoints", horizon=72
        ),
        checkpoint,
    )


def _history(rows: int = 4) -> list[SeriesRecord]:
    start = datetime(2024, 3, 1)
    return [
        SeriesRecord(
            timestamp=start + timedelta(hours=index),
            values={"Debi": float(index + 1)},
        )
        for index in range(rows)
    ]


def test_service_forecasts_ml_checkpoint_and_generates_future_timestamps(
    tmp_path: Path,
) -> None:
    catalog, checkpoint = _setup_ml_checkpoint(tmp_path)
    service = ForecastService(catalog)

    result = service.forecast("station", history=_history())

    assert result.champion.checkpoint_path == checkpoint
    assert result.predictions == pytest.approx((7.5,) * 72)
    assert result.timestamps[0] == datetime(2024, 3, 1, 4)
    assert result.timestamps[-1] == datetime(2024, 3, 4, 3)


def test_service_dispatches_torch_checkpoint_with_calendar_timestamps(
    tmp_path: Path,
) -> None:
    catalog, checkpoint = _setup_ml_checkpoint(tmp_path)
    manifest_path = checkpoint / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["family"] = "torch"
    manifest["model_name"] = "attention_seq2seq"
    manifest_path.write_text(json.dumps(manifest))

    class FakeTorchModel:
        history = 4
        horizon = 72
        feature_columns = ("Debi",)

        def __init__(self) -> None:
            self.history_times = None
            self.future_times = None

        def forecast(
            self,
            history_values,
            future_covariates,
            *,
            history_times,
            future_times,
        ):
            self.history_times = history_times
            self.future_times = future_times
            return np.arange(72, dtype=float)

    model = FakeTorchModel()
    result = ForecastService(
        catalog, checkpoint_loader=lambda _: model
    ).forecast("station", history=_history())

    assert result.predictions[:3] == (0.0, 1.0, 2.0)
    assert model.history_times[-1] == datetime(2024, 3, 1, 3)
    assert model.future_times[0] == datetime(2024, 3, 1, 4)


def test_service_forecasts_from_latest_registered_history(tmp_path: Path) -> None:
    catalog, _ = _setup_ml_checkpoint(tmp_path)

    result = ForecastService(catalog).forecast_latest("station")

    assert result.timestamps[0] == datetime(2024, 1, 1, 12)
    assert result.predictions[0] == pytest.approx(7.5)


def test_service_rejects_non_hourly_history(tmp_path: Path) -> None:
    catalog, _ = _setup_ml_checkpoint(tmp_path)
    history = _history()
    history[-1] = SeriesRecord(
        timestamp=history[-1].timestamp + timedelta(minutes=30),
        values=history[-1].values,
    )

    with pytest.raises(ForecastInputError, match="continuous hourly"):
        ForecastService(catalog).forecast("station", history=history)


def test_service_reports_unknown_dataset_before_field_validation(tmp_path: Path) -> None:
    catalog, _ = _setup_ml_checkpoint(tmp_path)

    with pytest.raises(KeyError, match="Unknown dataset"):
        ForecastService(catalog).forecast("missing", history=_history())


def test_service_keeps_loaded_champion_when_better_checkpoint_is_broken(
    tmp_path: Path,
) -> None:
    catalog, initial = _setup_ml_checkpoint(tmp_path, model_name="initial", mape=20.0)
    service = ForecastService(catalog)
    first = service.forecast("station", history=_history())
    assert first.champion.checkpoint_path == initial

    broken = tmp_path / "checkpoints" / "event-1" / "ml-better"
    broken.mkdir()
    manifest = json.loads((initial / "manifest.json").read_text())
    manifest.update(
        {
            "model_name": "better",
            "model_file": "missing.joblib",
            "event_mape": 1.0,
            "run_id": "run-better",
        }
    )
    (broken / "manifest.json").write_text(json.dumps(manifest))

    second = service.forecast("station", history=_history())

    assert second.champion.checkpoint_path == initial
    assert "missing.joblib" in service.runtime_errors["station"]
