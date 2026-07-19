from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from teus.api.app import create_app
from teus.api.catalog import Champion, ModelUnavailableError
from teus.api.service import ForecastResult


def _champion() -> Champion:
    return Champion(
        dataset_label="station",
        data_fingerprint="a" * 64,
        family="ml",
        model_name="LinearRegression",
        event_id="event-2",
        forecast_start=datetime(2024, 2, 1),
        history=4,
        horizon=2,
        target_column="Debi",
        required_covariates=(),
        feature_columns=("Debi",),
        run_id="run-2",
        checkpoint_path=Path("checkpoints/station/model"),
        aggregate_mape=12.5,
        aggregate_rmse=3.0,
        qualifying_count=8,
        event_count=2,
    )


class FakeCatalog:
    refresh_errors: tuple[str, ...] = ()

    def describe(self, dataset_label: str | None = None):
        if dataset_label == "missing":
            raise KeyError("Unknown dataset 'missing'.")
        return (
            {
                "dataset_label": "station",
                "data_fingerprint": "a" * 64,
                "status": "ready",
                "champions": [],
            },
        )


class FakeService:
    def __init__(self) -> None:
        self.catalog = FakeCatalog()
        self.runtime_errors: dict[str, str] = {}
        self.last_history = ()

    def forecast(self, dataset_label, *, history, future_covariates=()):
        self.last_history = history
        if dataset_label == "unavailable":
            raise ModelUnavailableError("No compatible checkpoint.")
        start = history[-1].timestamp
        return ForecastResult(
            champion=_champion(),
            timestamps=(start + timedelta(hours=1), start + timedelta(hours=2)),
            predictions=(10.0, 12.0),
        )

    def forecast_latest(self, dataset_label, *, future_covariates=()):
        return ForecastResult(
            champion=_champion(),
            timestamps=(datetime(2024, 3, 1), datetime(2024, 3, 1, 1)),
            predictions=(10.0, 12.0),
        )


def test_explicit_forecast_endpoint_returns_predictions_and_model_metadata() -> None:
    service = FakeService()
    client = TestClient(create_app(service=service))
    history = [
        {
            "timestamp": f"2024-03-01T0{hour}:00:00",
            "values": {"Debi": float(hour)},
        }
        for hour in range(4)
    ]

    response = client.post(
        "/v1/forecasts/station",
        json={"history": history, "future_covariates": []},
    )

    assert response.status_code == 200
    assert response.json()["predictions"] == [
        {"timestamp": "2024-03-01T04:00:00", "value": 10.0},
        {"timestamp": "2024-03-01T05:00:00", "value": 12.0},
    ]
    assert response.json()["model"]["model_name"] == "LinearRegression"
    assert response.json()["model"]["aggregate_mape"] == 12.5
    assert service.last_history[-1].values == {"Debi": 3.0}


def test_model_unavailable_maps_to_503() -> None:
    client = TestClient(create_app(service=FakeService()))

    response = client.post(
        "/v1/forecasts/unavailable",
        json={
            "history": [
                {"timestamp": "2024-03-01T00:00:00", "values": {"Debi": 1.0}}
            ]
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "No compatible checkpoint."


def test_models_and_latest_routes_are_exposed() -> None:
    client = TestClient(create_app(service=FakeService()))

    models = client.get("/v1/models")
    latest = client.post("/v1/forecasts/station/latest", json={})

    assert models.status_code == 200
    assert models.json()["datasets"][0]["dataset_label"] == "station"
    assert latest.status_code == 200
    assert len(latest.json()["predictions"]) == 2
