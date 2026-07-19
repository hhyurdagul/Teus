from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from teus.forecasting import DatasetRegistry

from .catalog import Champion, ChampionCatalog, ModelUnavailableError
from .schemas import ForecastRequest, LatestForecastRequest
from .service import ForecastInputError, ForecastResult, ForecastService


def _champion_payload(champion: Champion) -> dict[str, Any]:
    return {
        "family": champion.family,
        "model_name": champion.model_name,
        "run_id": champion.run_id,
        "event_id": champion.event_id,
        "forecast_start": champion.forecast_start.isoformat(),
        "history": champion.history,
        "horizon": champion.horizon,
        "input_mode": champion.input_mode,
        "target_column": champion.target_column,
        "required_covariates": list(champion.required_covariates),
        "feature_columns": list(champion.feature_columns),
        "aggregate_mape": champion.aggregate_mape,
        "aggregate_rmse": champion.aggregate_rmse,
        "qualifying_count": champion.qualifying_count,
        "event_count": champion.event_count,
        "data_fingerprint": champion.data_fingerprint,
    }


def _forecast_payload(result: ForecastResult) -> dict[str, Any]:
    return {
        "dataset_label": result.champion.dataset_label,
        "generated_at": datetime.now(UTC).isoformat(),
        "predictions": [
            {"timestamp": timestamp.isoformat(), "value": value}
            for timestamp, value in zip(
                result.timestamps, result.predictions, strict=True
            )
        ],
        "model": _champion_payload(result.champion),
    }


def _status_payload(
    descriptions: tuple[dict[str, object], ...],
    service: ForecastService,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for description in descriptions:
        row = dict(description)
        row["champions"] = [
            _champion_payload(champion) for champion in description["champions"]
        ]
        runtime_error = service.runtime_errors.get(str(description["dataset_label"]))
        if runtime_error is not None:
            row["refresh_error"] = runtime_error
        rows.append(row)
    return rows


def create_app(
    *,
    data_dir: str | Path | None = None,
    checkpoints_dir: str | Path | None = None,
    horizon: int | None = None,
    catalog: ChampionCatalog | None = None,
    service: ForecastService | None = None,
) -> FastAPI:
    """Create a configured API without loading model weights at startup."""

    if service is None:
        if catalog is None:
            resolved_data_dir = Path(
                data_dir or os.getenv("TEUS_DATA_DIR", "data/overprocessed")
            )
            resolved_checkpoints_dir = Path(
                checkpoints_dir or os.getenv("TEUS_CHECKPOINTS_DIR", "checkpoints")
            )
            resolved_horizon = horizon or int(
                os.getenv("TEUS_SERVING_HORIZON", "72")
            )
            catalog = ChampionCatalog(
                DatasetRegistry(resolved_data_dir),
                resolved_checkpoints_dir,
                horizon=resolved_horizon,
            )
        service = ForecastService(catalog)
    elif catalog is None:
        catalog = service.catalog

    app = FastAPI(
        title="Teus Forecast API",
        version="1.0.0",
        description="Dynamic best-checkpoint discharge forecasting.",
    )
    app.state.catalog = catalog
    app.state.forecast_service = service

    @app.exception_handler(KeyError)
    async def handle_unknown_dataset(_, error: KeyError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": error.args[0]})

    @app.exception_handler(ForecastInputError)
    async def handle_bad_forecast_input(
        _, error: ForecastInputError
    ) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(error)})

    @app.exception_handler(ModelUnavailableError)
    async def handle_unavailable_model(
        _, error: ModelUnavailableError
    ) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @app.get("/health")
    def health() -> dict[str, Any]:
        try:
            descriptions = catalog.describe()
            ready = sum(row["status"] == "ready" for row in descriptions)
            unavailable = len(descriptions) - ready
            return {
                "status": "ok",
                "catalog_errors": list(catalog.refresh_errors),
                "models": {"ready": ready, "unavailable": unavailable},
            }
        except Exception as error:
            return {
                "status": "degraded",
                "catalog_errors": [str(error)],
                "models": {"ready": 0, "unavailable": 0},
            }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {"datasets": _status_payload(catalog.describe(), service)}

    @app.get("/v1/models/{dataset_label}")
    def get_models(dataset_label: str) -> dict[str, Any]:
        return _status_payload(catalog.describe(dataset_label), service)[0]

    @app.post("/v1/forecasts/{dataset_label}")
    def forecast(dataset_label: str, payload: ForecastRequest) -> dict[str, Any]:
        result = service.forecast(
            dataset_label,
            history=tuple(record.to_domain() for record in payload.history),
            future_covariates=tuple(
                record.to_domain() for record in payload.future_covariates
            ),
        )
        return _forecast_payload(result)

    @app.post("/v1/forecasts/{dataset_label}/latest")
    def forecast_latest(
        dataset_label: str, payload: LatestForecastRequest | None = None
    ) -> dict[str, Any]:
        request = payload or LatestForecastRequest()
        result = service.forecast_latest(
            dataset_label,
            future_covariates=tuple(
                record.to_domain() for record in request.future_covariates
            ),
        )
        return _forecast_payload(result)

    return app


app = create_app()


def main() -> None:
    uvicorn.run(
        "teus.api.app:app",
        host=os.getenv("TEUS_API_HOST", "127.0.0.1"),
        port=int(os.getenv("TEUS_API_PORT", "8000")),
    )
