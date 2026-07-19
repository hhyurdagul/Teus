from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from teus.experiments.artifacts import ArtifactConfig, ArtifactStore
from teus.forecasting import TimesFMForecast, recursive_forecast

from .catalog import Champion, ChampionCatalog, ModelUnavailableError


class ForecastInputError(ValueError):
    """Raised when timestamped forecast input violates a model contract."""


@dataclass(frozen=True)
class SeriesRecord:
    timestamp: datetime
    values: Mapping[str, float]


@dataclass(frozen=True)
class ForecastResult:
    champion: Champion
    timestamps: tuple[datetime, ...]
    predictions: tuple[float, ...]


class ForecastService:
    """Validate inputs, load champions atomically, and run family-specific inference."""

    def __init__(
        self,
        catalog: ChampionCatalog,
        *,
        checkpoint_loader: Callable[[Path], object] | None = None,
    ) -> None:
        self.catalog = catalog
        store = ArtifactStore(ArtifactConfig(checkpoints_dir=catalog.checkpoints_dir))
        self._checkpoint_loader = checkpoint_loader or store.load_checkpoint
        self._lock = threading.RLock()
        self._loaded: dict[Path, object] = {}
        self._active: dict[
            tuple[str, str, frozenset[str], frozenset[str]], tuple[Champion, object]
        ] = {}
        self.runtime_errors: dict[str, str] = {}

    def forecast(
        self,
        dataset_label: str,
        *,
        history: Sequence[SeriesRecord],
        future_covariates: Sequence[SeriesRecord] = (),
    ) -> ForecastResult:
        history_fields = self._validate_records(history, scope="history")
        future_fields = (
            self._validate_records(future_covariates, scope="future covariates")
            if future_covariates
            else frozenset()
        )
        known_fields = self.catalog.known_fields(dataset_label)
        unknown = (history_fields | future_fields) - known_fields
        if unknown:
            raise ForecastInputError(
                f"Unknown value fields for {dataset_label!r}: {sorted(unknown)}."
            )
        champion = self.catalog.resolve(
            dataset_label,
            history_fields=history_fields,
            future_fields=future_fields,
        )
        if len(history) < champion.history:
            raise ForecastInputError(
                f"Model requires at least {champion.history} history records; "
                f"received {len(history)}."
            )
        selected_history = tuple(history[-champion.history :])
        self._validate_continuity(selected_history, scope="history")

        if future_covariates:
            if len(future_covariates) != champion.horizon:
                raise ForecastInputError(
                    f"Future covariates must contain exactly {champion.horizon} "
                    f"records; received {len(future_covariates)}."
                )
            selected_future = tuple(future_covariates)
            self._validate_continuity(selected_future, scope="future covariates")
            if selected_future[0].timestamp != selected_history[
                -1
            ].timestamp + timedelta(hours=1):
                raise ForecastInputError(
                    "Future covariates must begin one hour after history."
                )
            future_times = tuple(record.timestamp for record in selected_future)
        else:
            if champion.required_covariates:
                raise ForecastInputError(
                    "Future covariates are required by the selected model."
                )
            selected_future = ()
            future_times = tuple(
                selected_history[-1].timestamp + timedelta(hours=step)
                for step in range(1, champion.horizon + 1)
            )

        model, active_champion = self._load_champion(
            champion,
            history_fields=history_fields,
            future_fields=future_fields,
        )
        history_values = np.asarray(
            [
                [record.values[column] for column in active_champion.feature_columns]
                for record in selected_history[-active_champion.history :]
            ],
            dtype=np.float64,
        )
        future_values = (
            np.asarray(
                [
                    [
                        record.values[column]
                        for column in active_champion.required_covariates
                    ]
                    for record in selected_future
                ],
                dtype=np.float64,
            )
            if active_champion.required_covariates
            else None
        )
        if active_champion.family == "ml":
            predicted = recursive_forecast(
                model,
                history_values,
                active_champion.horizon,
                future_covariates=future_values,
            )
        elif active_champion.family == "torch":
            predicted = model.forecast(
                history_values,
                future_values,
                history_times=np.asarray(
                    [
                        record.timestamp
                        for record in selected_history[-active_champion.history :]
                    ]
                ),
                future_times=np.asarray(future_times),
            )
        elif active_champion.family == "pretrained":
            forecast = model.forecast(history_values, future_values)
            if not isinstance(forecast, TimesFMForecast):
                raise RuntimeError("Pretrained model did not return a TimesFMForecast.")
            predicted = forecast.point
        else:
            raise ModelUnavailableError(
                f"Unsupported checkpoint family {active_champion.family!r}."
            )
        predicted_array = np.asarray(predicted, dtype=np.float64).reshape(-1)
        if (
            predicted_array.shape != (active_champion.horizon,)
            or not np.isfinite(predicted_array).all()
        ):
            raise RuntimeError(
                f"Model returned invalid forecast shape or values: "
                f"{predicted_array.shape}."
            )
        return ForecastResult(
            champion=active_champion,
            timestamps=future_times,
            predictions=tuple(float(value) for value in predicted_array),
        )

    def forecast_latest(
        self,
        dataset_label: str,
        *,
        future_covariates: Sequence[SeriesRecord] = (),
    ) -> ForecastResult:
        data = self.catalog.registry.load(dataset_label)
        time_column = "Tarih"
        if time_column not in data.columns:
            raise ForecastInputError(
                f"Registered dataset {dataset_label!r} has no {time_column!r} column."
            )
        dataset_fields = frozenset(data.columns) - {time_column}
        known_fields = self.catalog.known_fields(dataset_label)
        history_fields = dataset_fields & known_fields
        future_fields = (
            self._validate_records(future_covariates, scope="future covariates")
            if future_covariates
            else frozenset()
        )
        champion = self.catalog.resolve(
            dataset_label,
            history_fields=history_fields,
            future_fields=future_fields,
        )
        if data.height < champion.history:
            raise ForecastInputError(
                f"Dataset contains {data.height} rows but model requires "
                f"{champion.history}."
            )
        history = tuple(
            SeriesRecord(
                timestamp=row[time_column],
                values={column: float(row[column]) for column in history_fields},
            )
            for row in data.tail(champion.history).iter_rows(named=True)
        )
        return self.forecast(
            dataset_label,
            history=history,
            future_covariates=future_covariates,
        )

    def _load_champion(
        self,
        champion: Champion,
        *,
        history_fields: frozenset[str],
        future_fields: frozenset[str],
    ) -> tuple[object, Champion]:
        key = (
            champion.dataset_label,
            champion.data_fingerprint,
            history_fields,
            future_fields,
        )
        with self._lock:
            active = self._active.get(key)
            if (
                active is not None
                and active[0].checkpoint_path == champion.checkpoint_path
            ):
                return active[1], active[0]
            try:
                model = self._loaded.get(champion.checkpoint_path)
                if model is None:
                    model = self._checkpoint_loader(champion.checkpoint_path)
                    self._validate_loaded_model(model, champion)
                    self._loaded[champion.checkpoint_path] = model
            except Exception as error:
                self.runtime_errors[champion.dataset_label] = str(error)
                if active is not None:
                    return active[1], active[0]
                raise ModelUnavailableError(
                    f"Unable to load champion for {champion.dataset_label!r}: {error}"
                ) from error
            self._active[key] = (champion, model)
            self.runtime_errors.pop(champion.dataset_label, None)
            return model, champion

    @staticmethod
    def _validate_loaded_model(model: object, champion: Champion) -> None:
        if champion.family == "ml":
            if not callable(getattr(model, "predict", None)):
                raise TypeError("ML checkpoint does not provide predict().")
            return
        if champion.family in {"torch", "pretrained"}:
            if not callable(getattr(model, "forecast", None)):
                raise TypeError(
                    f"{champion.family.capitalize()} checkpoint does not provide "
                    "forecast()."
                )
            for name, expected in (
                ("history", champion.history),
                ("horizon", champion.horizon),
                ("feature_columns", champion.feature_columns),
            ):
                if getattr(model, name, expected) != expected:
                    raise ValueError(
                        f"{champion.family.capitalize()} checkpoint {name} does "
                        "not match its manifest."
                    )
            return
        raise ValueError(f"Unknown checkpoint family {champion.family!r}.")

    @staticmethod
    def _validate_records(
        records: Sequence[SeriesRecord], *, scope: str
    ) -> frozenset[str]:
        if not records:
            raise ForecastInputError(f"{scope.capitalize()} must not be empty.")
        expected_fields = frozenset(records[0].values)
        if not expected_fields:
            raise ForecastInputError(f"{scope.capitalize()} values must not be empty.")
        for record in records:
            if record.timestamp.tzinfo is not None:
                raise ForecastInputError(
                    f"{scope.capitalize()} timestamps must be timezone-naive."
                )
            if frozenset(record.values) != expected_fields:
                raise ForecastInputError(
                    f"{scope.capitalize()} records must use consistent value fields."
                )
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in record.values.values()
            ):
                raise ForecastInputError(
                    f"{scope.capitalize()} values must be finite numbers."
                )
            if "Yagis" in record.values and float(record.values["Yagis"]) < 0:
                raise ForecastInputError("Rainfall values must be non-negative.")
        return expected_fields

    @staticmethod
    def _validate_continuity(records: Sequence[SeriesRecord], *, scope: str) -> None:
        if any(
            current.timestamp - previous.timestamp != timedelta(hours=1)
            for previous, current in zip(records, records[1:], strict=False)
        ):
            raise ForecastInputError(
                f"{scope.capitalize()} timestamps must be sorted, unique, and "
                "continuous hourly values."
            )
