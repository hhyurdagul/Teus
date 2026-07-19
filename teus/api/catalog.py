from __future__ import annotations

import json
import math
import threading
from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from teus.experiments.artifacts import fingerprint_dataframe
from teus.experiments.input_contract import resolve_input_contract
from teus.forecasting import DatasetRegistry


class ModelUnavailableError(LookupError):
    """Raised when no current checkpoint can satisfy a forecast request."""


@dataclass(frozen=True)
class CheckpointRecord:
    dataset_label: str
    data_fingerprint: str
    family: str
    model_name: str
    event_id: str
    forecast_start: datetime
    mape: float
    mape_count: int
    rmse: float
    history: int
    horizon: int
    target_column: str
    required_covariates: tuple[str, ...]
    feature_columns: tuple[str, ...]
    run_id: str
    checkpoint_path: Path

    @property
    def identity(self) -> tuple[object, ...]:
        return (
            self.dataset_label,
            self.data_fingerprint,
            self.family,
            self.model_name,
            self.history,
            self.horizon,
            self.target_column,
            self.feature_columns,
            self.required_covariates,
        )


@dataclass(frozen=True)
class Champion:
    dataset_label: str
    data_fingerprint: str
    family: str
    model_name: str
    event_id: str
    forecast_start: datetime
    history: int
    horizon: int
    target_column: str
    required_covariates: tuple[str, ...]
    feature_columns: tuple[str, ...]
    run_id: str
    checkpoint_path: Path
    aggregate_mape: float
    aggregate_rmse: float
    qualifying_count: int
    event_count: int

    @property
    def input_mode(self) -> str:
        return "multivariate" if self.required_covariates else "univariate"


class ChampionCatalog:
    """Discover and rank promoted checkpoints against current registered data."""

    def __init__(
        self,
        registry: DatasetRegistry,
        checkpoints_dir: str | Path = "checkpoints",
        *,
        horizon: int = 72,
    ) -> None:
        if horizon < 1:
            raise ValueError("horizon must be at least 1.")
        self.registry = registry
        self.checkpoints_dir = Path(checkpoints_dir)
        self.horizon = horizon
        self._lock = threading.RLock()
        self._manifest_signature: tuple[tuple[str, int, int], ...] | None = None
        self._records: tuple[CheckpointRecord, ...] = ()
        self._refresh_errors: tuple[str, ...] = ()
        self._fingerprints: dict[str, tuple[tuple[int, int], str]] = {}

    @property
    def refresh_errors(self) -> tuple[str, ...]:
        with self._lock:
            return self._refresh_errors

    def refresh(self) -> bool:
        """Refresh parsed manifests when their filesystem signature changes."""

        with self._lock:
            signature = self._checkpoint_signature()
            if signature == self._manifest_signature:
                return False
            records: list[CheckpointRecord] = []
            errors: list[str] = []
            for relative_path, _, _ in signature:
                path = self.checkpoints_dir / relative_path
                try:
                    record = self._read_record(path)
                except (OSError, ValueError, TypeError, KeyError) as error:
                    errors.append(f"{relative_path}: {error}")
                    continue
                if record is not None:
                    records.append(record)
            self._records = tuple(records)
            self._refresh_errors = tuple(errors)
            self._manifest_signature = signature
            return True

    def resolve(
        self,
        dataset_label: str,
        *,
        history_fields: Collection[str],
        future_fields: Collection[str],
    ) -> Champion:
        """Return the strongest current champion compatible with supplied fields."""

        self.refresh()
        fingerprint = self.dataset_fingerprint(dataset_label)
        history_set = frozenset(history_fields)
        future_set = frozenset(future_fields)
        grouped: dict[tuple[object, ...], list[CheckpointRecord]] = defaultdict(list)
        with self._lock:
            for record in self._records:
                if (
                    record.dataset_label == dataset_label
                    and record.data_fingerprint == fingerprint
                    and record.horizon == self.horizon
                    and set(record.feature_columns).issubset(history_set)
                    and set(record.required_covariates).issubset(future_set)
                ):
                    grouped[record.identity].append(record)
        if not grouped:
            raise ModelUnavailableError(
                f"No compatible {self.horizon}-hour checkpoint for dataset "
                f"{dataset_label!r} and fingerprint {fingerprint}."
            )

        champions = [self._aggregate(records) for records in grouped.values()]
        maximum_coverage = max(champion.event_count for champion in champions)
        complete = [
            champion
            for champion in champions
            if champion.event_count == maximum_coverage
        ]
        return min(
            complete,
            key=lambda champion: (
                champion.aggregate_mape,
                champion.aggregate_rmse,
                champion.family,
                champion.model_name,
                champion.feature_columns,
                champion.required_covariates,
            ),
        )

    def dataset_fingerprint(self, dataset_label: str) -> str:
        """Return a cached fingerprint, recomputing it when the Parquet file changes."""

        datasets = set(self.registry.list())
        if dataset_label not in datasets:
            raise KeyError(f"Unknown dataset {dataset_label!r}.")
        path = self.registry.root / f"{dataset_label}.parquet"
        stat = path.stat()
        signature = (stat.st_size, stat.st_mtime_ns)
        with self._lock:
            cached = self._fingerprints.get(dataset_label)
            if cached is not None and cached[0] == signature:
                return cached[1]
        fingerprint = fingerprint_dataframe(self.registry.load(dataset_label))
        with self._lock:
            self._fingerprints[dataset_label] = (signature, fingerprint)
        return fingerprint

    def known_fields(self, dataset_label: str) -> frozenset[str]:
        """Return target and covariate fields advertised by current manifests."""

        self.refresh()
        fingerprint = self.dataset_fingerprint(dataset_label)
        with self._lock:
            return frozenset(
                field
                for record in self._records
                if record.dataset_label == dataset_label
                and record.data_fingerprint == fingerprint
                and record.horizon == self.horizon
                for field in record.feature_columns
            )

    def describe(
        self, dataset_label: str | None = None
    ) -> tuple[dict[str, object], ...]:
        """Describe current champions for registered datasets and input contracts."""

        self.refresh()
        available = self.registry.list()
        if dataset_label is not None:
            if dataset_label not in available:
                raise KeyError(f"Unknown dataset {dataset_label!r}.")
            labels = (dataset_label,)
        else:
            labels = available

        descriptions: list[dict[str, object]] = []
        for label in labels:
            fingerprint = self.dataset_fingerprint(label)
            with self._lock:
                matching = [
                    record
                    for record in self._records
                    if record.dataset_label == label
                    and record.data_fingerprint == fingerprint
                    and record.horizon == self.horizon
                ]
            champions = self._champions_by_contract(matching)
            descriptions.append(
                {
                    "dataset_label": label,
                    "data_fingerprint": fingerprint,
                    "status": "ready" if champions else "unavailable",
                    "champions": tuple(champions),
                }
            )
        return tuple(descriptions)

    def _checkpoint_signature(self) -> tuple[tuple[str, int, int], ...]:
        if not self.checkpoints_dir.is_dir():
            return ()
        signature: list[tuple[str, int, int]] = []
        for path in sorted(self.checkpoints_dir.rglob("manifest.json")):
            stat = path.stat()
            signature.append(
                (
                    path.relative_to(self.checkpoints_dir).as_posix(),
                    stat.st_size,
                    stat.st_mtime_ns,
                )
            )
        return tuple(signature)

    def _read_record(self, path: Path) -> CheckpointRecord | None:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("checkpoint_kind") != "best_model":
            return None
        contract = resolve_input_contract(manifest)
        dataset = manifest["dataset"]
        mape = float(manifest["event_mape"])
        mape_count = int(manifest["event_mape_count"])
        rmse = float(manifest["event_rmse"])
        if not math.isfinite(mape) or mape_count <= 0 or not math.isfinite(rmse):
            raise ValueError("Checkpoint metrics must be finite with mape_count > 0.")
        forecast_start = datetime.fromisoformat(str(manifest["forecast_start"]))
        return CheckpointRecord(
            dataset_label=str(dataset["label"]),
            data_fingerprint=str(dataset["fingerprint"]),
            family=str(manifest["family"]),
            model_name=str(manifest["model_name"]),
            event_id=str(manifest["event_id"]),
            forecast_start=forecast_start,
            mape=mape,
            mape_count=mape_count,
            rmse=rmse,
            history=int(manifest["history"]),
            horizon=int(manifest["horizon"]),
            target_column=str(contract["target_column"]),
            required_covariates=tuple(contract["required_covariates"]),
            feature_columns=tuple(contract["feature_columns"]),
            run_id=str(manifest["run_id"]),
            checkpoint_path=path.parent,
        )

    @staticmethod
    def _aggregate(records: list[CheckpointRecord]) -> Champion:
        newest = max(
            records,
            key=lambda record: (record.forecast_start, record.checkpoint_path.as_posix()),
        )
        qualifying_count = sum(record.mape_count for record in records)
        aggregate_mape = (
            sum(record.mape * record.mape_count for record in records)
            / qualifying_count
        )
        aggregate_rmse = sum(record.rmse for record in records) / len(records)
        return Champion(
            dataset_label=newest.dataset_label,
            data_fingerprint=newest.data_fingerprint,
            family=newest.family,
            model_name=newest.model_name,
            event_id=newest.event_id,
            forecast_start=newest.forecast_start,
            history=newest.history,
            horizon=newest.horizon,
            target_column=newest.target_column,
            required_covariates=newest.required_covariates,
            feature_columns=newest.feature_columns,
            run_id=newest.run_id,
            checkpoint_path=newest.checkpoint_path,
            aggregate_mape=aggregate_mape,
            aggregate_rmse=aggregate_rmse,
            qualifying_count=qualifying_count,
            event_count=len({record.event_id for record in records}),
        )

    @classmethod
    def _champions_by_contract(
        cls, records: list[CheckpointRecord]
    ) -> list[Champion]:
        identities: dict[tuple[object, ...], list[CheckpointRecord]] = defaultdict(list)
        for record in records:
            identities[record.identity].append(record)
        contracts: dict[tuple[object, ...], list[Champion]] = defaultdict(list)
        for identity_records in identities.values():
            champion = cls._aggregate(identity_records)
            contract_key = (
                champion.history,
                champion.horizon,
                champion.target_column,
                champion.feature_columns,
                champion.required_covariates,
            )
            contracts[contract_key].append(champion)

        selected: list[Champion] = []
        for candidates in contracts.values():
            maximum_coverage = max(candidate.event_count for candidate in candidates)
            selected.append(
                min(
                    (
                        candidate
                        for candidate in candidates
                        if candidate.event_count == maximum_coverage
                    ),
                    key=lambda candidate: (
                        candidate.aggregate_mape,
                        candidate.aggregate_rmse,
                        candidate.family,
                        candidate.model_name,
                    ),
                )
            )
        return sorted(
            selected,
            key=lambda champion: (
                champion.input_mode,
                champion.required_covariates,
                champion.model_name,
            ),
        )
