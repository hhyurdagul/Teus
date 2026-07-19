from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

import numpy as np
import polars as pl
import torch
from joblib import dump as joblib_dump
from joblib import load as joblib_load
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from teus.forecasting.model_registry import TorchModelSpec
from teus.forecasting.torch_models import build_torch_model

from .input_contract import make_input_contract, resolve_input_contract
from .reporting import write_checkpoint_dashboard, write_run_report
from .torch_preprocessing import (
    CALENDAR_COLUMNS,
    PooledPreprocessingState,
    TorchPreprocessingState,
)


@dataclass(frozen=True)
class ArtifactConfig:
    """Filesystem locations and dataset label used for experiment artifacts."""

    runs_dir: Path = Path("runs")
    checkpoints_dir: Path = Path("checkpoints")
    dataset_label: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "runs_dir", Path(self.runs_dir))
        object.__setattr__(self, "checkpoints_dir", Path(self.checkpoints_dir))
        if self.dataset_label is not None and not self.dataset_label.strip():
            raise ValueError("dataset_label must not be empty.")


@dataclass(frozen=True)
class RunArtifacts:
    """Paths created while archiving and promoting one experiment run."""

    run_id: str
    run_dir: Path
    promoted_checkpoints: tuple[Path, ...] = ()
    comparison_paths: tuple[Path, ...] = ()
    report_path: Path | None = None
    checkpoint_dashboard_path: Path | None = None


def fingerprint_dataframe(data: pl.DataFrame) -> str:
    """Return a deterministic SHA-256 fingerprint of schema and ordered rows."""

    if not isinstance(data, pl.DataFrame):
        raise TypeError("data must be a Polars DataFrame.")
    buffer = io.BytesIO()
    data.write_ipc(buffer, compression="uncompressed")
    digest = hashlib.sha256()
    digest.update(b"teus-dataframe-v1\0")
    digest.update(buffer.getvalue())
    return digest.hexdigest()


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    slug = re.sub(r"-+", "-", slug).strip("-._")
    return slug or "dataset"


class ArtifactStore:
    """Filesystem-backed archive and promoted-checkpoint store."""

    def __init__(self, config: ArtifactConfig = ArtifactConfig()) -> None:
        self.config = config

    def prepare(self) -> None:
        """Create and verify writable artifact roots."""

        for root in (self.config.runs_dir, self.config.checkpoints_dir):
            root.mkdir(parents=True, exist_ok=True)
            probe = root / f".teus-write-test-{uuid4().hex}"
            try:
                probe.write_bytes(b"teus")
            finally:
                probe.unlink(missing_ok=True)

    def dataset_scope(self, data_fingerprint: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{64}", data_fingerprint):
            raise ValueError("data_fingerprint must be a lowercase SHA-256 digest.")
        label = _slug(self.config.dataset_label or "dataset")
        return f"{label}-{data_fingerprint[:12]}"

    def write_model(
        self,
        model: object,
        directory: str | Path,
        *,
        metadata: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """Serialize one fitted model and return its checkpoint manifest."""

        from .torch_training import FittedTorchModel

        target = Path(directory)
        target.mkdir(parents=True, exist_ok=False)
        if isinstance(model, FittedTorchModel):
            weights_path = target / "weights.pt"
            torch.save(model.module.state_dict(), weights_path)
            manifest: dict[str, object] = {
                "format_version": 1,
                "family": "torch",
                "model_name": model.spec.name,
                "weights_file": weights_path.name,
                "spec": asdict(model.spec),
                "history": model.history,
                "horizon": model.horizon,
                "feature_columns": list(model.feature_columns),
                "scaler": {
                    "means": model.stats.means.tolist(),
                    "scales": model.stats.scales.tolist(),
                },
                "preprocessing": {
                    "feature_columns": list(model.preprocessing.feature_columns),
                    "log1p_columns": list(model.preprocessing.log1p_columns),
                    "calendar_features": model.preprocessing.calendar_features,
                    "calendar_columns": (
                        list(CALENDAR_COLUMNS)
                        if model.preprocessing.calendar_features
                        else []
                    ),
                    "means": model.preprocessing.means.tolist(),
                    "scales": model.preprocessing.scales.tolist(),
                },
                "training_history": [asdict(epoch) for epoch in model.training_history],
                "mixed_precision_used": model.mixed_precision_used,
            }
            if model.pooled is not None:
                manifest["pooled"] = {
                    "stations": list(model.pooled.stations),
                    "target_station": model.pooled.target_station,
                    "training_windows": model.pooled.training_windows,
                    "validation_windows": model.pooled.validation_windows,
                    "states": {
                        station: {
                            "log1p_columns": list(state.log1p_columns),
                            "calendar_features": state.calendar_features,
                            "means": state.means.tolist(),
                            "scales": state.scales.tolist(),
                        }
                        for station, state in model.pooled.states.items()
                    },
                }
        else:
            model_path = target / "model.joblib"
            joblib_dump(model, model_path)
            manifest = {
                "format_version": 1,
                "family": "ml",
                "model_name": type(model).__name__,
                "model_file": model_path.name,
            }
        if metadata:
            manifest.update(metadata)
        self._write_json(target / "manifest.json", manifest)
        return manifest

    def load_checkpoint(self, path: str | Path) -> object:
        """Load a trusted local sklearn or Torch checkpoint."""

        from .torch_training import (
            FittedTorchModel,
            StandardizationStats,
            TrainingEpoch,
        )

        supplied = Path(path)
        manifest_path = supplied / "manifest.json" if supplied.is_dir() else supplied
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Checkpoint manifest not found: {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            family = manifest["family"]
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise ValueError(
                f"Malformed checkpoint manifest: {manifest_path}"
            ) from error

        root = manifest_path.parent
        if family == "ml":
            model_path = root / str(manifest.get("model_file", ""))
            if not model_path.is_file():
                raise FileNotFoundError(f"Checkpoint model not found: {model_path}")
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Setting the shape on a NumPy array has been deprecated.*",
                    category=DeprecationWarning,
                    module="joblib.numpy_pickle",
                )
                return joblib_load(model_path)
        if family != "torch":
            raise ValueError(f"Unknown checkpoint family {family!r}: {manifest_path}")

        try:
            spec = TorchModelSpec(**manifest["spec"])
            history = int(manifest["history"])
            horizon = int(manifest["horizon"])
            feature_columns = tuple(manifest["feature_columns"])
            scaler = manifest["scaler"]
            preprocessing_manifest = manifest.get("preprocessing")
            if preprocessing_manifest is None:
                preprocessing = TorchPreprocessingState(
                    feature_columns=feature_columns,
                    log1p_columns=(),
                    calendar_features=False,
                    means=scaler["means"],
                    scales=scaler["scales"],
                )
            else:
                preprocessing = TorchPreprocessingState(
                    feature_columns=tuple(preprocessing_manifest["feature_columns"]),
                    log1p_columns=tuple(
                        preprocessing_manifest.get("log1p_columns", ())
                    ),
                    calendar_features=bool(
                        preprocessing_manifest.get("calendar_features", False)
                    ),
                    means=preprocessing_manifest["means"],
                    scales=preprocessing_manifest["scales"],
                )
                if preprocessing.feature_columns != feature_columns:
                    raise ValueError(
                        "Checkpoint preprocessing columns do not match feature_columns."
                    )
            stats = StandardizationStats(
                means=preprocessing.means,
                scales=preprocessing.scales,
            )
            pooled_manifest = manifest.get("pooled")
            if pooled_manifest is None:
                pooled = None
            else:
                pooled = PooledPreprocessingState(
                    stations=tuple(pooled_manifest["stations"]),
                    states={
                        station: TorchPreprocessingState(
                            feature_columns=feature_columns,
                            log1p_columns=tuple(state.get("log1p_columns", ())),
                            calendar_features=bool(
                                state.get("calendar_features", False)
                            ),
                            means=state["means"],
                            scales=state["scales"],
                        )
                        for station, state in pooled_manifest["states"].items()
                    },
                    target_station=str(pooled_manifest["target_station"]),
                    training_windows={
                        station: int(count)
                        for station, count in pooled_manifest.get(
                            "training_windows", {}
                        ).items()
                    },
                    validation_windows={
                        station: int(count)
                        for station, count in pooled_manifest.get(
                            "validation_windows", {}
                        ).items()
                    },
                )
            training_history = tuple(
                TrainingEpoch(**epoch) for epoch in manifest.get("training_history", ())
            )
            weights_path = root / manifest["weights_file"]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Malformed Torch checkpoint: {manifest_path}") from error
        if not weights_path.is_file():
            raise FileNotFoundError(f"Checkpoint weights not found: {weights_path}")

        station_count = pooled.station_count if pooled is not None else 0
        module = build_torch_model(
            spec,
            history=history,
            horizon=horizon,
            feature_count=preprocessing.model_feature_count + station_count,
            covariate_count=preprocessing.model_feature_count - 1 + station_count,
        )
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        module.load_state_dict(state)
        return FittedTorchModel(
            module=module,
            spec=spec,
            stats=stats,
            history=history,
            horizon=horizon,
            feature_columns=feature_columns,
            preprocessing=preprocessing,
            training_history=training_history,
            mixed_precision_used=bool(manifest.get("mixed_precision_used", False)),
            pooled=pooled,
        )

    def archive_run(
        self,
        *,
        result: object,
        data: pl.DataFrame,
        family: str,
        model_name: str,
        model_hyperparameters: Mapping[str, object],
        training_hyperparameters: Mapping[str, object] | None,
        run_parameters: Mapping[str, object],
    ) -> RunArtifacts:
        """Persist a complete successful experiment run atomically."""

        run_id = self.create_run_id()
        final_dir = self.config.runs_dir / run_id
        staging_dir = self.config.runs_dir / f".{run_id}.tmp-{uuid4().hex}"
        data_fingerprint = fingerprint_dataframe(data)
        scope = self.dataset_scope(data_fingerprint)
        input_contract = make_input_contract(
            target_column=str(run_parameters["target_col"]),
            required_covariates=tuple(run_parameters["covariate_cols"]),
        )
        try:
            staging_dir.mkdir(parents=True, exist_ok=False)
            result.events.write_parquet(staging_dir / "events.parquet")
            result.events.write_csv(staging_dir / "events.csv")
            result.predictions.write_parquet(staging_dir / "predictions.parquet")
            result.predictions.write_csv(staging_dir / "predictions.csv")
            result.metrics.write_parquet(staging_dir / "metrics.parquet")
            result.metrics.write_csv(staging_dir / "metrics.csv")
            self._plot_metrics(result.metrics, staging_dir / "metrics.png")

            event_manifests: list[dict[str, object]] = []
            for event, fitted in zip(
                result.events.iter_rows(named=True), result.models, strict=True
            ):
                backtest_id = int(event["backtest_id"])
                event_id = self._event_id(event)
                event_predictions = result.predictions.filter(
                    pl.col("backtest_id") == backtest_id
                )
                event_metric = result.metrics.filter(
                    (pl.col("scope") == "event")
                    & (pl.col("backtest_id") == backtest_id)
                ).row(0, named=True)

                event_dir = staging_dir / "events" / event_id
                event_dir.mkdir(parents=True, exist_ok=False)
                self._plot_forecast(
                    event_predictions,
                    time_col=str(run_parameters["time_col"]),
                    model_label=f"{family.upper()}: {model_name}",
                    destination=event_dir / "forecast.png",
                )
                model_relative = Path("models") / event_id
                model_metadata = {
                    "model_name": model_name,
                    "run_id": run_id,
                    "event_id": event_id,
                    "event_rmse": float(event_metric["rmse"]),
                    "event_mape": event_metric["mape"],
                    "event_mape_count": int(event_metric["mape_count"]),
                    "event_discharge_threshold": float(
                        event_metric["discharge_threshold"]
                    ),
                    "input_contract": input_contract,
                    "dataset_scope": scope,
                }
                self.write_model(
                    fitted,
                    staging_dir / model_relative,
                    metadata=model_metadata,
                )
                training_artifacts: dict[str, Path] = {}
                training_history = tuple(getattr(fitted, "training_history", ()))
                if training_history:
                    training_frame = pl.DataFrame(
                        [asdict(epoch) for epoch in training_history]
                    )
                    history_parquet = (
                        Path("events") / event_id / "training_history.parquet"
                    )
                    history_csv = Path("events") / event_id / "training_history.csv"
                    training_plot = Path("events") / event_id / "training.png"
                    training_frame.write_parquet(staging_dir / history_parquet)
                    training_frame.write_csv(staging_dir / history_csv)
                    self._plot_training_history(
                        training_frame,
                        staging_dir / training_plot,
                    )
                    training_artifacts = {
                        "training_history_parquet": history_parquet,
                        "training_history_csv": history_csv,
                        "training_plot": training_plot,
                    }
                event_manifests.append(
                    {
                        "event_id": event_id,
                        "backtest_id": backtest_id,
                        "peak_time": event["peak_time"],
                        "forecast_start": event["forecast_start"],
                        "forecast_end": event["forecast_end"],
                        "rmse": float(event_metric["rmse"]),
                        "mape": event_metric["mape"],
                        "mape_count": int(event_metric["mape_count"]),
                        "discharge_threshold": float(
                            event_metric["discharge_threshold"]
                        ),
                        "model_path": model_relative,
                        "forecast_plot": Path("events") / event_id / "forecast.png",
                        **training_artifacts,
                    }
                )

            manifest = {
                "format_version": 1,
                "run_id": run_id,
                "created_at": datetime.now(UTC),
                "family": family,
                "model_name": model_name,
                "history": int(run_parameters["history"]),
                "horizon": int(run_parameters["horizon"]),
                "input_contract": input_contract,
                "dataset": {
                    "label": self.config.dataset_label,
                    "fingerprint": data_fingerprint,
                    "scope": scope,
                },
                "run_parameters": dict(run_parameters),
                "model_hyperparameters": dict(model_hyperparameters),
                "training_hyperparameters": (
                    dict(training_hyperparameters)
                    if training_hyperparameters is not None
                    else None
                ),
                "environment": self._environment_metadata(),
                "events": event_manifests,
                "tables": {
                    "events": "events.parquet",
                    "predictions": "predictions.parquet",
                    "metrics": "metrics.parquet",
                },
                "report": "report.html",
            }
            safe_manifest = self._json_safe(manifest)
            self._write_json(staging_dir / "manifest.json", safe_manifest)
            write_run_report(
                staging_dir,
                manifest=safe_manifest,
                events=result.events,
                predictions=result.predictions,
                metrics=result.metrics,
            )
            staging_dir.replace(final_dir)
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise
        archived = RunArtifacts(run_id=run_id, run_dir=final_dir)
        promoted, comparisons = self.promote_run(archived)
        dashboard_path = self.refresh_checkpoint_dashboard()
        return RunArtifacts(
            run_id=run_id,
            run_dir=final_dir,
            promoted_checkpoints=promoted,
            comparison_paths=comparisons,
            report_path=final_dir / "report.html",
            checkpoint_dashboard_path=dashboard_path,
        )

    def refresh_checkpoint_dashboard(self) -> Path:
        """Rebuild the single HTML index for every current best checkpoint."""

        return write_checkpoint_dashboard(self.config.checkpoints_dir)

    def promote_run(
        self, artifacts: RunArtifacts
    ) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
        """Promote per-event MAPE/RMSE improvements and refresh comparisons."""

        run_manifest_path = artifacts.run_dir / "manifest.json"
        try:
            run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
            predictions = pl.read_parquet(artifacts.run_dir / "predictions.parquet")
            dataset = run_manifest["dataset"]
            run_parameters = run_manifest["run_parameters"]
            events = run_manifest["events"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
            raise ValueError(f"Malformed run archive: {artifacts.run_dir}") from error

        promoted: list[Path] = []
        comparison_paths: list[Path] = []
        checkpoint_scope = self._checkpoint_scope(run_manifest)
        base = (
            self.config.checkpoints_dir
            / checkpoint_scope
            / f"h{run_manifest['history']}_f{run_manifest['horizon']}"
        )
        for event in events:
            event_root = base / str(event["event_id"])
            identity = _slug(f"{run_manifest['family']}-{run_manifest['model_name']}")
            checkpoint_dir = event_root / identity
            candidate_rmse = float(event["rmse"])
            candidate_mape = event.get("mape")
            candidate_mape_count = int(event.get("mape_count", 0))
            if (
                candidate_mape is None
                or not np.isfinite(float(candidate_mape))
                or candidate_mape_count <= 0
            ):
                continue
            candidate_score = (float(candidate_mape), candidate_rmse)
            existing_score = self._checkpoint_score(checkpoint_dir)
            if existing_score is not None and candidate_score >= existing_score:
                continue

            event_predictions = predictions.filter(
                pl.col("backtest_id") == int(event["backtest_id"])
            )
            source_model = artifacts.run_dir / str(event["model_path"])
            staging = event_root / f".{identity}.tmp-{uuid4().hex}"
            event_root.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copytree(source_model, staging)
                event_predictions.write_parquet(staging / "predictions.parquet")
                checkpoint_manifest_path = staging / "manifest.json"
                checkpoint_manifest = json.loads(
                    checkpoint_manifest_path.read_text(encoding="utf-8")
                )
                checkpoint_manifest.update(
                    {
                        "checkpoint_kind": "best_model",
                        "promoted_at": datetime.now(UTC),
                        "run_id": run_manifest["run_id"],
                        "run_path": artifacts.run_dir,
                        "checkpoint_path": checkpoint_dir,
                        "event_id": event["event_id"],
                        "backtest_id": event["backtest_id"],
                        "peak_time": event["peak_time"],
                        "forecast_start": event["forecast_start"],
                        "forecast_end": event["forecast_end"],
                        "event_rmse": candidate_rmse,
                        "event_mape": event.get("mape"),
                        "event_mape_count": event.get("mape_count", 0),
                        "event_discharge_threshold": event.get("discharge_threshold"),
                        "history": run_manifest["history"],
                        "horizon": run_manifest["horizon"],
                        "dataset": dataset,
                        "run_parameters": run_parameters,
                        "input_contract": resolve_input_contract(run_manifest),
                    }
                )
                self._write_json(
                    checkpoint_manifest_path,
                    self._json_safe(checkpoint_manifest),
                )
                self._atomic_replace_directory(staging, checkpoint_dir)
            except Exception:
                shutil.rmtree(staging, ignore_errors=True)
                raise

            promoted.append(checkpoint_dir)
            comparison_paths.extend(
                self._write_event_comparison(
                    event_root,
                    time_col=str(run_parameters["time_col"]),
                )
            )
        return tuple(promoted), tuple(dict.fromkeys(comparison_paths))

    def list_best(
        self,
        *,
        dataset_label: str | None = None,
        data_fingerprint: str | None = None,
        family: str | None = None,
        model_name: str | None = None,
        event_id: str | None = None,
        history: int | None = None,
        horizon: int | None = None,
        input_mode: str | None = None,
        required_covariates: Sequence[str] | None = None,
    ) -> pl.DataFrame:
        """List promoted checkpoints, optionally filtered by their metadata."""

        rows: list[dict[str, object]] = []
        if not self.config.checkpoints_dir.exists():
            return pl.DataFrame()
        for manifest_path in self.config.checkpoints_dir.rglob("manifest.json"):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if manifest.get("checkpoint_kind") != "best_model":
                continue
            dataset = manifest.get("dataset", {})
            input_contract = resolve_input_contract(manifest)
            row = {
                "dataset_label": dataset.get("label"),
                "data_fingerprint": dataset.get("fingerprint"),
                "family": manifest.get("family"),
                "model_name": manifest.get("model_name"),
                "event_id": manifest.get("event_id"),
                "history": manifest.get("history"),
                "horizon": manifest.get("horizon"),
                "input_mode": input_contract["input_mode"],
                "target_column": input_contract["target_column"],
                "required_covariates": input_contract["required_covariates"],
                "feature_columns": input_contract["feature_columns"],
                "rmse": manifest.get("event_rmse"),
                "mape": manifest.get("event_mape"),
                "mape_count": manifest.get("event_mape_count"),
                "discharge_threshold": manifest.get("event_discharge_threshold"),
                "run_id": manifest.get("run_id"),
                "checkpoint_path": manifest_path.parent.as_posix(),
            }
            filters = {
                "dataset_label": dataset_label,
                "data_fingerprint": data_fingerprint,
                "family": family,
                "model_name": model_name,
                "event_id": event_id,
                "history": history,
                "horizon": horizon,
                "input_mode": input_mode,
            }
            if all(
                value is None or row[key] == value for key, value in filters.items()
            ) and (
                required_covariates is None
                or tuple(row["required_covariates"]) == tuple(required_covariates)
            ):
                rows.append(row)
        return (
            pl.DataFrame(rows).sort(
                ["dataset_label", "event_id", "family", "model_name"],
                nulls_last=True,
            )
            if rows
            else pl.DataFrame()
        )

    def load_best(
        self,
        *,
        model_name: str,
        event_id: str,
        history: int,
        horizon: int,
        dataset_label: str | None = None,
        data_fingerprint: str | None = None,
        family: str | None = None,
        input_mode: str | None = None,
        required_covariates: Sequence[str] | None = None,
    ) -> object:
        """Load one unambiguous promoted checkpoint selected by metadata."""

        matches = self.list_best(
            dataset_label=dataset_label,
            data_fingerprint=data_fingerprint,
            family=family,
            model_name=model_name,
            event_id=event_id,
            history=history,
            horizon=horizon,
            input_mode=input_mode,
            required_covariates=required_covariates,
        )
        if matches.is_empty():
            raise KeyError("No best checkpoint matches the requested metadata.")
        if matches.height > 1:
            raise ValueError(
                "Best checkpoint selection is ambiguous; provide dataset_label, "
                "data_fingerprint, family, input_mode, or required_covariates."
            )
        return self.load_checkpoint(matches[0, "checkpoint_path"])

    @staticmethod
    def _checkpoint_score(
        checkpoint_dir: Path,
    ) -> tuple[float, float] | None:
        manifest_path = checkpoint_dir / "manifest.json"
        if not manifest_path.is_file():
            return None
        try:
            manifest = json.loads(manifest_path.read_text())
            rmse = float(manifest["event_rmse"])
            mape = manifest.get("event_mape")
            mape_count = int(manifest.get("event_mape_count", 0))
            if mape is None or not np.isfinite(float(mape)) or mape_count <= 0:
                return (float("inf"), rmse)
            return (float(mape), rmse)
        except (
            OSError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ValueError(f"Malformed best checkpoint: {checkpoint_dir}") from error

    @staticmethod
    def _checkpoint_scope(run_manifest: Mapping[str, object]) -> str:
        dataset = run_manifest["dataset"]
        input_contract = resolve_input_contract(run_manifest)
        parameters = run_manifest["run_parameters"]
        column_metadata = {
            "time_col": parameters["time_col"],
            "target_col": input_contract["target_column"],
            "covariate_cols": input_contract["required_covariates"],
        }
        encoded = json.dumps(column_metadata, sort_keys=True).encode()
        columns_digest = hashlib.sha256(encoded).hexdigest()[:8]
        return f"{dataset['scope']}-cols-{columns_digest}"

    @classmethod
    def _atomic_replace_directory(cls, staging: Path, destination: Path) -> None:
        backup = destination.parent / f".{destination.name}.bak-{uuid4().hex}"
        had_destination = destination.exists()
        if had_destination:
            destination.replace(backup)
        try:
            staging.replace(destination)
        except Exception:
            if had_destination and backup.exists():
                backup.replace(destination)
            raise
        finally:
            shutil.rmtree(backup, ignore_errors=True)

    def _write_event_comparison(
        self, event_root: Path, *, time_col: str
    ) -> tuple[Path, Path, Path]:
        rows: list[pl.DataFrame] = []
        entries: list[dict[str, object]] = []
        for checkpoint in sorted(event_root.iterdir()):
            manifest_path = checkpoint / "manifest.json"
            predictions_path = checkpoint / "predictions.parquet"
            if not manifest_path.is_file() or not predictions_path.is_file():
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("checkpoint_kind") != "best_model":
                continue
            input_contract = resolve_input_contract(manifest)
            label = f"{str(manifest['family']).upper()}: {manifest['model_name']}"
            checkpoint_predictions = (
                pl.read_parquet(predictions_path)
                .select(time_col, "actual", "predicted")
                .with_columns(
                    pl.lit(manifest["family"]).alias("family"),
                    pl.lit(manifest["model_name"]).alias("model_name"),
                    pl.lit(label).alias("label"),
                    pl.lit(float(manifest["event_rmse"])).alias("rmse"),
                    pl.lit(manifest.get("event_mape"), dtype=pl.Float64).alias("mape"),
                    pl.lit(manifest.get("event_mape_count", 0), dtype=pl.Int64).alias(
                        "mape_count"
                    ),
                    pl.lit(
                        manifest.get("event_discharge_threshold"),
                        dtype=pl.Float64,
                    ).alias("discharge_threshold"),
                    pl.lit(manifest["run_id"]).alias("run_id"),
                    pl.lit(checkpoint.as_posix()).alias("checkpoint_path"),
                    pl.lit(input_contract["input_mode"]).alias("input_mode"),
                    pl.lit(input_contract["required_covariates"]).alias(
                        "required_covariates"
                    ),
                )
            )
            rows.append(checkpoint_predictions)
            entries.append(
                {
                    "label": label,
                    "family": manifest["family"],
                    "model_name": manifest["model_name"],
                    "rmse": manifest["event_rmse"],
                    "mape": manifest.get("event_mape"),
                    "mape_count": manifest.get("event_mape_count", 0),
                    "discharge_threshold": manifest.get("event_discharge_threshold"),
                    "run_id": manifest["run_id"],
                    "checkpoint_path": checkpoint,
                    "input_contract": input_contract,
                }
            )
        if not rows:
            raise ValueError(f"No valid checkpoints found in {event_root}")

        comparison = pl.concat(rows)
        parquet_path = event_root / "comparison.parquet"
        json_path = event_root / "comparison.json"
        plot_path = event_root / "comparison.png"
        comparison.write_parquet(parquet_path)
        self._write_json(
            json_path,
            self._json_safe(
                {
                    "event_id": event_root.name,
                    "models": entries,
                    "table": parquet_path.name,
                    "plot": plot_path.name,
                }
            ),
        )
        self._plot_comparison(
            comparison,
            time_col=time_col,
            destination=plot_path,
        )
        return plot_path, parquet_path, json_path

    @staticmethod
    def _plot_comparison(
        comparison: pl.DataFrame, *, time_col: str, destination: Path
    ) -> None:
        figure = Figure(figsize=(11, 6), constrained_layout=True)
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        first_label = comparison[0, "label"]
        observed = comparison.filter(pl.col("label") == first_label)
        axis.plot(
            observed[time_col].to_list(),
            observed["actual"].to_list(),
            label="Observed",
            color="black",
            linewidth=2.2,
        )
        for label in comparison["label"].unique(maintain_order=True):
            model_rows = comparison.filter(pl.col("label") == label)
            rmse = model_rows[0, "rmse"]
            axis.plot(
                model_rows[time_col].to_list(),
                model_rows["predicted"].to_list(),
                label=f"{label} (RMSE {rmse:.4g})",
                linewidth=1.6,
            )
        axis.set_title("Best model forecasts for event")
        axis.set_xlabel("Time")
        axis.set_ylabel("Target")
        axis.grid(alpha=0.25)
        axis.legend()
        figure.autofmt_xdate()
        figure.savefig(destination, dpi=150)
        figure.clear()

    @staticmethod
    def _event_id(event: Mapping[str, object]) -> str:
        forecast_start = event["forecast_start"]
        peak_time = event["peak_time"]
        if not isinstance(forecast_start, datetime) or not isinstance(
            peak_time, datetime
        ):
            raise TypeError("Event timestamps must be datetime values.")
        return (
            f"start-{forecast_start.strftime('%Y%m%dT%H%M%S')}"
            f"_peak-{peak_time.strftime('%Y%m%dT%H%M%S')}"
        )

    @staticmethod
    def _plot_forecast(
        predictions: pl.DataFrame,
        *,
        time_col: str,
        model_label: str,
        destination: Path,
    ) -> None:
        figure = Figure(figsize=(10, 5), constrained_layout=True)
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        times = predictions[time_col].to_list()
        axis.plot(times, predictions["actual"].to_list(), label="Observed", linewidth=2)
        axis.plot(
            times,
            predictions["predicted"].to_list(),
            label=model_label,
            linewidth=1.6,
        )
        axis.set_title("Event forecast")
        axis.set_xlabel("Time")
        axis.set_ylabel("Target")
        axis.grid(alpha=0.25)
        axis.legend()
        figure.autofmt_xdate()
        figure.savefig(destination, dpi=150)
        figure.clear()

    @staticmethod
    def _plot_training_history(history: pl.DataFrame, destination: Path) -> None:
        figure = Figure(figsize=(10, 5), constrained_layout=True)
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        epochs = history["epoch"].to_list()
        axis.plot(
            epochs,
            history["training_loss"].to_list(),
            label="Training loss",
        )
        axis.plot(
            epochs,
            history["validation_loss"].to_list(),
            label="Validation loss",
        )
        axis.plot(
            epochs,
            history["best_validation_loss"].to_list(),
            label="Best validation loss",
            linestyle="--",
        )
        axis.set_title("Torch training history")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Weighted loss")
        axis.grid(alpha=0.25)
        axis.legend()
        figure.savefig(destination, dpi=150)
        figure.clear()

    @staticmethod
    def _plot_metrics(metrics: pl.DataFrame, destination: Path) -> None:
        figure = Figure(figsize=(10, 7), constrained_layout=True)
        FigureCanvasAgg(figure)
        rmse_axis, mape_axis = figure.subplots(2, 1)
        labels = [
            ("overall" if row["scope"] == "overall" else f"event {row['backtest_id']}")
            for row in metrics.iter_rows(named=True)
        ]
        rmse_axis.bar(labels, metrics["rmse"].to_list())
        rmse_axis.set_title("RMSE by evaluation scope")
        rmse_axis.set_ylabel("RMSE")
        rmse_axis.grid(axis="y", alpha=0.25)
        mape_values = [
            float(value) if value is not None else np.nan
            for value in metrics["mape"].to_list()
        ]
        mape_axis.bar(labels, mape_values)
        mape_axis.set_title("Thresholded MAPE by evaluation scope")
        mape_axis.set_ylabel("MAPE (%)")
        mape_axis.grid(axis="y", alpha=0.25)
        figure.savefig(destination, dpi=150)
        figure.clear()

    @staticmethod
    def _environment_metadata() -> dict[str, object]:
        packages: dict[str, str | None] = {}
        for package in (
            "joblib",
            "matplotlib",
            "numpy",
            "polars",
            "scikit-learn",
            "torch",
            "teus",
        ):
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                packages[package] = None
        try:
            git_commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            git_commit = None
        return {
            "python": sys.version.split()[0],
            "packages": packages,
            "git_commit": git_commit,
        }

    @classmethod
    def _json_safe(cls, value: object) -> object:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, Path):
            return value.as_posix()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Mapping):
            return {str(key): cls._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set, frozenset)):
            return [cls._json_safe(item) for item in value]
        return {
            "type": f"{type(value).__module__}.{type(value).__qualname__}",
            "repr": repr(value),
        }

    @staticmethod
    def _write_json(path: Path, value: object) -> None:
        path.write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def create_run_id() -> str:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        return f"{timestamp}-{uuid4().hex[:8]}"
