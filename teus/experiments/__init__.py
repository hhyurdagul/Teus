"""High-level orchestration for classical and Torch forecasting models.

Exports are resolved lazily so checkpoint consumers do not import the training
runner and its optional runtime dependencies merely to load an artifact.
"""

from importlib import import_module
from typing import Any

__all__ = [
    "ArtifactConfig",
    "ArtifactStore",
    "ExperimentResult",
    "FittedTorchModel",
    "PoolingConfig",
    "RunArtifacts",
    "TorchTrainingConfig",
    "run_ml_experiment",
    "run_torch_experiment",
    "train_pooled_torch_model",
]

_EXPORT_MODULES = {
    "ArtifactConfig": ".artifacts",
    "ArtifactStore": ".artifacts",
    "RunArtifacts": ".artifacts",
    "ExperimentResult": ".runner",
    "PoolingConfig": ".runner",
    "run_ml_experiment": ".runner",
    "run_torch_experiment": ".runner",
    "FittedTorchModel": ".torch_training",
    "TorchTrainingConfig": ".torch_training",
    "train_pooled_torch_model": ".torch_training",
}


def __getattr__(name: str) -> Any:
    try:
        module_name = _EXPORT_MODULES[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
