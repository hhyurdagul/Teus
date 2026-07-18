from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TorchModelSpec:
    """Validated description of a curated Torch forecasting architecture."""

    name: str
    hidden_dim: int = 128
    num_layers: int | None = None
    architecture_version: int = 1


class TorchModelRegistry:
    """List and configure the Torch architectures supported by Teus."""

    _models = {
        "attention_seq2seq": frozenset({"hidden_dim", "num_layers"}),
        "gru": frozenset({"hidden_dim", "num_layers"}),
        "lstm": frozenset({"hidden_dim", "num_layers"}),
        "mlp": frozenset({"hidden_dim"}),
        "seq2seq": frozenset({"hidden_dim", "num_layers"}),
    }
    _small_recurrent_defaults = frozenset({"attention_seq2seq", "lstm"})

    def list(self) -> tuple[str, ...]:
        """Return curated model names in deterministic order."""

        return tuple(sorted(self._models))

    def create(self, name: str, **overrides: Any) -> TorchModelSpec:
        """Create a validated immutable model specification."""

        try:
            accepted = self._models[name]
        except KeyError as error:
            available = ", ".join(self.list())
            raise KeyError(
                f"Unknown Torch model {name!r}. Available models: {available}."
            ) from error

        unsupported = sorted(set(overrides) - accepted)
        if unsupported:
            raise TypeError(
                f"Model {name!r} does not accept overrides: {', '.join(unsupported)}."
            )

        default_hidden_dim = 64 if name in self._small_recurrent_defaults else 128
        hidden_dim = overrides.get("hidden_dim", default_hidden_dim)
        if (
            not isinstance(hidden_dim, int)
            or isinstance(hidden_dim, bool)
            or hidden_dim < 1
        ):
            raise ValueError("hidden_dim must be at least 1.")

        num_layers: int | None = None
        if "num_layers" in accepted:
            default_num_layers = 1 if name in self._small_recurrent_defaults else 2
            num_layers = overrides.get("num_layers", default_num_layers)
            if (
                not isinstance(num_layers, int)
                or isinstance(num_layers, bool)
                or num_layers < 1
            ):
                raise ValueError("num_layers must be at least 1.")

        return TorchModelSpec(
            name=name,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            architecture_version=2 if name == "attention_seq2seq" else 1,
        )
