from __future__ import annotations

from pathlib import Path

import polars as pl


class DatasetRegistry:
    """Discover and load named Parquet datasets independently of experiments."""

    def __init__(self, root: str | Path = "data/overprocessed") -> None:
        self.root = Path(root)

    def _datasets(self) -> dict[str, Path]:
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset registry directory not found: {self.root}")
        return {path.stem: path for path in sorted(self.root.glob("*.parquet"))}

    def list(self) -> tuple[str, ...]:
        """Return registered dataset names in deterministic order."""

        return tuple(self._datasets())

    def load(self, name: str) -> pl.DataFrame:
        """Load a registered dataset as a Polars DataFrame."""

        datasets = self._datasets()
        try:
            path = datasets[name]
        except KeyError as error:
            available = ", ".join(datasets) or "none"
            raise KeyError(
                f"Unknown dataset {name!r}. Available datasets: {available}."
            ) from error
        return pl.read_parquet(path)
