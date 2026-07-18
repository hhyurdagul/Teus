from __future__ import annotations

from collections.abc import Mapping, Sequence


def make_input_contract(
    *, target_column: str, required_covariates: Sequence[str]
) -> dict[str, object]:
    """Build the serving input contract shared by every model family."""

    covariates = tuple(required_covariates)
    return {
        "input_mode": "multivariate" if covariates else "univariate",
        "target_column": target_column,
        "required_covariates": list(covariates),
        "feature_columns": [target_column, *covariates],
    }


def resolve_input_contract(manifest: Mapping[str, object]) -> dict[str, object]:
    """Read a saved contract or infer it from a legacy run manifest."""

    saved = manifest.get("input_contract")
    if isinstance(saved, Mapping):
        return {
            "input_mode": str(saved.get("input_mode", "unknown")),
            "target_column": saved.get("target_column"),
            "required_covariates": list(saved.get("required_covariates", [])),
            "feature_columns": list(saved.get("feature_columns", [])),
        }

    parameters = manifest.get("run_parameters")
    if isinstance(parameters, Mapping):
        target = parameters.get("target_col")
        covariates = parameters.get("covariate_cols", [])
        if isinstance(target, str) and isinstance(covariates, (list, tuple)):
            return make_input_contract(
                target_column=target,
                required_covariates=[str(column) for column in covariates],
            )

    return {
        "input_mode": "unknown",
        "target_column": None,
        "required_covariates": [],
        "feature_columns": [],
    }
