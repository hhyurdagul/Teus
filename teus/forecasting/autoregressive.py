from __future__ import annotations

from typing import Any

import numpy as np


def recursive_forecast(
    model: Any,
    history_values: np.ndarray,
    horizon: int,
    *,
    future_covariates: np.ndarray | None = None,
) -> np.ndarray:
    """Forecast recursively with a fitted one-step scikit-learn regressor.

    ``history_values`` uses target-first row ordering. When covariates are present,
    their known values at each forecast timestamp are appended with the predicted
    target before the following step is evaluated.
    """

    if horizon < 1:
        raise ValueError("horizon must be at least 1.")

    history_array = np.asarray(history_values, dtype=np.float64)
    if history_array.ndim != 2 or not history_array.shape[0]:
        raise ValueError("history_values must be a non-empty 2D array.")
    if not np.isfinite(history_array).all():
        raise ValueError("history_values must contain only finite values.")

    covariate_count = history_array.shape[1] - 1
    if covariate_count:
        if future_covariates is None:
            raise ValueError("future_covariates are required for covariate forecasting.")
        covariates = np.asarray(future_covariates, dtype=np.float64)
        expected_shape = (horizon, covariate_count)
        if covariates.shape != expected_shape:
            raise ValueError(
                f"future_covariates must have shape {expected_shape}, got {covariates.shape}."
            )
        if not np.isfinite(covariates).all():
            raise ValueError("future_covariates must contain only finite values.")
    else:
        if future_covariates is not None and np.asarray(future_covariates).size:
            raise ValueError("future_covariates were supplied for target-only history.")
        covariates = np.empty((horizon, 0), dtype=np.float64)

    rolling_history = history_array.copy()
    predictions = np.empty(horizon, dtype=np.float64)
    for step in range(horizon):
        raw_prediction = np.asarray(
            model.predict(rolling_history.reshape(1, -1)), dtype=np.float64
        )
        if raw_prediction.size != 1:
            raise ValueError("The estimator must return one scalar per input sample.")
        prediction = float(raw_prediction.reshape(-1)[0])
        if not np.isfinite(prediction):
            raise ValueError("The estimator produced a non-finite prediction.")

        predictions[step] = prediction
        next_row = np.concatenate(([prediction], covariates[step]))
        rolling_history = np.vstack((rolling_history[1:], next_row))

    return predictions
