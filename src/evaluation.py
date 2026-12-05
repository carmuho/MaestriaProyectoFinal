"""Métricas para comparar pronósticos con valores observados."""

import logging
from typing import Dict

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class Evaluation:
    """Calcula métricas de error para dos series numéricas alineadas."""

    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)

    def metrics(self, actual, predicted) -> Dict[str, float]:
        """Devuelve MAE, RMSE, R² y WAPE después de validar ambas series."""
        actual_values = np.asarray(actual, dtype=float)
        predicted_values = np.asarray(predicted, dtype=float)
        if (
            actual_values.ndim != 1
            or predicted_values.ndim != 1
            or not len(actual_values)
            or len(actual_values) != len(predicted_values)
            or not np.isfinite(actual_values).all()
            or not np.isfinite(predicted_values).all()
        ):
            raise ValueError(
                "Las series deben ser unidimensionales, no vacías, finitas y "
                "tener la misma longitud"
            )

        result = {
            "MAE": float(mean_absolute_error(actual_values, predicted_values)),
            "RMSE": float(
                np.sqrt(mean_squared_error(actual_values, predicted_values))
            ),
            "R2": float(r2_score(actual_values, predicted_values)),
            "WAPE": float(
                100
                * np.sum(np.abs(actual_values - predicted_values))
                / max(np.sum(np.abs(actual_values)), 1e-9)
            ),
        }
        self.logger.debug("Métricas calculadas para %d observaciones.", len(actual_values))
        return result
