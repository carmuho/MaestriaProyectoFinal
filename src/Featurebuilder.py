"""Construcción de variables temporales para los modelos de pronóstico."""

import logging
from typing import Sequence

import numpy as np
import pandas as pd

FEATURES = [
    "vent_mes_ant",
    "vent_2mes_ant",
    "vent_3mes_ant",
    "promedio3",
    "sin_mes",
    "cos_mes",
    "tendencia",
]


class FeatureBuilder:
    """Genera rezagos y variables estacionales a partir de ventas mensuales."""

    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)

    def build(self, data: pd.DataFrame) -> pd.DataFrame:
        """Agrega variables por categoría y descarta filas sin rezagos completos."""
        required = {"fecha", "categoria", "unidades"}
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise ValueError("Los datos deben ser un DataFrame no vacío")
        if not required.issubset(data.columns):
            raise ValueError(
                f"Faltan columnas requeridas: {required.difference(data.columns)}"
            )
        if not pd.api.types.is_datetime64_any_dtype(data["fecha"]):
            raise ValueError("La columna 'fecha' debe contener fechas convertidas")

        monthly = (
            data.assign(mes=data["fecha"].dt.to_period("M").dt.to_timestamp())
            .groupby(["categoria", "mes"], as_index=False)["unidades"]
            .sum()
        )
        parts = []
        for _, category_data in monthly.groupby("categoria"):
            category_data = category_data.sort_values("mes").copy()
            for lag, feature_name in enumerate(FEATURES[:3], start=1):
                category_data[feature_name] = category_data["unidades"].shift(lag)
            category_data["promedio3"] = (
                category_data["unidades"].shift(1).rolling(3).mean()
            )
            category_data["sin_mes"] = np.sin(
                2 * np.pi * category_data["mes"].dt.month / 12
            )
            category_data["cos_mes"] = np.cos(
                2 * np.pi * category_data["mes"].dt.month / 12
            )
            category_data["tendencia"] = (
                category_data["mes"].dt.year * 12 + category_data["mes"].dt.month
            )
            parts.append(category_data)

        if not parts:
            raise ValueError("No hay datos suficientes para crear características")
        result = pd.concat(parts).dropna().reset_index(drop=True)
        if result.empty:
            raise ValueError("Historial insuficiente para calcular rezagos")

        self.logger.debug(
            "Se generaron características para %d filas y %d categorías.",
            len(result),
            result["categoria"].nunique(),
        )
        return result

    def next_row(self, history: Sequence[float], month: pd.Timestamp) -> pd.DataFrame:
        """Construye las variables del mes futuro a partir de los últimos tres valores."""
        if len(history) < 3:
            raise ValueError("Se necesitan al menos tres meses de historial")
        if not np.isfinite(np.asarray(history[-3:], dtype=float)).all():
            raise ValueError("Los tres valores más recientes deben ser finitos")

        first, second, latest = history[-3:]
        return pd.DataFrame(
            [
                {
                    "vent_mes_ant": latest,
                    "vent_2mes_ant": second,
                    "vent_3mes_ant": first,
                    "promedio3": np.mean([first, second, latest]),
                    "sin_mes": np.sin(2 * np.pi * month.month / 12),
                    "cos_mes": np.cos(2 * np.pi * month.month / 12),
                    "tendencia": month.year * 12 + month.month,
                }
            ]
        )
