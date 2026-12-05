"""Normalización y depuración de los datos de ventas."""

from collections import Counter
import logging

import numpy as np
import pandas as pd


class Cleaning:
    """Limpia fechas, categorías y unidades sin modificar los datos originales."""

    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)

    def run(self, data: pd.DataFrame) -> pd.DataFrame:
        """Elimina duplicados y prepara registros válidos para crear características."""
        required = {"fecha", "categoria", "unidades"}
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise ValueError("Los datos deben ser un DataFrame no vacío")
        if not required.issubset(data.columns):
            raise ValueError(
                f"Faltan columnas requeridas: {required.difference(data.columns)}"
            )

        original_count = len(data)
        cleaned = data.copy().reset_index(drop=True)
        cleaned["fecha"] = pd.to_datetime(cleaned["fecha"], errors="coerce")
        cleaned["categoria"] = (
            cleaned["categoria"].astype("string").str.strip().str.title()
        )
        cleaned["unidades"] = pd.to_numeric(cleaned["unidades"], errors="coerce")

        cleaned = cleaned[
            cleaned["categoria"].notna() & cleaned["categoria"].ne("")
        ].copy()

        category_groups = list(cleaned.groupby("categoria", sort=False))
        category_starts = {}
        for category, category_data in category_groups:
            starts = [
                date - pd.DateOffset(months=position)
                for position, date in enumerate(category_data["fecha"])
                if pd.notna(date)
            ]
            if len(starts) < 2:
                continue
            start, support = Counter(starts).most_common(1)[0]
            if support * 2 >= len(starts):
                category_starts[category] = start

        shared_start = None
        if category_starts and len(set(category_starts.values())) == 1:
            shared_start = next(iter(category_starts.values()))
        latest_date = cleaned["fecha"].max()
        shared_periods = None
        if shared_start is not None and pd.notna(latest_date):
            shared_periods = (
                (latest_date.year - shared_start.year) * 12
                + latest_date.month
                - shared_start.month
                + 1
            )

        repaired_dates = 0
        extra_indexes = []
        for category, category_data in category_groups:
            start = category_starts.get(category, shared_start)
            if start is None:
                continue

            expected_count = len(category_data)
            if shared_periods is not None:
                expected_count = min(expected_count, shared_periods)
            extra_category_indexes = category_data.index[expected_count:]
            category_data = category_data.iloc[:expected_count]

            expected_dates = pd.Series(
                pd.date_range(start, periods=expected_count, freq="MS"),
                index=category_data.index,
            )
            valid_dates = category_data["fecha"].notna()
            if not category_data.loc[valid_dates, "fecha"].eq(
                expected_dates.loc[valid_dates]
            ).all():
                continue

            extra_indexes.extend(extra_category_indexes)
            missing_indexes = category_data.index[~valid_dates]
            cleaned.loc[missing_indexes, "fecha"] = expected_dates.loc[
                missing_indexes
            ]
            repaired_dates += len(missing_indexes)

        if extra_indexes:
            cleaned = cleaned.drop(index=extra_indexes)
        cleaned = cleaned.drop_duplicates()

        if repaired_dates:
            self.logger.info(
                "Se reconstruyeron %d fechas con el patrón mensual por categoría.",
                repaired_dates,
            )
        unrepaired_dates = int(cleaned["fecha"].isna().sum())
        if unrepaired_dates:
            self.logger.warning(
                "Se descartarán %d registros con fechas faltantes o no reparables.",
                unrepaired_dates,
            )

        cleaned = cleaned.dropna(subset=["fecha", "categoria"])
        invalid_units = ~np.isfinite(cleaned["unidades"]) | (cleaned["unidades"] < 0)
        cleaned.loc[invalid_units, "unidades"] = np.nan
        cleaned["atipico"] = False

        for _, category_data in cleaned.groupby("categoria"):
            first_quartile, third_quartile = category_data["unidades"].quantile(
                [0.25, 0.75]
            )
            interquartile_range = third_quartile - first_quartile
            if pd.notna(interquartile_range):
                outliers = category_data["unidades"].gt(
                    third_quartile + 3 * interquartile_range
                ) | category_data["unidades"].lt(
                    max(0, first_quartile - 3 * interquartile_range)
                )
                cleaned.loc[category_data.index, "atipico"] = outliers.fillna(False)

        cleaned["unidades"] = cleaned["unidades"].fillna(
            cleaned.groupby("categoria")["unidades"].transform("median")
        )
        result = cleaned.dropna(subset=["unidades"])
        self.logger.debug(
            "Limpieza completada: %d filas de entrada y %d filas válidas.",
            original_count,
            len(result),
        )
        return result
