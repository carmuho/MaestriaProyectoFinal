"""Backtesting recursivo con evaluación de varios horizontes de pronóstico."""

import logging
from pathlib import Path

import pandas as pd

from .Featurebuilder import FEATURES, FeatureBuilder
from .evaluation import Evaluation
from .modeling import Modeling


class RecursiveBacktester:
    """Evalúa pronósticos encadenados usando cortes temporales expansivos."""

    def __init__(self, horizons=(3, 6), min_train=18, step=3) -> None:
        """Valida y almacena los horizontes y el tamaño de las ventanas."""
        if (
            not horizons
            or any(type(horizon) is not int or horizon < 1 for horizon in horizons)
            or min_train < 6
            or step < 1
        ):
            raise ValueError("Parámetros de backtesting recursivo inválidos")
        self.horizons = tuple(sorted(set(horizons)))
        self.min_train = min_train
        self.step = step
        self.logger = logging.getLogger(__name__)

    def run(self, features, models=None):
        """Retorna predicciones, resumen por horizonte y métricas por paso."""
        required = {"categoria", "mes", "unidades", *FEATURES}
        if not isinstance(features, pd.DataFrame) or features.empty:
            raise ValueError("Las características deben ser un DataFrame no vacío")
        if not required.issubset(features.columns):
            raise ValueError(
                f"Faltan columnas de backtesting: {required.difference(features.columns)}"
            )

        factories = Modeling().factories if models is None else models
        records = []
        maximum_horizon = max(self.horizons)
        builder = FeatureBuilder()

        for category, category_data in features.groupby("categoria"):
            category_data = (
                category_data.sort_values("mes").reset_index(drop=True)
            )
            dates = pd.to_datetime(category_data["mes"], errors="coerce")
            if dates.isna().any():
                raise ValueError(f"Fechas inválidas en el historial: {category}")
            expected_months = pd.date_range(
                dates.iloc[0],
                dates.iloc[-1],
                freq="MS",
            )
            if dates.duplicated().any() or len(expected_months) != len(category_data):
                raise ValueError(f"Meses faltantes o duplicados: {category}")
            if len(category_data) < self.min_train + maximum_horizon:
                raise ValueError(f"Historial insuficiente: {category}")

            for cutoff in range(
                self.min_train,
                len(category_data) - maximum_horizon + 1,
                self.step,
            ):
                training = category_data.iloc[:cutoff]
                origin = dates.iloc[cutoff - 1]
                history = list(training["unidades"].astype(float))

                for name, factory in factories.items():
                    model = factory()
                    model.fit(training[FEATURES], training["unidades"])
                    recursive_history = history.copy()
                    for lead in range(1, maximum_horizon + 1):
                        month = origin + pd.DateOffset(months=lead)
                        prediction = max(
                            0,
                            float(
                                model.predict(
                                    builder.next_row(recursive_history, month)[
                                        FEATURES
                                    ]
                                )[0]
                            ),
                        )
                        recursive_history.append(prediction)
                        for horizon in self.horizons:
                            if lead <= horizon:
                                records.append(
                                    {
                                        "categoria": category,
                                        "modelo": name,
                                        "horizonte": horizon,
                                        "origen": origin,
                                        "mes": month,
                                        "paso": lead,
                                        "real": float(
                                            category_data.iloc[
                                                cutoff + lead - 1
                                            ]["unidades"]
                                        ),
                                        "estimado": prediction,
                                        "entrenamiento_hasta": origin,
                                    }
                                )

                for horizon in self.horizons:
                    for lead in range(1, horizon + 1):
                        records.append(
                            {
                                "categoria": category,
                                "modelo": "naive_last",
                                "horizonte": horizon,
                                "origen": origin,
                                "mes": origin + pd.DateOffset(months=lead),
                                "paso": lead,
                                "real": float(
                                    category_data.iloc[cutoff + lead - 1][
                                        "unidades"
                                    ]
                                ),
                                "estimado": history[-1],
                                "entrenamiento_hasta": origin,
                            }
                        )

        predictions = pd.DataFrame(records)
        summary = []
        steps = []
        for (category, name, horizon), group in predictions.groupby(
            ["categoria", "modelo", "horizonte"]
        ):
            summary.append(
                {
                    "categoria": category,
                    "modelo": name,
                    "horizonte": horizon,
                    "origenes": group["origen"].nunique(),
                    **Evaluation().metrics(group["real"], group["estimado"]),
                }
            )
        for (category, name, horizon, lead), group in predictions.groupby(
            ["categoria", "modelo", "horizonte", "paso"]
        ):
            steps.append(
                {
                    "categoria": category,
                    "modelo": name,
                    "horizonte": horizon,
                    "paso": lead,
                    **Evaluation().metrics(group["real"], group["estimado"]),
                }
            )

        metrics = pd.DataFrame(summary)
        by_step = pd.DataFrame(steps)
        self.logger.info(
            "Backtesting recursivo completado para horizontes %s.",
            self.horizons,
        )
        return predictions, metrics, by_step

    def export(self, features, output="output", models=None):
        """Guarda las tres tablas de backtesting recursivo como archivos CSV."""
        predictions, metrics, by_step = self.run(features, models)
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        tables = (
            ("predicciones", predictions),
            ("metricas", metrics),
            ("por_paso", by_step),
        )
        for name, data in tables:
            data.to_csv(folder / f"backtest_recursivo_{name}.csv", index=False)
        self.logger.info("Archivos de backtesting guardados en '%s'.", folder)
        return predictions, metrics, by_step
