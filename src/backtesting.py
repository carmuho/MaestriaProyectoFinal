"""Backtesting histórico de una observación futura por corte temporal."""

import logging

import pandas as pd

from .Featurebuilder import FEATURES
from .evaluation import Evaluation
from .modeling import Modeling


class HistoricalBacktester:
    """Evalúa modelos con ventanas de entrenamiento expansivas."""

    def __init__(self, min_train=18, step=1) -> None:
        """Configura el mínimo de entrenamiento y el avance entre cortes."""
        if min_train < 1 or step < 1:
            raise ValueError("min_train y step deben ser valores positivos")
        self.min_train = min_train
        self.step = step
        self.logger = logging.getLogger(__name__)

    def run(self, features, models=None):
        """Devuelve predicciones fuera de muestra y métricas por modelo."""
        required = {"categoria", "mes", "unidades", *FEATURES}
        if not isinstance(features, pd.DataFrame) or features.empty:
            raise ValueError("Las características deben ser un DataFrame no vacío")
        if not required.issubset(features.columns):
            raise ValueError(
                f"Faltan columnas de backtesting: {required.difference(features.columns)}"
            )

        records = []
        factories = Modeling().factories if models is None else models
        for category, category_data in features.groupby("categoria"):
            category_data = category_data.sort_values("mes").reset_index(drop=True)
            if len(category_data) <= self.min_train:
                raise ValueError(f"Historial insuficiente: {category}")
            for cutoff in range(
                self.min_train,
                len(category_data),
                self.step,
            ):
                training = category_data.iloc[:cutoff]
                row = category_data.iloc[cutoff]
                records.append(
                    {
                        "categoria": category,
                        "modelo": "naive_lag1",
                        "mes": row["mes"],
                        "real": row["unidades"],
                        "estimado": row["vent_mes_ant"],
                        "entrenamiento_hasta": training["mes"].max(),
                    }
                )
                for name, factory in factories.items():
                    model = factory()
                    model.fit(training[FEATURES], training["unidades"])
                    prediction = max(
                        0,
                        float(
                            model.predict(
                                category_data.iloc[cutoff:cutoff + 1][FEATURES]
                            )[0]
                        ),
                    )
                    records.append(
                        {
                            "categoria": category,
                            "modelo": name,
                            "mes": row["mes"],
                            "real": row["unidades"],
                            "estimado": prediction,
                            "entrenamiento_hasta": training["mes"].max(),
                        }
                    )

        predictions = pd.DataFrame(records)
        scores = []
        for (category, name), group in predictions.groupby(
            ["categoria", "modelo"]
        ):
            scores.append(
                {
                    "categoria": category,
                    "modelo": name,
                    "periodos": len(group),
                    **Evaluation().metrics(group["real"], group["estimado"]),
                }
            )
        self.logger.info(
            "Backtesting histórico completado: %d predicciones.",
            len(predictions),
        )
        return predictions, pd.DataFrame(scores)
