"""Entrenamiento, evaluación y pronóstico con modelos supervisados."""

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .Featurebuilder import FEATURES, FeatureBuilder
from .evaluation import Evaluation


class Modeling:
    """Compara modelos y produce pronósticos futuros por categoría."""

    def __init__(self) -> None:
        """Registra fábricas para crear modelos nuevos en cada entrenamiento."""
        self.logger = logging.getLogger(__name__)
        self.factories = {
            "ridge": lambda: make_pipeline(
                StandardScaler(),
                Ridge(alpha=10),
            ),
            "random_forest": lambda: RandomForestRegressor(
                n_estimators=100,
                min_samples_leaf=2,
                random_state=42,
            ),
        }

    def run(self, data, horizon=3, test_months=6):
        """Evalúa modelos en una ventana final y predice el horizonte solicitado."""
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise ValueError("Las características deben ser un DataFrame no vacío")
        if horizon < 1 or test_months < 2:
            raise ValueError("El horizonte debe ser positivo y la prueba tener 2 meses")
        required = {"categoria", "mes", "unidades", *FEATURES}
        if not required.issubset(data.columns):
            raise ValueError(
                f"Faltan columnas de modelado: {required.difference(data.columns)}"
            )

        scores = []
        future = []
        actuals = []
        categories = data.groupby("categoria")
        for category, category_data in categories:
            category_data = category_data.sort_values("mes").reset_index(drop=True)
            if len(category_data) < test_months + 12:
                raise ValueError(f"Historial insuficiente: {category}")

            training = category_data.iloc[:-test_months]
            testing = category_data.iloc[-test_months:]
            options = []
            for name, factory in self.factories.items():
                model = factory()
                model.fit(training[FEATURES], training["unidades"])
                predictions = np.maximum(
                    0,
                    model.predict(testing[FEATURES]),
                )
                result = Evaluation().metrics(testing["unidades"], predictions)
                scores.append({"categoria": category, "modelo": name, **result})
                options.append((result["MAE"], name, factory))
                for (_, row), estimate in zip(testing.iterrows(), predictions):
                    actuals.append(
                        {
                            "categoria": category,
                            "modelo": name,
                            "mes": row["mes"],
                            "real": row["unidades"],
                            "estimado": float(estimate),
                        }
                    )

            _, best_name, best_factory = min(options, key=lambda option: option[0])
            model = best_factory()
            model.fit(category_data[FEATURES], category_data["unidades"])
            history = list(category_data["unidades"])
            month = category_data["mes"].max()
            for _ in range(1, horizon + 1):
                month = month + pd.DateOffset(months=1)
                value = max(
                    0,
                    float(
                        model.predict(
                            FeatureBuilder().next_row(history, month)[FEATURES]
                        )[0]
                    ),
                )
                history.append(value)
                future.append(
                    {
                        "categoria": category,
                        "mes": month,
                        "unidades_pronosticadas": round(value, 2),
                        "modelo": best_name,
                    }
                )

        self.logger.info(
            "Modelado completado para %d categorías y horizonte de %d meses.",
            len(categories),
            horizon,
        )
        return pd.DataFrame(scores), pd.DataFrame(future), pd.DataFrame(actuals)
