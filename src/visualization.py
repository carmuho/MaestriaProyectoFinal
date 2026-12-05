"""Gráficas de demanda, errores, predicciones y backtesting recursivo."""

import logging
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


class Visualization:
    """Construye y guarda imágenes sin requerir una pantalla interactiva."""

    def __init__(self, dpi=160) -> None:
        """Configura la resolución usada en todos los gráficos exportados."""
        if dpi < 1:
            raise ValueError("La resolución dpi debe ser positiva")
        self.dpi = dpi
        self.logger = logging.getLogger(__name__)

    def _save(self, figure, folder, name):
        """Guarda una figura y la cierra incluso si falla la escritura."""
        output = Path(folder)
        output.mkdir(parents=True, exist_ok=True)
        path = output / name
        try:
            figure.tight_layout()
            figure.savefig(path, dpi=self.dpi, bbox_inches="tight")
        finally:
            plt.close(figure)
        self.logger.debug("Gráfica guardada en '%s'.", path)
        return path

    def plot(self, history, metrics, folder):
        """Genera en conjunto las gráficas de demanda y comparación de errores."""
        self.plot_demand(history, folder)
        self.plot_errors(metrics, folder)

    def plot_demand(self, history, folder):
        """Dibuja la serie de ventas mensuales de cada categoría."""
        required = {"mes", "categoria", "unidades"}
        if history.empty or not required.issubset(history.columns):
            raise ValueError(
                "Se requieren datos no vacíos con mes, categoria y unidades"
            )
        data = history.copy()
        data["mes"] = pd.to_datetime(data["mes"])
        data = data.groupby(
            ["categoria", "mes"], as_index=False
        )["unidades"].sum()
        categories = sorted(data["categoria"].unique())
        columns = 2 if len(categories) > 1 else 1
        rows = math.ceil(len(categories) / columns)

        sns.set_theme(style="whitegrid")
        figure, axes = plt.subplots(
            rows,
            columns,
            figsize=(7 * columns, 3.8 * rows),
            squeeze=False,
        )
        for axis, category in zip(axes.flat, categories):
            sns.lineplot(
                data=data[data["categoria"] == category],
                x="mes",
                y="unidades",
                marker="o",
                ax=axis,
            )
            axis.set(
                title=category,
                xlabel="Mes",
                ylabel="Unidades vendidas",
            )
            axis.tick_params(axis="x", rotation=25)
        for axis in list(axes.flat)[len(categories):]:
            axis.set_visible(False)
        figure.suptitle("Demanda histórica mensual por categoría")
        return self._save(figure, folder, "demanda.png")

    def plot_errors(self, metrics, folder):
        """Compara el MAE de los modelos disponibles para cada categoría."""
        required = {"categoria", "modelo", "MAE"}
        if metrics.empty or not required.issubset(metrics.columns):
            raise ValueError("Se requieren métricas no vacías con categoria, modelo y MAE")
        figure, axis = plt.subplots(figsize=(11, 5))
        sns.barplot(
            data=metrics,
            x="categoria",
            y="MAE",
            hue="modelo",
            ax=axis,
        )
        axis.set(
            title="Comparación de MAE por categoría",
            xlabel="Categoría",
            ylabel="MAE (unidades)",
        )
        axis.tick_params(axis="x", rotation=15)
        return self._save(figure, folder, "errores.png")

    def plot_predictions(self, actuals, folder):
        """Compara ventas observadas y estimadas por modelo y categoría."""
        required = {"categoria", "modelo", "mes", "real", "estimado"}
        if actuals.empty or not required.issubset(actuals.columns):
            raise ValueError(
                "Se requieren predicciones no vacías con categoria, modelo, mes, "
                "real y estimado"
            )
        data = actuals.copy()
        data["mes"] = pd.to_datetime(data["mes"])
        categories = sorted(data["categoria"].unique())
        columns = 2 if len(categories) > 1 else 1
        rows = math.ceil(len(categories) / columns)
        figure, axes = plt.subplots(
            rows,
            columns,
            figsize=(7 * columns, 3.8 * rows),
            squeeze=False,
        )
        for axis, category in zip(axes.flat, categories):
            category_data = data[data["categoria"] == category].sort_values("mes")
            sns.lineplot(
                data=category_data.drop_duplicates("mes"),
                x="mes",
                y="real",
                color="black",
                marker="o",
                label="Real",
                ax=axis,
            )
            for model, model_data in category_data.groupby("modelo"):
                sns.lineplot(
                    data=model_data,
                    x="mes",
                    y="estimado",
                    marker="o",
                    linestyle="--",
                    label=model,
                    ax=axis,
                )
            axis.set(title=category, xlabel="Mes", ylabel="Unidades")
            axis.tick_params(axis="x", rotation=25)
            axis.legend(fontsize=8)
        for axis in list(axes.flat)[len(categories):]:
            axis.set_visible(False)
        figure.suptitle("Ventas reales frente a pronósticos")
        return self._save(figure, folder, "real_vs_predicho.png")

    def plot_recursive_horizons(self, metrics, folder):
        """Compara MAE y WAPE para cada horizonte del backtesting recursivo."""
        required = {"categoria", "modelo", "horizonte", "MAE", "WAPE"}
        if metrics.empty or not required.issubset(metrics.columns):
            raise ValueError("Las métricas recursivas están vacías o incompletas")

        models = sorted(metrics["modelo"].unique())
        figure, axes = plt.subplots(
            len(models),
            2,
            figsize=(14, 4 * len(models)),
            squeeze=False,
        )
        seaborn_version = tuple(map(int, sns.__version__.split(".")[:2]))
        for row, model in enumerate(models):
            data = metrics[metrics["modelo"] == model].copy()
            data["horizonte"] = data["horizonte"].astype(str) + " meses"
            for column, metric in enumerate(("MAE", "WAPE")):
                axis = axes[row, column]
                options = (
                    {"errorbar": None}
                    if seaborn_version >= (0, 12)
                    else {"ci": None}
                )
                sns.barplot(
                    data=data,
                    x="categoria",
                    y=metric,
                    hue="horizonte",
                    ax=axis,
                    **options,
                )
                axis.set(
                    title=f"{model}: {metric}",
                    xlabel="Categoría",
                    ylabel="Unidades" if metric == "MAE" else "Porcentaje (%)",
                )
                axis.tick_params(axis="x", rotation=20)
        figure.suptitle("Backtesting recursivo: horizontes de 3 y 6 meses")
        return self._save(figure, folder, "backtesting_3_vs_6.png")
