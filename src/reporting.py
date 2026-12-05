"""Exportación de tablas, visualizaciones y reporte interpretativo."""

import json
import logging
from pathlib import Path

from .visualization import Visualization


class Reporting:
    """Persiste los resultados del pipeline en un directorio de salida."""

    def __init__(self, visualizer=None) -> None:
        """Permite inyectar un visualizador alternativo en pruebas o extensiones."""
        self.visualizer = visualizer or Visualization()
        self.logger = logging.getLogger(__name__)

    def save(
        self,
        history,
        metrics,
        forecast,
        actuals,
        quality,
        output,
        recursive_metrics=None,
        recursive_predictions=None,
        recursive_by_step=None,
    ):
        """Escribe resultados y genera las gráficas y el informe Markdown."""
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        self.logger.info("Guardando resultados del pronóstico en '%s'.", folder)

        tables = {
            "historico.csv": history,
            "metricas.csv": metrics,
            "pronostico.csv": forecast,
            "comparacion_real_predicho.csv": actuals,
        }
        recursive_tables = (
            ("backtest_recursivo_metricas.csv", recursive_metrics),
            ("backtest_recursivo_predicciones.csv", recursive_predictions),
            ("backtest_recursivo_por_paso.csv", recursive_by_step),
        )
        for name, data in recursive_tables:
            if data is not None:
                tables[name] = data

        for name, data in tables.items():
            data.to_csv(folder / name, index=False)
            self.logger.debug("Tabla escrita: '%s'.", folder / name)
        (folder / "calidad_datos.json").write_text(
            json.dumps(quality, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

        self.visualizer.plot(history, metrics, folder)
        if not actuals.empty:
            self.visualizer.plot_predictions(actuals, folder)
        if recursive_metrics is not None and not recursive_metrics.empty:
            self.visualizer.plot_recursive_horizons(recursive_metrics, folder)

        best = metrics.sort_values("MAE").drop_duplicates("categoria")
        lines = [
            "# Reporte de pronóstico de ventas por categoría",
            "",
            "## Calidad de datos",
            json.dumps(quality, ensure_ascii=False, default=str),
            "",
            "## Desempeño por categoría",
            "| Categoría | Modelo | MAE | RMSE | R² | WAPE (%) |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for row in best.itertuples():
            lines.append(
                f"| {row.categoria} | {row.modelo} | {row.MAE:.2f} | "
                f"{row.RMSE:.2f} | {row.R2:.3f} | {row.WAPE:.2f} |"
            )
        lines.extend(
            [
                "",
                "## Patrones observados",
                "Consultar demanda.png para identificar tendencias, estacionalidad "
                "y picos. Las causas comerciales requieren validación con datos reales.",
                "",
                "## Interpretación",
                "MAE indica error promedio en unidades; RMSE penaliza errores grandes; "
                "R² mide ajuste frente a la media y WAPE expresa error relativo "
                "acumulado. Consultar real_vs_predicho.png para identificar sesgos "
                "y errores puntuales.",
            ]
        )
        if recursive_metrics is not None:
            lines.extend(
                [
                    "",
                    "## Backtesting recursivo de 3 y 6 meses",
                    "Consultar backtesting_3_vs_6.png y "
                    "backtest_recursivo_metricas.csv. Los rezagos futuros se calculan "
                    "recursivamente con predicciones anteriores.",
                ]
            )
        lines.extend(
            [
                "",
                "## Limitaciones y recomendaciones",
                "- Los datos generados son sintéticos; no representan operaciones reales.",
                "- Validar con datos históricos reales y un periodo de prueba independiente.",
                "- Ampliar a categoría y sucursal, incorporando existencias, promociones y agotados.",
                "- Comparar precisión por categoría y horizonte antes de usar pronósticos para inventario.",
            ]
        )
        (folder / "reporte_final.md").write_text(
            "\n".join(lines), encoding="utf-8"
        )
        self.logger.info("Reporte y archivos de salida guardados en '%s'.", folder)
        return folder
