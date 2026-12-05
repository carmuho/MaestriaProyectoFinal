"""Coordinación de las etapas de pronóstico de ventas."""

import logging

from .Featurebuilder import FeatureBuilder
from .cleaning import Cleaning
from .config import Config
from .data_loader import DataLoader
from .modeling import Modeling
from .quality import Quality
from .recursive_backtesting import RecursiveBacktester
from .reporting import Reporting


class Pipeline:
    """Ejecuta carga, auditoría, preparación, modelado y generación de reportes."""

    def __init__(self, config=None) -> None:
        """Usa la configuración predeterminada cuando no se proporciona una."""
        self.config = config or Config()
        self.logger = logging.getLogger(__name__)

    def run(self, source, output="output"):
        """Ejecuta el flujo y devuelve el pronóstico final por categoría."""
        self.logger.info("Iniciando pipeline para la fuente '%s'.", source)
        raw_data = DataLoader().load(source)
        audit = Quality().check(raw_data)
        cleaned_data = Cleaning().run(raw_data)
        features = FeatureBuilder().build(cleaned_data)

        scores, forecast, actuals = Modeling().run(
            features,
            self.config.horizon,
            self.config.test_months,
        )
        recursive_results = {}
        if self.config.enable_recursive_backtest:
            predictions, metrics, steps = RecursiveBacktester(
                self.config.recursive_horizons,
                self.config.recursive_min_train,
                self.config.recursive_step,
            ).run(features)
            recursive_results = {
                "recursive_metrics": metrics,
                "recursive_predictions": predictions,
                "recursive_by_step": steps,
            }

        Reporting().save(
            features,
            scores,
            forecast,
            actuals,
            audit,
            output,
            **recursive_results,
        )
        self.logger.info("Pipeline completado; resultados guardados en '%s'.", output)
        return forecast
