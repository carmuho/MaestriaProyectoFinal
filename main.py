"""Punto de entrada para el pronóstico de ventas por categoría."""

import argparse
import logging
from typing import Optional, Sequence

from src import Pipeline
from src.config import Config
from src.error_handler import ErrorHandler
from src.generate_sample_data import SampleDataConfig, save_sample_data


class SalesForecastApp:
    """Configura y ejecuta el pronóstico desde la línea de comandos."""

    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)
        self.error_handler = ErrorHandler(self.logger)

    @staticmethod
    def _create_parser() -> argparse.ArgumentParser:
        """Define las opciones disponibles para ejecutar el pipeline."""
        parser = argparse.ArgumentParser(
            description="Pronóstico de ventas por categoría"
        )
        parser.add_argument(
            "--input",
            help="Archivo de entrada con el histórico de ventas.",
        )
        parser.add_argument(
            "--output",
            default="output",
            help="Directorio donde se guardarán los resultados (por defecto: output).",
        )
        parser.add_argument(
            "--horizon",
            type=int,
            default=3,
            help="Número de meses a pronosticar (por defecto: 3).",
        )
        parser.add_argument(
            "--test-months",
            type=int,
            default=6,
            help="Meses reservados para la evaluación (por defecto: 6).",
        )
        parser.add_argument(
            "--recursive-step",
            type=int,
            default=3,
            help="Tamaño de paso del backtesting recursivo (por defecto: 3).",
        )
        parser.add_argument(
            "--recursive-min-train",
            type=int,
            default=18,
            help="Mínimo de meses de entrenamiento recursivo (por defecto: 18).",
        )
        parser.add_argument(
            "--skip-recursive-backtest",
            action="store_true",
            help="Omite el backtesting recursivo.",
        )
        parser.add_argument(
            "--missing-rate",
            type=float,
            default=0,
            help="Proporción de unidades faltantes en los datos sintéticos.",
        )
        parser.add_argument(
            "--invalid-date-rate",
            type=float,
            default=0,
            help="Proporción de fechas no interpretables en los datos sintéticos.",
        )
        parser.add_argument(
            "--missing-date-rate",
            type=float,
            default=0,
            help="Proporción de fechas vacías en los datos sintéticos.",
        )
        parser.add_argument(
            "--duplicate-rate",
            type=float,
            default=0,
            help="Proporción de registros duplicados en los datos sintéticos.",
        )
        parser.add_argument(
            "--outlier-rate",
            type=float,
            default=0,
            help="Proporción de unidades atípicas en los datos sintéticos.",
        )
        return parser

    def run(self, argv: Optional[Sequence[str]] = None) -> int:
        """Ejecuta el flujo y devuelve un código de salida apto para la CLI."""
        args = self._create_parser().parse_args(argv)

        try:
            anomaly_rates = (
                args.missing_rate,
                args.invalid_date_rate,
                args.missing_date_rate,
                args.duplicate_rate,
                args.outlier_rate,
            )
            source = args.input
            if source is None:
                self.logger.info("No se indicó entrada; se generarán datos de ejemplo.")
                sample_config = SampleDataConfig(
                    missing_rate=args.missing_rate,
                    invalid_date_rate=args.invalid_date_rate,
                    missing_date_rate=args.missing_date_rate,
                    duplicate_rate=args.duplicate_rate,
                    outlier_rate=args.outlier_rate,
                )
                source = str(save_sample_data(config=sample_config))
            elif any(anomaly_rates):
                raise ValueError(
                    "Las tasas de anomalías solo se aplican al generar datos "
                    "sintéticos; omita --input para utilizarlas."
                )

            config = Config(
                horizon=args.horizon,
                test_months=args.test_months,
                recursive_step=args.recursive_step,
                recursive_min_train=args.recursive_min_train,
                enable_recursive_backtest=not args.skip_recursive_backtest,
            )

            self.logger.info(
                "Iniciando pronóstico desde '%s'; resultados en '%s'.",
                source,
                args.output,
            )
            result = Pipeline(config).run(source, args.output)
            print(result.to_string(index=False))
            self.logger.info("El pronóstico finalizó correctamente.")
            return 0
        except Exception as error:
            self.error_handler.handle(error, "No se pudo completar el pronóstico")
            return 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Configura el registro de eventos y ejecuta la aplicación."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    return SalesForecastApp().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
