"""Generación reproducible de datos sintéticos para demostración y pruebas."""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BASE = {
    "Abarrotes": 500,
    "Bebidas": 350,
    "Limpieza": 280,
    "Cuidado Personal": 220,
}


@dataclass(frozen=True)
class SampleDataConfig:
    """Parámetros que determinan el historial sintético y sus anomalías."""

    start: str = "2022-01-01"
    months: int = 48
    seed: int = 42
    noise: float = 0.08
    missing_rate: float = 0.0
    invalid_date_rate: float = 0.0
    missing_date_rate: float = 0.0
    duplicate_rate: float = 0.0
    outlier_rate: float = 0.0

    def __post_init__(self) -> None:
        """Valida las cantidades antes de iniciar la generación aleatoria."""
        rates = (
            self.missing_rate,
            self.invalid_date_rate,
            self.missing_date_rate,
            self.duplicate_rate,
            self.outlier_rate,
        )
        if (
            self.months < 27
            or self.seed < 0
            or not 0 <= self.noise <= 1
            or any(not 0 <= rate < 1 for rate in rates)
            or self.invalid_date_rate + self.missing_date_rate > 1
        ):
            logger.error("Configuración de datos sintéticos inválida: %s", self)
            raise ValueError("Configuración de datos sintéticos inválida")
        try:
            start_date = pd.Timestamp(self.start)
        except (TypeError, ValueError) as error:
            logger.error("Fecha de inicio inválida: %r", self.start)
            raise ValueError("La fecha de inicio no es válida") from error
        if start_date.day != 1:
            logger.error(
                "La fecha de inicio debe ser el primer día del mes: %r",
                self.start,
            )
            raise ValueError("La fecha de inicio debe ser el primer día del mes")


class SampleDataGenerator:
    """Genera y persiste datos sintéticos en formatos tabulares admitidos."""

    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)

    def generate(
        self, config: Optional[SampleDataConfig] = None
    ) -> pd.DataFrame:
        """Crea registros mensuales con estacionalidad, tendencia y ruido."""
        settings = config or SampleDataConfig()
        random = np.random.default_rng(settings.seed)
        rows = []

        for category, base_units in BASE.items():
            months = pd.date_range(
                settings.start, periods=settings.months, freq="MS"
            )
            for index, month in enumerate(months):
                seasonal = 1 + 0.15 * np.sin(2 * np.pi * (month.month - 1) / 12)
                holiday = 1.25 if month.month == 12 else 1
                trend = 1 + 0.004 * index
                noise = random.lognormal(0, settings.noise)
                units = max(0, round(base_units * seasonal * holiday * trend * noise))
                rows.append((month.strftime("%Y-%m-%d"), category, units))

        data = pd.DataFrame(rows, columns=["fecha", "categoria", "unidades"])
        count = len(data)
        if settings.outlier_rate:
            indexes = random.choice(
                count, int(count * settings.outlier_rate), replace=False
            )
            data.loc[indexes, "unidades"] *= 5
        if settings.missing_rate:
            indexes = random.choice(
                count, int(count * settings.missing_rate), replace=False
            )
            data.loc[indexes, "unidades"] = np.nan
        invalid_date_count = int(count * settings.invalid_date_rate)
        if invalid_date_count:
            invalid_indexes = random.choice(
                count, invalid_date_count, replace=False
            )
            data.loc[invalid_indexes, "fecha"] = "fecha_invalida"
        missing_date_count = int(count * settings.missing_date_rate)
        if missing_date_count:
            available_indexes = np.setdiff1d(
                np.arange(count),
                invalid_indexes if invalid_date_count else np.array([], dtype=int),
            )
            missing_indexes = random.choice(
                available_indexes, missing_date_count, replace=False
            )
            data.loc[missing_indexes, "fecha"] = np.nan
        if settings.duplicate_rate:
            indexes = random.choice(
                count, int(count * settings.duplicate_rate), replace=False
            )
            data = pd.concat([data, data.iloc[indexes]], ignore_index=True)

        self.logger.debug("Se generaron %d registros sintéticos.", len(data))
        return data

    def save(
        self,
        path: Union[str, Path] = "data/ventas_demo.csv",
        config: Optional[SampleDataConfig] = None,
    ) -> Path:
        """Guarda el conjunto generado como CSV, Excel o Parquet."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data = self.generate(config)
        suffix = output_path.suffix.lower()
        if suffix == ".csv":
            data.to_csv(output_path, index=False)
        elif suffix == ".xlsx":
            data.to_excel(output_path, index=False)
        elif suffix == ".parquet":
            data.to_parquet(output_path, index=False)
        else:
            self.logger.error(
                "Formato de salida no soportado para '%s'.", output_path
            )
            raise ValueError(
                f"Formato de salida no soportado: '{output_path.suffix}'"
            )

        self.logger.info("Datos sintéticos guardados en '%s'.", output_path)
        return output_path


def generate_sample_data(
    config: Optional[SampleDataConfig] = None,
) -> pd.DataFrame:
    """Mantiene la API funcional existente delegando en el generador de clase."""
    return SampleDataGenerator().generate(config)


def save_sample_data(
    path: Union[str, Path] = "data/ventas_demo.csv",
    config: Optional[SampleDataConfig] = None,
) -> Path:
    """Mantiene la API de guardado existente para los llamadores actuales."""
    return SampleDataGenerator().save(path, config)


class SampleDataCLI:
    """Interpreta las opciones de consola para generar un archivo de ejemplo."""

    @staticmethod
    def create_parser() -> argparse.ArgumentParser:
        """Construye el parser de opciones de generación de datos."""
        parser = argparse.ArgumentParser(
            description="Genera datos sintéticos de ventas"
        )
        parser.add_argument("--output", default="data/ventas_demo.csv")
        parser.add_argument("--months", type=int, default=48)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--missing-rate", type=float, default=0)
        parser.add_argument("--invalid-date-rate", type=float, default=0)
        parser.add_argument("--missing-date-rate", type=float, default=0)
        parser.add_argument("--duplicate-rate", type=float, default=0)
        parser.add_argument("--outlier-rate", type=float, default=0)
        return parser

    @classmethod
    def run(cls, argv=None) -> Path:
        """Valida argumentos y escribe el conjunto sintético solicitado."""
        args = cls.create_parser().parse_args(argv)
        config = SampleDataConfig(
            months=args.months,
            seed=args.seed,
            missing_rate=args.missing_rate,
            invalid_date_rate=args.invalid_date_rate,
            missing_date_rate=args.missing_date_rate,
            duplicate_rate=args.duplicate_rate,
            outlier_rate=args.outlier_rate,
        )
        return SampleDataGenerator().save(args.output, config)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    print(SampleDataCLI.run())
