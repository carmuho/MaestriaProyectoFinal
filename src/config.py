"""Configuración validada para el pronóstico y sus evaluaciones."""

from dataclasses import dataclass
import logging
from typing import Tuple

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Config:
    """Agrupa los horizontes y opciones que gobiernan el pipeline."""

    horizon: int = 3
    test_months: int = 6
    recursive_horizons: Tuple[int, ...] = (3, 6)
    recursive_min_train: int = 18
    recursive_step: int = 3
    enable_recursive_backtest: bool = True

    def __post_init__(self) -> None:
        """Rechaza configuraciones que producirían ventanas de pronóstico inválidas."""
        if (
            self.horizon < 1
            or self.test_months < 2
            or self.recursive_min_train < 6
            or self.recursive_step < 1
            or not self.recursive_horizons
            or any(horizon < 1 for horizon in self.recursive_horizons)
        ):
            logger.error("Configuración de pronóstico inválida: %s", self)
            raise ValueError(
                "Configuración de horizontes, entrenamiento o prueba inválida"
            )
