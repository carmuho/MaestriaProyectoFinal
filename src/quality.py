"""Inspección de integridad para los datos de ventas de entrada."""

import logging
from typing import Any, Dict

import numpy as np
import pandas as pd


class Quality:
    """Calcula indicadores de calidad sin modificar el DataFrame recibido."""

    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)

    def check(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Resume problemas comunes y exige las columnas base del proyecto."""
        required = {"fecha", "categoria", "unidades"}
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise ValueError("Los datos deben ser un DataFrame no vacío")
        if not required.issubset(data.columns):
            missing = required.difference(data.columns)
            raise ValueError(f"Faltan columnas requeridas: {missing}")

        units = pd.to_numeric(data["unidades"], errors="coerce")
        audit = {
            "filas": len(data),
            "duplicados": int(data.duplicated().sum()),
            "faltantes": data.isna().sum().to_dict(),
            "fechas_invalidas": int(
                pd.to_datetime(data["fecha"], errors="coerce").isna().sum()
            ),
            "unidades_negativas": int((units < 0).sum()),
            "unidades_no_numericas_o_faltantes": int(units.isna().sum()),
            "unidades_infinitas": int(np.isinf(units).sum()),
        }
        self.logger.debug("Auditoría de calidad completada para %d filas.", len(data))
        return audit
