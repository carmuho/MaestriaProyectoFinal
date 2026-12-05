"""Lectura de datos tabulares mediante lectores específicos por formato."""

import logging
import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Type, Union

import pandas as pd


class FileReader(ABC):
    """Interfaz común para los lectores de archivos compatibles."""

    @abstractmethod
    def read(self, path: Path) -> pd.DataFrame:
        """Lee el archivo indicado y devuelve sus datos como un DataFrame."""


class CSVReader(FileReader):
    """Carga archivos de valores separados por comas."""

    def read(self, path: Path) -> pd.DataFrame:
        return pd.read_csv(path)


class ExcelReader(FileReader):
    """Carga libros de Excel en formato XLS o XLSX."""

    def read(self, path: Path) -> pd.DataFrame:
        return pd.read_excel(path)


class ParquetReader(FileReader):
    """Carga archivos columnares Parquet."""

    def read(self, path: Path) -> pd.DataFrame:
        return pd.read_parquet(path)


class SQLiteReader(FileReader):
    """Carga la tabla de ventas de una base de datos SQLite."""

    def read(self, path: Path) -> pd.DataFrame:
        with sqlite3.connect(path) as connection:
            return pd.read_sql_query("SELECT * FROM ventas", connection)


class DataReaderFactory:
    """Selecciona el lector adecuado a partir de la extensión del archivo."""

    _readers: Dict[str, Type[FileReader]] = {
        ".csv": CSVReader,
        ".xls": ExcelReader,
        ".xlsx": ExcelReader,
        ".parquet": ParquetReader,
        ".sqlite": SQLiteReader,
        ".db": SQLiteReader,
    }

    @classmethod
    def create(cls, path: Path) -> FileReader:
        """Crea un lector compatible o informa si la extensión no está soportada."""
        reader_type = cls._readers.get(path.suffix.lower())
        if reader_type is None:
            raise ValueError(f"Formato de archivo no soportado: '{path.suffix}'")
        return reader_type()


class DataLoader:
    """Valida, registra y coordina la lectura de archivos tabulares."""

    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)

    def load(self, path: Union[str, Path]) -> pd.DataFrame:
        """Carga un archivo y deja registro de errores antes de propagarlos."""
        file_path = Path(path)
        try:
            if not file_path.is_file():
                raise FileNotFoundError(file_path)

            self.logger.info("Leyendo datos desde '%s'.", file_path)
            data = DataReaderFactory.create(file_path).read(file_path)
            self.logger.info(
                "Lectura completada desde '%s' (%d filas).",
                file_path,
                len(data),
            )
            return data
        except Exception:
            self.logger.exception("No se pudieron leer datos desde '%s'.", file_path)
            raise
