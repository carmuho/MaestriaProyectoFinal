import logging
import sqlite3

import pandas as pd
import pytest

from src.data_loader import DataLoader


@pytest.mark.parametrize("extension", [".csv", ".xlsx", ".parquet", ".sqlite"])
def test_loader_reads_supported_formats(tmp_path, extension):
    expected = pd.DataFrame(
        {"fecha": ["2024-01-01"], "categoria": ["hogar"], "unidades": [10]}
    )
    path = tmp_path / f"ventas{extension}"

    if extension == ".csv":
        expected.to_csv(path, index=False)
    elif extension == ".xlsx":
        expected.to_excel(path, index=False)
    elif extension == ".parquet":
        expected.to_parquet(path, index=False)
    else:
        with sqlite3.connect(path) as connection:
            expected.to_sql("ventas", connection, index=False)

    pd.testing.assert_frame_equal(DataLoader().load(path), expected)


def test_loader_logs_and_propagates_unsupported_format(tmp_path, caplog):
    path = tmp_path / "ventas.txt"
    path.write_text("datos", encoding="utf-8")

    with caplog.at_level(logging.ERROR, logger="src.data_loader"):
        with pytest.raises(ValueError, match="Formato de archivo no soportado"):
            DataLoader().load(path)

    assert "No se pudieron leer datos" in caplog.text


def test_loader_logs_and_propagates_missing_file(tmp_path, caplog):
    path = tmp_path / "inexistente.csv"

    with caplog.at_level(logging.ERROR, logger="src.data_loader"):
        with pytest.raises(FileNotFoundError):
            DataLoader().load(path)

    assert "No se pudieron leer datos" in caplog.text
