import logging

from main import SalesForecastApp
from src.generate_sample_data import SampleDataConfig


def test_app_logs_pipeline_errors_and_returns_failure(monkeypatch, caplog):
    class FailingPipeline:
        def __init__(self, config):
            pass

        def run(self, source, output):
            raise RuntimeError("fallo de prueba")

    monkeypatch.setattr("main.Pipeline", FailingPipeline)

    with caplog.at_level(logging.ERROR):
        exit_code = SalesForecastApp().run(["--input", "ventas.csv"])

    assert exit_code == 1
    assert "No se pudo completar el pronóstico: fallo de prueba" in caplog.text


def test_app_passes_anomaly_rates_to_synthetic_data_generator(monkeypatch):
    captured = {}

    def fake_save_sample_data(config):
        captured["config"] = config
        return "data/ventas_sinteticas.csv"

    class Forecast:
        def to_string(self, index):
            return "forecast"

    class SuccessfulPipeline:
        def __init__(self, config):
            pass

        def run(self, source, output):
            assert source == "data/ventas_sinteticas.csv"
            return Forecast()

    monkeypatch.setattr("main.save_sample_data", fake_save_sample_data)
    monkeypatch.setattr("main.Pipeline", SuccessfulPipeline)

    exit_code = SalesForecastApp().run(
        [
            "--missing-rate",
            "0.01",
            "--invalid-date-rate",
            "0.02",
            "--missing-date-rate",
            "0.03",
            "--duplicate-rate",
            "0.04",
            "--outlier-rate",
            "0.05",
        ]
    )

    assert exit_code == 0
    assert captured["config"] == SampleDataConfig(
        missing_rate=0.01,
        invalid_date_rate=0.02,
        missing_date_rate=0.03,
        duplicate_rate=0.04,
        outlier_rate=0.05,
    )


def test_app_rejects_anomaly_rates_with_explicit_input(monkeypatch):
    class UnexpectedPipeline:
        def __init__(self, config):
            raise AssertionError("El pipeline no debe iniciarse")

    monkeypatch.setattr("main.Pipeline", UnexpectedPipeline)

    exit_code = SalesForecastApp().run(
        ["--input", "ventas.csv", "--invalid-date-rate", "0.1"]
    )

    assert exit_code == 1
