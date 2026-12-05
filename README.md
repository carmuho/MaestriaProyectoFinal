# Consultora México: Red Comercial Boreal

Framework modular de pronóstico mensual de unidades vendidas por categoría. Incluye generación de datos dummy, validación, limpieza, ingeniería de características, Ridge y Random Forest, métricas, backtesting histórico y recursivo, visualizaciones y reporte Markdown.

## Inicio rápido

```bash
python -m venv .venv
pip install -r requirements.txt
python main.py
python -m pytest -q
```

Sin `--input`, `main.py` genera datos **sintéticos** en `data/ventas_demo.csv`. Para datos reales: `python main.py --input data/ventas.csv --output output`. Columnas obligatorias: `fecha`, `categoria`, `unidades`.

El punto de entrada organiza la ejecución en `SalesForecastApp`; los eventos se registran con el módulo estándar `logging`. Si ocurre un error durante el pronóstico, se registra el contexto y la traza, y el proceso termina con código de salida `1`.

## Formatos de entrada

El cargador admite archivos CSV, Excel (`.xls` y `.xlsx`), Parquet (`.parquet`) y bases SQLite (`.sqlite` y `.db`). En una base SQLite, los datos se leen de la tabla `ventas`. Los formatos no admitidos y los errores de lectura se registran y se propagan para que la aplicación pueda notificarlos.

## Gráficas generadas automáticamente

- `output/demanda.png`: serie histórica por categoría.
- `output/errores.png`: MAE por modelo y categoría.
- `output/real_vs_predicho.png`: ventas reales y estimadas.
- `output/backtesting_3_vs_6.png`: MAE y WAPE por horizonte y modelo.

También se exportan CSV de métricas, pronósticos y backtesting, `calidad_datos.json` y `reporte_final.md`.

## Datos sintéticos

```bash
python -m src.generate_sample_data --output data/ventas_demo.csv --months 48 --seed 42
python -m src.generate_sample_data --output data/ventas_anomalias.csv --missing-rate 0.02 --duplicate-rate 0.02 --outlier-rate 0.01
python -m src.generate_sample_data --output data/fechas_anomalas.csv --invalid-date-rate 0.02 --missing-date-rate 0.02
```

`--invalid-date-rate` genera fechas no interpretables y `--missing-date-rate` fechas vacías; ambas opciones aceptan tasas desde 0 hasta menos de 1, y su suma no puede exceder 1. Los demás parámetros de anomalías también aceptan tasas desde 0 hasta menos de 1. `--missing-rate` conserva su función de generar unidades faltantes.

También se pueden pasar las tasas al punto de entrada para generar los datos y ejecutar el pronóstico en un solo comando (sin `--input`):

```bash
python main.py --invalid-date-rate 0.02 --missing-date-rate 0.02 --missing-rate 0.01 --duplicate-rate 0.02 --outlier-rate 0.01
```

**Limitaciones:** los resultados son demostrativos; la selección de modelos en la misma prueba es exploratoria. La evaluación recursiva utiliza ventanas expansivas y pronósticos encadenados; requiere historial mensual continuo. Antes de producción, reservar prueba independiente, validar con datos reales y considerar demanda perdida por agotamiento de inventario.
