import pandas as pd
from src.config import Config
from src.generate_sample_data import (
    SampleDataConfig,
    SampleDataGenerator,
    generate_sample_data,
    save_sample_data,
)
from src.pipeline import Pipeline
from src.backtesting import HistoricalBacktester
from src.cleaning import Cleaning
from src.Featurebuilder import FeatureBuilder

def test_complete_pipeline(tmp_path):
    source=save_sample_data(
        tmp_path/'dummy.csv',
        SampleDataConfig(
            months=36,
            seed=21,
            invalid_date_rate=0.1,
            missing_date_rate=0.1,
        ),
    )
    out=tmp_path/'output';forecast=Pipeline(Config(recursive_step=6)).run(source,out)
    assert len(forecast)==12
    for name in ['demanda.png','errores.png','real_vs_predicho.png','backtesting_3_vs_6.png','reporte_final.md','metricas.csv','backtest_recursivo_metricas.csv']:
        assert (out/name).is_file() and (out/name).stat().st_size>0
    assert set(pd.read_csv(out/'backtest_recursivo_metricas.csv').horizonte)=={3,6}

def test_without_recursive(tmp_path):
    source=save_sample_data(tmp_path/'dummy.csv',SampleDataConfig(months=36))
    out=tmp_path/'out';Pipeline(Config(enable_recursive_backtest=False)).run(source,out)
    assert (out/'real_vs_predicho.png').exists()
    assert not (out/'backtesting_3_vs_6.png').exists()

def test_sample_data_generator_class(tmp_path):
    config=SampleDataConfig(months=27,seed=12)
    generator=SampleDataGenerator()
    expected=generator.generate(config)
    output=generator.save(tmp_path/'ventas.parquet',config)
    pd.testing.assert_frame_equal(pd.read_parquet(output),expected)

def test_sample_data_generator_can_create_invalid_and_missing_dates():
    config=SampleDataConfig(
        months=27,
        missing_rate=0,
        invalid_date_rate=0.1,
        missing_date_rate=0.1,
        duplicate_rate=0,
        outlier_rate=0,
    )
    data=generate_sample_data(config)
    parsed_dates=pd.to_datetime(data.fecha,errors='coerce')

    assert data.fecha.eq('fecha_invalida').sum()==10
    assert data.fecha.isna().sum()==10
    assert parsed_dates.isna().sum()==20

def test_cleaning_repairs_generated_invalid_and_missing_dates():
    config=SampleDataConfig(
        months=36,
        seed=12,
        missing_rate=0,
        invalid_date_rate=0.1,
        missing_date_rate=0.1,
        duplicate_rate=0,
        outlier_rate=0,
    )
    corrupted=generate_sample_data(config)
    expected=generate_sample_data(
        SampleDataConfig(
            months=36,
            seed=12,
            missing_rate=0,
            invalid_date_rate=0,
            missing_date_rate=0,
            duplicate_rate=0,
            outlier_rate=0,
        )
    )

    cleaned=Cleaning().run(corrupted)
    features=FeatureBuilder().build(cleaned)

    assert len(cleaned)==len(expected)
    assert cleaned.fecha.notna().all()
    pd.testing.assert_series_equal(
        cleaned.fecha.reset_index(drop=True),
        pd.to_datetime(expected.fecha),
    )
    assert not features.empty

def test_historical_backtesting_with_dummy():
    raw=generate_sample_data(SampleDataConfig(months=36))
    features=FeatureBuilder().build(Cleaning().run(raw))
    pred,metrics=HistoricalBacktester(min_train=18,step=6).run(features)
    assert (pred.entrenamiento_hasta<pred.mes).all()
    assert not metrics.empty
