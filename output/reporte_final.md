# Reporte de pronóstico de ventas por categoría

## Calidad de datos
{"filas": 192, "duplicados": 0, "faltantes": {"fecha": 0, "categoria": 0, "unidades": 0}, "fechas_invalidas": 0, "unidades_negativas": 0, "unidades_no_numericas_o_faltantes": 0, "unidades_infinitas": 0}

## Desempeño por categoría
| Categoría | Modelo | MAE | RMSE | R² | WAPE (%) |
|---|---|---:|---:|---:|---:|
| Bebidas | random_forest | 14.84 | 22.51 | 0.725 | 3.97 |
| Cuidado Personal | ridge | 17.26 | 20.97 | 0.558 | 6.95 |
| Abarrotes | random_forest | 30.66 | 38.37 | 0.629 | 5.44 |
| Limpieza | random_forest | 49.63 | 57.85 | 0.141 | 15.21 |

## Patrones observados
Consultar demanda.png para identificar tendencias, estacionalidad y picos. Las causas comerciales requieren validación con datos reales.

## Interpretación
MAE indica error promedio en unidades; RMSE penaliza errores grandes; R² mide ajuste frente a la media y WAPE expresa error relativo acumulado. Consultar real_vs_predicho.png para identificar sesgos y errores puntuales.

## Backtesting recursivo de 3 y 6 meses
Consultar backtesting_3_vs_6.png y backtest_recursivo_metricas.csv. Los rezagos futuros se calculan recursivamente con predicciones anteriores.

## Limitaciones y recomendaciones
- Los datos generados son sintéticos; no representan operaciones reales.
- Validar con datos históricos reales y un periodo de prueba independiente.
- Ampliar a categoría y sucursal, incorporando existencias, promociones y agotados.
- Comparar precisión por categoría y horizonte antes de usar pronósticos para inventario.