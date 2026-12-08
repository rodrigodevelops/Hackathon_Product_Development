# Tablas para la defensa

Generadas con `python -m modelado.defensa` a partir de MLflow (`mlflow.search_runs()`). Los CSV de esta carpeta traen además el `run_id` de cada fila.

## Comparación de modelos (pronostico-modelos, periodo de prueba)

| modelo | familia | etapa | mape | mape_h1 | mape_h2 | mape_h3 | mae | cobertura_80 | ancho_intervalo_pct | sesgo_pct | mejora_vs_ingenuo_pct | minutos | n_variables |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ingenuo | ingenuo | línea base | 23.24 | 16.27 | 24.74 | 28.71 | 63.99 | 73.42 | 59.43 | 5.42 | 0.00 | 0.51 | 1 |
| ingenuo_estacional | ingenuo | línea base | 28.44 | 28.44 | 28.44 | 28.44 | 82.98 | 69.78 | 75.88 | 3.77 | -22.39 | 0.54 | 1 |
| sarima | sarima | candidato | 19.17 | 14.84 | 20.42 | 22.25 | 54.86 | 76.20 | 53.26 | -0.98 | 17.52 | 20.82 | 1 |
| prophet | prophet | candidato | 24.32 | 23.82 | 24.37 | 24.76 | 81.80 | 57.22 | 54.32 | -3.88 | -4.64 | 2.66 | 1 |
| prophet_eventos | prophet | candidato | 24.15 | 23.66 | 24.18 | 24.61 | 81.51 | 56.94 | 53.93 | -3.98 | -3.91 | 3.10 | 5 |
| lightgbm | lightgbm | candidato | 18.76 | 14.62 | 20.28 | 21.36 | 54.03 | 75.21 | 49.34 | 3.03 | 19.30 | 1.84 | 12 |
| lightgbm_externas | lightgbm | candidato | 18.79 | 14.66 | 20.35 | 21.36 | 54.29 | 74.32 | 48.34 | 2.90 | 19.16 | 2.17 | 15 |
| lightgbm_eventos | lightgbm | candidato | 18.72 | 14.71 | 20.03 | 21.41 | 53.70 | 74.98 | 48.62 | 2.98 | 19.46 | 2.18 | 19 |
| lightgbm_afinado | lightgbm | candidato | 18.76 | 14.62 | 20.28 | 21.36 | 54.03 | 80.50 | 56.80 | 3.03 | 19.30 | 2.05 | 12 |

## MAPE por producto en la prueba (%)

| producto_id | ingenuo | ingenuo_estacional | sarima | prophet | prophet_eventos | lightgbm | lightgbm_externas | lightgbm_eventos | lightgbm_afinado |
|---|---|---|---|---|---|---|---|---|---|
| arroz | 0.9 | 4.9 | 0.9 | 3.5 | 3.6 | 1.0 | 1.0 | 1.0 | 1.0 |
| cebolla-con-tallo | 12.5 | 18.8 | 14.4 | 36.1 | 35.6 | 12.1 | 12.2 | 12.5 | 12.1 |
| chile-pimiento | 43.0 | 47.8 | 43.0 | 28.4 | 28.0 | 34.0 | 32.6 | 33.7 | 34.0 |
| cilantro | 33.7 | 38.9 | 29.0 | 30.6 | 30.6 | 27.8 | 27.6 | 27.3 | 27.8 |
| frijol-negro | 5.3 | 14.7 | 4.5 | 17.7 | 18.2 | 4.7 | 4.5 | 4.5 | 4.7 |
| frijol-rojo | 3.9 | 8.6 | 3.2 | 17.2 | 16.7 | 4.1 | 4.2 | 4.3 | 4.1 |
| guisquil | 50.1 | 52.4 | 38.3 | 36.5 | 36.3 | 38.7 | 39.1 | 38.7 | 38.7 |
| lechuga-repollada | 25.8 | 29.7 | 30.7 | 32.3 | 31.3 | 21.8 | 21.1 | 21.6 | 21.8 |
| limon-persa | 53.4 | 26.5 | 21.4 | 32.4 | 32.0 | 23.4 | 23.4 | 23.0 | 23.4 |
| maiz-blanco | 5.8 | 8.9 | 6.6 | 17.7 | 16.9 | 5.7 | 5.8 | 5.7 | 5.7 |
| naranja-valencia | 19.6 | 17.8 | 14.8 | 22.5 | 22.5 | 14.7 | 14.5 | 14.5 | 14.7 |
| papa | 20.3 | 33.9 | 20.9 | 27.9 | 26.8 | 20.0 | 19.9 | 20.2 | 20.0 |
| papaya-tainung | 19.2 | 19.6 | 15.0 | 13.6 | 13.8 | 14.3 | 15.0 | 14.7 | 14.3 |
| pargo | 14.2 | 30.1 | 17.0 | 27.5 | 27.6 | 17.4 | 17.7 | 17.4 | 17.4 |
| pepino | 27.2 | 27.1 | 22.2 | 22.3 | 22.0 | 21.9 | 22.3 | 22.1 | 21.9 |
| platano-maduro | 4.6 | 10.6 | 4.1 | 12.3 | 12.4 | 4.2 | 4.5 | 4.5 | 4.2 |
| pollo | 1.3 | 4.1 | 1.2 | 3.2 | 3.2 | 1.3 | 1.3 | 1.3 | 1.3 |
| repollo | 40.5 | 62.9 | 33.9 | 41.1 | 41.3 | 37.0 | 36.8 | 35.8 | 37.0 |
| tomate | 48.7 | 61.1 | 30.5 | 32.3 | 32.2 | 38.5 | 39.2 | 39.0 | 38.5 |
| zanahoria | 30.9 | 47.5 | 30.0 | 35.5 | 35.9 | 30.1 | 30.8 | 30.5 | 30.1 |

## Ablación de variables (pronostico-variables, periodo de afinado)

| paso | corrida | grupo_agregado | n_variables | mape | mape_h1 | mape_h2 | mape_h3 | cambio_mape_pct | veredicto | cobertura_80 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 01 · rezagos | rezagos | 5 | 15.43 | 11.60 | 16.58 | 18.10 |  | punto de partida | 78.76 |
| 2 | 02 · + producto | producto | 6 | 14.48 | 11.16 | 15.29 | 17.00 | -6.12 | aporta | 74.38 |
| 3 | 03 · + medias | medias | 8 | 13.83 | 10.97 | 14.40 | 16.13 | -4.49 | aporta | 74.18 |
| 4 | 04 · + volatilidad | volatilidad | 9 | 13.77 | 10.95 | 14.35 | 16.01 | -0.46 | empate | 74.02 |
| 5 | 05 · + estacional | estacional | 10 | 13.40 | 10.67 | 13.99 | 15.52 | -2.71 | aporta | 75.05 |
| 6 | 06 · + calendario | calendario | 12 | 13.33 | 10.64 | 13.93 | 15.43 | -0.47 | empate | 77.16 |
| 7 | 07 · + lluvia | lluvia | 15 | 13.33 | 10.55 | 13.89 | 15.55 | -0.04 | empate | 78.09 |
| 8 | 08 · + eventos | eventos | 19 | 13.37 | 10.68 | 13.87 | 15.55 | 0.32 | empate | 77.37 |

## Ajuste de hiperparámetros (pronostico-ajuste, periodo de afinado)

| combinacion | corrida | elegida | cambios | mape | mape_h1 | mape_h2 | mape_h3 | cobertura_80 | ancho_intervalo_pct | mejora_vs_ingenuo_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| min_hoja_50 | lightgbm · min_hoja_50 | False | {'parametros': {'min_child_samples': 50}} | 13.27 | 10.63 | 13.76 | 15.42 | 75.15 | 41.54 | 28.17 |
| iter_600_lr_003 | lightgbm · iter_600_lr_003 | False | {'parametros': {'n_estimators': 600, 'learning_rate': 0.03}} | 13.28 | 10.67 | 13.79 | 15.37 | 75.82 | 42.08 | 28.14 |
| iter_250 | lightgbm · iter_250 | False | {'parametros': {'n_estimators': 250}} | 13.33 | 10.63 | 13.90 | 15.46 | 77.37 | 43.08 | 27.84 |
| calibrar_90 | lightgbm · calibrar_90 | False | {'nivel_calibracion': 0.9} | 13.33 | 10.64 | 13.93 | 15.43 | 87.24 | 54.12 | 27.83 |
| calibrar_85 | lightgbm · calibrar_85 | True | {'nivel_calibracion': 0.85} | 13.33 | 10.64 | 13.93 | 15.43 | 81.43 | 46.53 | 27.83 |
| recalibrar | lightgbm · recalibrar | False | {'recalibrar': True} | 13.33 | 10.64 | 13.93 | 15.43 | 77.47 | 43.04 | 27.83 |
| actual | lightgbm · actual | False | ninguno | 13.33 | 10.64 | 13.93 | 15.43 | 77.16 | 42.12 | 27.83 |
| hojas_31 | lightgbm · hojas_31 | False | {'parametros': {'num_leaves': 31}} | 13.35 | 10.78 | 13.94 | 15.33 | 76.23 | 40.95 | 27.73 |
| sin_producto | lightgbm · sin_producto | False | {'usar_producto': False} | 14.19 | 11.09 | 14.85 | 16.62 | 76.49 | 43.45 | 23.22 |

## Modelo registrado (precio_alerta)

| version | alias | modelo | entrenamiento_hasta | mape_prueba | cobertura_80_prueba | mape_validacion | cobertura_80_validacion | mejora_vs_ingenuo_validacion_pct | productos_servidos |
|---|---|---|---|---|---|---|---|---|---|
| 1 | champion | lightgbm_afinado | 2026-07 | 18.75 | 80.50 | 16.43 | 95.00 | 34.87 | 16 |
