# Diccionario de variables: `data/modelo/dataset_modelo.parquet`

Generado con `modelado.features.escribir_diccionario()`. Variables externas que no existen en el repositorio y no se incluyen: RONI, tipo de cambio y petróleo.

| Variable | Descripción | Fuente | Rezago (meses) | Uso |
|---|---|---|---|---|
| `producto_id` | Id corto del producto (el de la selección y de ingest/productos.yml) | modelado/seleccion_productos.csv | - | identificador |
| `grupo` | Grupo de alimentos: granos, vegetales, frutas, pecuarios, hierbas | modelado/seleccion_productos.csv | - | identificador |
| `fecha` | Mes, siempre el día 1 | MAGA | - | identificador |
| `precio` | Precio mensual al mayorista en GTQ, ya interpolado o corregido | MAGA | 0 (mes actual) | objetivo (en quetzales) |
| `imputado` | True si el precio se interpoló (hueco de 1 o 2 meses) | calculado | - | control |
| `corregido` | True si el precio era un error de captura y se corrigió (ver correcciones.csv) | calculado | - | control |
| `log_precio` | Logaritmo natural del precio. El modelo lo pronostica; se regresa a quetzales con exp() | calculado | 0 (mes actual) | objetivo |
| `cambio_pct` | Cambio porcentual del precio contra el mes anterior | calculado | 0 (mes actual) | volatilidad y alertas; no usar como predictor del mismo mes |
| `mes` | Mes del año, 1 a 12 | calendario | 0 (se conoce de antemano) | predictor |
| `trimestre` | Trimestre, 1 a 4 | calendario | 0 (se conoce de antemano) | predictor |
| `epoca_lluvia` | 1 de mayo a octubre, 0 de noviembre a abril | calendario | 0 (se conoce de antemano) | predictor |
| `lag_1` | log del precio real de hace 1 mes (último valor real conocido) | calculado | 1 | predictor |
| `lag_2` | log del precio real de hace 2 meses (último valor real conocido) | calculado | 2 | predictor |
| `lag_3` | log del precio real de hace 3 meses (último valor real conocido) | calculado | 3 | predictor |
| `lag_6` | log del precio real de hace 6 meses (último valor real conocido) | calculado | 6 | predictor |
| `lag_12` | log del precio real de hace 12 meses (último valor real conocido) | calculado | 12 | predictor |
| `media_movil_3` | Promedio de lag_1, lag_2 y lag_3 (solo meses pasados) | calculado | 1 a 3 | predictor |
| `region_clima` | Región productora usada para la lluvia; vacía si el producto no depende de la lluvia local | modelado/regiones_productos.yml | - | identificador |
| `lluvia_anom_lag_1` | Lluvia de la región hace 1 mes menos el promedio de ese mes en los años anteriores (mm) | Open-Meteo ERA5 (ingest/clima.py, data/procesado/clima_region.csv) | 1 | predictor |
| `lluvia_anom_lag_2` | Lluvia de la región hace 2 meses menos el promedio de ese mes en los años anteriores (mm) | Open-Meteo ERA5 (ingest/clima.py, data/procesado/clima_region.csv) | 2 | predictor |
| `lluvia_anom_lag_3` | Lluvia de la región hace 3 meses menos el promedio de ese mes en los años anteriores (mm) | Open-Meteo ERA5 (ingest/clima.py, data/procesado/clima_region.csv) | 3 | predictor |
| `evento_clima` | 1 si el mes está dentro de un evento de tipo clima | ingest/eventos.yml | 0 (escenario: en el pronóstico normal vale 0) | predictor de escenario |
| `evento_social` | 1 si el mes está dentro de un evento de tipo social | ingest/eventos.yml | 0 (escenario: en el pronóstico normal vale 0) | predictor de escenario |
| `evento_sanitario` | 1 si el mes está dentro de un evento de tipo sanitario | ingest/eventos.yml | 0 (escenario: en el pronóstico normal vale 0) | predictor de escenario |
| `evento_economico` | 1 si el mes está dentro de un evento de tipo economico | ingest/eventos.yml | 0 (escenario: en el pronóstico normal vale 0) | predictor de escenario |
