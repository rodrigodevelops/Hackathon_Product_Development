# Modelado

| Archivo | Qué hace |
|---|---|
| `notebooks/01_exploracion_datos.ipynb` | Dónde están los datos, columnas y tipos |
| `notebooks/02_seleccion_productos.ipynb` | Una serie por producto, calidad y prioridad de productos |
| `notebooks/03_preparacion_serie.ipynb` | Revisión paso a paso de la preparación de la serie |
| `notebooks/04_esquema_evaluacion.ipynb` | Periodos, backtesting, métricas y líneas base |
| `notebooks/05_modelos.ipynb` | Comparación de modelos y ganador del backtesting |
| `notebooks/06_afinado_y_eleccion.ipynb` | Afinado, elección, validación final y revisión |
| `seleccion_productos.csv` | Productos con prioridad y su evidencia |
| `features.py` | `construir_dataset()`: la tabla para el modelo |
| `evaluacion.py` | `evaluar_backtesting()`: la forma común de medir todos los modelos |
| `modelos/` | Un archivo por modelo, todos con la misma interfaz |
| `comparar.py` | Corre los modelos en orden y arma la tabla comparativa |
| `afinar.py` | Afina el mejor modelo con pocas combinaciones, sin usar la prueba |
| `elegir.py` | Criterio de elección, confianza por producto y validación final (una vez) |
| `confianza_productos.csv` | Confianza de cada producto: "baja" si ningún modelo le gana al ingenuo |
| `regiones_productos.yml` | Región productora de cada producto, para la lluvia (propuesta a validar) |
| `diccionario_variables.md` | Nombre, descripción, fuente y rezago de cada columna del dataset |
| `tests/` | Pruebas de `features.py`, `evaluacion.py` y los modelos (`python -m pytest modelado`) |

## Construir el dataset

```
pip install -r ingest/requirements.txt -r modelado/requirements.txt
python -m modelado.features                      # los 20 productos de mayor prioridad
python -m modelado.features --max-prioridad 0    # todos los productos con prioridad
```

Escribe en `data/modelo/` (git lo ignora):

| Archivo | Contenido |
|---|---|
| `dataset_modelo.parquet` | Una fila por producto y mes |
| `correcciones.csv` | Cada error de captura corregido: producto, mes, valor original y corregido |
| `series.csv` | Por producto: meses, interpolados, recorte o descarte |
| `manifiesto.json` | Filas, rango de fechas, fuente y `version` del dataset |

**Fuente de los datos:** usa `data/procesado/` si existe (lo deja `dvc pull` o el DAG). Si no, descarga el
archivo del MAGA y la lluvia de Open-Meteo con las funciones de `ingest/` y los guarda en `data/cache/`.

### Desde Airflow o la API

```python
from modelado.features import construir_dataset, filas_para_entrenar

res = construir_dataset(max_prioridad=20, fuente="procesado")   # falla si no está data/procesado
entrenar = filas_para_entrenar(res.dataset)                     # sin las filas que no tienen rezagos
```

`construir_dataset()` también recibe las tablas ya cargadas (`precios`, `eventos`, `lluvia`, `regiones`), por
ejemplo para preparar las últimas filas antes de pronosticar. Para usarla en Airflow hay que agregar
`pyarrow` a `airflow/requirements.txt` (para guardar el parquet).

## Versionar con DVC

Hace falta el token de DagsHub (ver la sección DVC del README principal). Con el token configurado:

```
python -m modelado.features
dvc add data/modelo
git add data/modelo.dvc data/.gitignore
git commit -m "Datos: dataset del modelo"
dvc push
dvc status -c          # debe decir "in sync"; si no, repetir dvc push
git push
```

**Nunca hacer `git push` si `dvc push` falló:** los demás no podrían bajar el dataset. Registrar en MLflow la
`version` de `data/modelo/manifiesto.json` junto con la de `data/procesado`.

## Reglas de la preparación

1. **Calendario completo** por producto, del primer al último mes: los meses sin dato quedan vacíos.
2. **Errores de captura:** un precio 3 veces mayor o menor que el mes anterior y el siguiente se reemplaza por
   el promedio de los dos, salvo durante un evento de `ingest/eventos.yml` o el mes siguiente.
3. **Huecos:** de 1 o 2 meses se interpolan (`imputado = True`). Si hay uno más largo, la serie empieza después
   del último. Una serie de menos de 60 meses después del recorte se descarta.
4. `log_precio` (objetivo) y `cambio_pct` (no es predictor del mismo mes).
5. `mes`, `trimestre`, `epoca_lluvia`.
6. Rezagos 1, 2, 3, 6 y 12 del log del precio y `media_movil_3`, por producto. **Se calculan con el último
   precio real**: un mes interpolado o corregido usa el mes siguiente y no puede ser rezago.
7. Lluvia: anomalía contra el promedio del mismo mes en los años anteriores, por región, con rezago de 1 a 3
   meses. RONI, tipo de cambio y petróleo no existen en el repositorio.
8. Eventos: una columna 0/1 por tipo. En el pronóstico normal valen 0.

## Evaluación

Todos los modelos se miden igual, con `modelado/evaluacion.py`:

```
python -m modelado.evaluacion      # corre las líneas base (ingenuo e ingenuo estacional)
```

```python
from modelado import evaluacion as E

res = E.evaluar_backtesting(modelo, dataset, horizontes=[1, 2, 3])
carpeta = E.guardar_resultados(res)        # data/modelo/evaluacion/<modelo>/
E.registrar_en_mlflow(res, carpeta)        # dentro de un run de MLflow
```

El modelo necesita `nombre`, `entrenar(datos)` y `pronosticar(datos, horizonte)`, que devuelve `producto_id`,
`fecha` (mes pronosticado), `precio`, `lim_inf` y `lim_sup` en quetzales (intervalo al 80 %). Si tiene un atributo `semilla`, el
backtesting lo fija.

| Regla | Valor |
|---|---|
| Validación final | Últimos 3 meses. Solo con el ganador: `evaluar_validacion_final(..., confirmar=True)` |
| Prueba | Los 36 meses anteriores (24 si al entrenamiento inicial le quedan menos de 60) |
| Backtesting | Origen móvil, ventana expansiva, horizontes 1 a 3 sobre los mismos meses |
| Fuga | El modelo solo ve filas hasta el origen; un mes interpolado o corregido queda vacío hasta que existe el dato que usa |
| Métricas | MAPE (principal), MAE, cobertura al 80 %, ancho del intervalo, sesgo y mejora sobre el ingenuo, en quetzales y solo con precios reales |
| Reporte | Global, por horizonte, por producto y por producto y horizonte |
| Semilla | 42, antes de cada entrenamiento |

Líneas base con los 20 productos (prueba 2023-05 a 2026-04): ingenuo MAPE 23.2 % (16.3 % a 1 mes) y
cobertura 73 %; ingenuo estacional 28.4 %.

## Modelos

| Archivo | Modelo (nombre) |
|---|---|
| `modelos/ingenuo.py` | Último precio conocido (`ingenuo`) |
| `modelos/ingenuo_estacional.py` | Mismo mes del año anterior (`ingenuo_estacional`) |
| `modelos/sarima.py` | SARIMA por producto sobre el log, órdenes con `auto_arima` una vez, respaldo estacional si falla (`sarima`) |
| `modelos/prophet_producto.py` | Prophet por producto, estacionalidad anual, escala de cambios elegida en el entrenamiento inicial (`prophet`, `prophet_eventos`) |
| `modelos/lightgbm_global.py` | LightGBM global sobre el cambio logarítmico, directo por horizonte, cuantiles calibrados (`lightgbm`, `lightgbm_externas`, `lightgbm_eventos`) |

```
python -m modelado.comparar                          # todos, en orden (unos 25 minutos)
python -m modelado.comparar --modelos sarima lightgbm
```

Guarda cada modelo en `data/modelo/evaluacion/<modelo>/` (incluye `diagnostico_*.csv`: órdenes y fallos de
SARIMA, escala de Prophet, importancia de LightGBM) y la comparación en `comparacion.csv` y
`comparacion_por_producto.csv`. Con `MLFLOW_TRACKING_URI` definida registra un run por modelo en el
experimento `precio_alerta_backtesting`, con `datos_version`.

Para agregar un modelo: un archivo nuevo en `modelos/` con la interfaz, su nombre en `ORDEN` y en `crear()`
(`modelos/__init__.py`).

## Afinado y elección

```
python -m modelado.afinar               # combinaciones de LightGBM en 2020-02 a 2023-01 (antes de la prueba)
python -m modelado.comparar --modelos lightgbm_afinado
python -m modelado.elegir --validar     # ganador, confianza por producto y validación final (una sola vez)
```

Criterio, en orden: menor MAPE (empate dentro de 1 %), cobertura más cercana a 80 % (empate dentro de 1
punto), el más simple. **Ganador: `lightgbm_afinado`**: MAPE 18.8 % y cobertura 80.5 % en la prueba; en la
validación final, MAPE 16.4 % contra 25.2 % del ingenuo. Baja confianza: pargo y arroz.
