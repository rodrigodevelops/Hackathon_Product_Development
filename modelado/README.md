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
| `seguimiento.py` | Registro en MLflow: experimentos, qué se guarda en cada corrida, prueba de conexión |
| `variables.py` | Ablación: grupos de variables agregados uno a uno a LightGBM |
| `servir.py` | El ganador como pyfunc de MLflow, con lo que necesita para pronosticar |
| `servicio_pronostico.py` | Lo único que llama la API: carga el modelo y da pronóstico, alertas, escenarios y contexto |
| `registrar.py` | Entrena el ganador con todos los datos, lo registra como `precio_alerta` y lo prueba |
| `entrenar.py` | `reentrenar()`: el reentrenamiento mensual que llama Airflow (DAG `reentrenar_modelo`) o la terminal |
| `defensa.py` | Tablas para la defensa sacadas de MLflow con `mlflow.search_runs()` |
| `defensa/` | Las tablas exportadas (CSV con `run_id` y `README.md`) |
| `alertas.py` | Regla de alertas, su calibración con el backtesting y `generar_alertas()` |
| `alertas.json` | La regla calibrada que usa la API |
| `escenarios.py` | Escenarios por análogo histórico, su revisión y `pronosticar_escenario()` |
| `explicacion.py` | Contexto para el LLM: variables (SHAP), comparación histórica y confianza |
| `confianza_productos.csv` | Confianza de cada producto: "baja" si ningún modelo le gana al ingenuo |
| `regiones_productos.yml` | Región productora de cada producto, para la lluvia (propuesta a validar) |
| `diccionario_variables.md` | Nombre, descripción, fuente y rezago de cada columna del dataset |
| `tests/` | Pruebas (`python -m pytest modelado`); `test_calidad_modelo.py` reúne las garantías del modelo y `test_entrenar.py` el reentrenamiento |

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
ejemplo para preparar las últimas filas antes de pronosticar. `airflow/requirements.txt` ya trae `pyarrow`,
`lightgbm` y `matplotlib` para el reentrenamiento.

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

# Con un nombre de corrida, además lo registra todo en MLflow (ver la sección MLflow):
res = E.evaluar_backtesting(modelo, dataset, nombre_corrida="sarima", experimento="pronostico-modelos")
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
`comparacion_por_producto.csv`. Con `MLFLOW_TRACKING_URI` definida registra una corrida por modelo en el
experimento `pronostico-modelos` (ver la sección MLflow).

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

## MLflow

El servidor es el servicio `mlflow` de `docker-compose.yml`: experimentos y Model Registry en la base `mlflow`
de Postgres, archivos en el volumen `mlartifacts` (`/mlartifacts` dentro del contenedor), servidos por HTTP
(`mlflow-artifacts:/...`), así que funcionan igual desde tu máquina y desde otros contenedores. La dirección sale
de `MLFLOW_TRACKING_URI`: `http://localhost:5000` en tu máquina (`.env`), `http://mlflow:5000` dentro de Docker.

```
docker compose up -d db mlflow
python -m modelado.seguimiento       # prueba de conexión: crea una corrida en "prueba-conexion"
```

### Experimentos

| Experimento | Corridas | Periodo |
|---|---|---|
| `pronostico-modelos` | Una por modelo (`ingenuo`, `sarima`, `lightgbm_afinado`...), `decisión · ganador` y `modelo final · <ganador>` | Prueba |
| `pronostico-variables` | `01 · rezagos`, `02 · + producto`... un grupo de variables más en cada paso, y `decisión · variables` | Afinado |
| `pronostico-ajuste` | `lightgbm · <combinación>` y `decisión · ajuste` | Afinado |
| `pronostico-reentrenamiento` | Cada mes: `candidato · <mes>`, `evaluación candidato · <mes>` (y `evaluación producción` si la receta cambió) y `decisión · <mes>`; o `sin_datos_nuevos` / `datos_invalidos` | Últimos 12 meses |

Las variables y los hiperparámetros se deciden en el periodo de afinado (antes de la prueba), para no
sobreajustar la prueba; la prueba solo compara modelos ya armados.

### Qué guarda cada corrida

| | |
|---|---|
| Parámetros | `modelo`, `familia`, `p_*` (hiperparámetros), `variables`, `n_variables`, `horizontes`, `entrenamiento_desde`, `prueba_desde`/`prueba_hasta`, `validacion_desde`/`validacion_hasta`, `semilla`, `datos_version`, `dataset_version`, `dvc_procesado_md5`, `git_commit` |
| Métricas | `mape`, `mae`, `cobertura_80`, `ancho_intervalo_pct`, `sesgo_pct`, `mejora_vs_ingenuo_pct`, por horizonte (`mape_h1`...) y por producto (`producto/<id>/mape`, `.../mejora_vs_ingenuo_pct`, `.../cobertura_80`) |
| Artefactos | `backtesting/` (detalle, métricas, periodos, config, diagnósticos) y `graficas/` (MAPE por producto y por horizonte) |
| Dataset | El dataset del modelo como entrada, con su huella |
| Etiquetas | `etapa`, `familia`, `periodo` y, en la ablación y el ajuste, el grupo o la combinación |

Las corridas `decisión · ...` guardan la tabla con que se decidió y el criterio (`decision/`).

### Correr todo

```
python -m modelado.comparar             # pronostico-modelos
python -m modelado.afinar               # pronostico-ajuste
python -m modelado.variables            # pronostico-variables
python -m modelado.elegir --validar     # decisión · ganador (la validación final no se repite)
python -m modelado.registrar            # precio_alerta, alias champion
python -m modelado.defensa              # modelado/defensa/
```

### El modelo para la API

`registrar.py` entrena el ganador con todos los datos y lo registra como `precio_alerta` (pyfunc de
`servir.py`, contrato 3). Trae como artefactos los árboles, la calibración del intervalo y la historia de
precios, así que la API no le manda nada más que `producto_id` y `horizonte`. Solo devuelve los productos en que
el ganador le gana al ingenuo en la prueba y los horizontes 1 a 3; para lo demás la API usa su ingenuo.
Antes de mover `champion` lo carga desde el registro y revisa que dé lo mismo que el modelo en memoria; el
alias solo se mueve si no hay champion o si el nuevo no tiene peor MAPE en la prueba.

### Lo que usa la API (`servicio_pronostico.py`)

La API no toca MLflow, los modelos ni el dataset: llama a `ServicioPronostico` (pronosticar, productos,
contexto_explicacion) y a `alertas()`, `regla_alerta()` y `escenario()`. El servicio carga el modelo una vez al
arrancar (o la copia de respaldo del volumen `modelo-respaldo`, o el ingenuo), arma las variables con
`features.construir_dataset()` a partir de los precios de Postgres que le pasa la API y llama a
`pronosticar_desde()` del modelo. Horizonte de 1 a 3 meses. El contrato está en `contracts/README.md`.

## Alertas, escenarios y explicación

### Alertas (`alertas.py`)

Regla, a 1 mes: alza esperada de 10 % o más, un intervalo que no prevé una baja de más de 20 % y un
producto que no es de baja confianza (el ganador no le gana al ingenuo). Nivel **alta** desde 20 %,
**media** entre 10 y 20 %. La baja es la regla espejo (oportunidad de compra).

La condición del intervalo como la pide la propuesta ("lim_inf por encima del precio actual") no se cumple
nunca en 36 meses: el intervalo al 80 % es ancho. Por eso se calibra con un margen.

```
python -m modelado.alertas --calibrar      # rejilla umbral × margen → alertas.json y MLflow (pronostico-alertas)
python -m modelado.alertas                 # alertas de hoy con el champion
python -m modelado.alertas --mes 2024-10   # las que se habrían emitido en un mes del backtesting
```

| Regla | Precisión | Subió | Sensibilidad | Alertas por mes (máx.) |
|---|---|---|---|---|
| 10 %, sin condición del intervalo | 0.66 | 0.73 | 0.31 | 2.2 (6) |
| **10 %, margen 20 % (elegida)** | **0.70** | **0.80** | **0.26** | **1.7 (5)** |
| 15 %, margen 15 % | 0.72 | 0.81 | 0.14 | 0.9 (4) |

Precisión: de las alertas, las que subieron 10 % o más. Criterio: entre las reglas con al menos 0.5
alertas por mes y como máximo 5 en un mes, la de mayor precisión; a menos de 0.03, la de mayor sensibilidad.
Es mejor pocas alertas confiables: avisa de una de cada cuatro alzas, pero 7 de cada 10 alertas aciertan.

### Escenarios (`escenarios.py`)

El modelo final no usa variables externas, así que los escenarios no cambian variables del modelo: al
pronóstico del modelo se le aplica el desvío que tuvo cada producto en un evento real. Se ofrecen
bloqueos 2023, Eta e Iota 2020 y COVID 2020; no hay escenarios de El Niño, sequía ni combustibles (sin
datos o sin efecto en el modelo). Antes de mostrarlo se revisa la dirección (en los bloqueos, 12 de 20
productos bajaron y no se aplican), la señal contra la variación normal y la magnitud contra el cambio
real. Siempre con confianza "baja".

```
python -m modelado.escenarios papa bloqueos-2023 --horizonte 1
python -m modelado.escenarios --revisar
```

### Contexto para el LLM (`explicacion.py`)

`/explain` devuelve `contexto`: las variables que más movieron el pronóstico (SHAP de LightGBM, calculado
por el modelo registrado con `explicar()`), el precio del mismo mes del año pasado y el promedio de 3
años, y el error del modelo en ese producto. Ejemplos reales en `contracts/ejemplos/`.

## Reentrenamiento (`entrenar.py`)

`reentrenar()` mantiene al día el modelo en producción (`precio_alerta@champion`) solo cuando llega un mes
nuevo. Lo corre el DAG `reentrenar_modelo` (una tarea por paso, todas llaman a funciones de `entrenar.py`) o la
terminal:

```
python -m modelado.entrenar --solo-verificar   # ¿hay un mes nuevo?
python -m modelado.entrenar                    # verifica, construye, valida, reentrena, evalúa y decide
python -m modelado.entrenar --forzar           # aunque no haya mes nuevo (demo)
python -m modelado.entrenar --permitir-salto   # si faltó una ingesta y el mes nuevo no es el siguiente
```

| Paso | Función | Qué revisa o hace |
|---|---|---|
| Datos nuevos | `verificar_datos_nuevos()` | Último mes con precio contra `entrenado_hasta` de la versión en producción. Si ese mes ya se evaluó (otra versión con la misma etiqueta), tampoco repite |
| Dataset | `construir()` | `features.construir_dataset()` (sin lluvia si el ganador no la usa); el parquet queda en `data/modelo/reentrenamiento/<mes>/` |
| Validación | `validar()` | Los 20 productos con precio en el mes nuevo, ningún precio ≤ 0, y el mes nuevo es el siguiente al último **evaluado** (aunque se haya rechazado: si no, un rechazo trabaría los meses siguientes) |
| Candidato | `entrenar_candidato()` | El ganador (`eleccion.json`, o el modelo de la versión en producción) con los hiperparámetros de `modelos/`, con todos los datos. Versión nueva con etiquetas `entrenado_hasta`, `estado=candidato`, `modelo` |
| Evaluación | `evaluar()` | `evaluar_backtesting()` en los últimos 12 meses (`REENTRENAR_MESES_EVALUACION`), candidato y producción en los mismos meses |
| Decisión | `decidir()` | Aprueba si `mape_nuevo − mape_actual ≤ 1` punto (`REENTRENAR_MARGEN_MAPE`) |
| Promoción | `promover()` | Mueve el alias solo si aprueba. Etiquetas `estado` (`produccion`, `anterior`, `rechazado`) y `motivo`; corrida `decisión · <mes>` con el motivo como nota. No borra versiones |
| API | `refrescar_api()` | `POST /model/reload` a `API_URL` con `INGEST_TOKEN`. Si la API no responde no es error: la toma al arrancar o en 5 minutos |

**Qué se compara.** El modelo en producción se evalúa con su receta (el `config.json` de su versión:
grupos de variables, hiperparámetros, calibración), reentrenada en cada mes de origen con los mismos datos que
el candidato. Con la misma receta (lo normal, mismos hiperparámetros) los dos dan el mismo MAPE y el candidato se
promueve: lo que cambia es que aprende el mes nuevo. La regla detiene un cambio de receta (otro ganador o
hiperparámetros) que empeore el modelo. Probado con los datos actuales: `--forzar` registró la v3, MAPE 18.25 %
contra 18.25 % en 2025-08 a 2026-07, la promovió y la API la cargó en `POST /model/reload`.

**Regresar a una versión anterior:** mover el alias `champion` a esa versión en MLflow y `POST /model/reload`.
