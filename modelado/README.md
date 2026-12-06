# Modelado

| Archivo | Qué hace |
|---|---|
| `notebooks/01_exploracion_datos.ipynb` | Dónde están los datos, columnas y tipos |
| `notebooks/02_seleccion_productos.ipynb` | Una serie por producto, calidad y prioridad de productos |
| `notebooks/03_preparacion_serie.ipynb` | Revisión paso a paso de la preparación de la serie |
| `seleccion_productos.csv` | Productos con prioridad y su evidencia |
| `features.py` | `construir_dataset()`: la tabla para el modelo |
| `regiones_productos.yml` | Región productora de cada producto, para la lluvia (propuesta a validar) |
| `diccionario_variables.md` | Nombre, descripción, fuente y rezago de cada columna del dataset |
| `tests/` | Pruebas de `features.py` (`python -m pytest modelado`) |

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
