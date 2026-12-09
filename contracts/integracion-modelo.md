# Conectar el modelo de pronóstico con la API

Pasos para hacer cuando el modelo final esté listo, para que la API y la
interfaz lo usen. Lo que la API espera está resumido en el contrato 3 de
[`README.md`](README.md); aquí está el detalle.

**Importante:** la API está hecha para no caerse. Si no encuentra el modelo, no
lo puede cargar o `predict()` da error, pronostica con el modelo ingenuo
(repite el último precio) **sin avisar**: la app sigue funcionando y nadie lo
nota. Por eso el paso 6 (probarlo) es indispensable.

## Estado

Hecho con `python -m modelado.registrar` (ver la sección MLflow de
[`modelado/README.md`](../modelado/README.md)): `precio_alerta` es LightGBM
global (`lightgbm_afinado`), un pyfunc que trae su historia de precios como
artefacto. Lo que conviene saber desde la API:

- Pronostica **16 productos**. Arroz y frijol rojo (de los 10 activos) no los
  devuelve porque el modelo no le gana al ingenuo en ellos: la API usa el ingenuo.
- Solo evalúa **horizontes 1 a 3**. La API ya no acepta más (422 "horizonte
  permitido: 1 a 3 meses"); antes, con `?meses=6`, caía al ingenuo en silencio, y así
  le pasaba al chat y a los escenarios, que pedían 6 meses.
- Necesita `lightgbm==4.7.0` en `api/requirements.txt` y `libgomp1` en
  `api/Dockerfile` (ya están).
- El pronóstico parte del **último mes cargado en Postgres**: la API pasa los precios
  por `features.construir_dataset()` y llama a `pronosticar_desde(datos)` del modelo.
  `predict()` (que parte del último mes del entrenamiento) queda para quien use el
  modelo sin la API. Volver a correr `modelado.registrar` sigue siendo necesario para
  reentrenar.
- La API no toca MLflow directamente: lo hace `modelado/servicio_pronostico.py`.
- Desde la v2 el modelo también explica: `load_model(...).unwrap_python_model()
  .explicar(producto, horizonte)` devuelve las variables (SHAP) y el error
  histórico; la API lo usa en `/explain`.
- La imagen de la API copia `modelado/servir.py`, `modelado/servicio_pronostico.py`,
  `modelado/features.py` y `modelado/modelos/`: si cambian, reconstruye la API
  (`docker compose up -d --build api`).

## 1. Registra el modelo en MLflow

- Nombre del modelo registrado: **`precio_alerta`**.
- Alias: **`champion`**. La API carga `models:/precio_alerta@champion`.
- Tipo: modelo **pyfunc** (`mlflow.pyfunc`), con MLflow `3.17.2`.
- No hace falta reiniciar la API: revisa cada 5 minutos si el alias cambió de
  versión y carga la nueva sola.

## 2. Haz que `predict()` reciba esto

Un DataFrame con una fila por mes pedido, para un producto a la vez:

| producto_id | horizonte |
|---|---|
| `tomate` | 1 |
| `tomate` | 2 |
| `tomate` | 3 |

- `producto_id`: el id corto de la tabla `productos` (`tomate`, `frijol-negro`...).
- `horizonte`: meses **después del último mes con precio real** (de 1 a 6).

Tu `pronosticar(datos, horizonte)` necesita además el historial de precios, y la
API no se lo manda: el envoltorio pyfunc tiene que conseguirlo por su cuenta.
Elige una de estas opciones:
- **Guardar los datos del entrenamiento como artefacto del modelo.** Es lo más
  simple, y como el DAG reentrena cada mes, quedan al día.
- **Leerlos de Postgres dentro de `predict()`.** El contenedor de la API tiene
  `POSTGRES_HOST`, `POSTGRES_USER`, `POSTGRES_PASSWORD` y `POSTGRES_DB`.

## 3. Haz que devuelva esto

Un DataFrame con estas columnas (lo mismo que ya devuelve tu `pronosticar`):

| Columna | Qué es |
|---|---|
| `producto_id` | el mismo id de la entrada |
| `fecha` | el mes pronosticado, como fecha del día 1 (`2026-08-01`) |
| `precio` | precio esperado, en quetzales |
| `lim_inf`, `lim_sup` | límites del intervalo, en quetzales |

- Si el modelo no pronostica un producto (por ejemplo, porque no le gana al
  ingenuo en esa serie), **no lo devuelvas**: la API usa el ingenuo solo para ese
  producto.
- Todos los valores deben ser números finitos (sin `NaN`).

## 4. Agrega las librerías del modelo a la imagen de la API

La API es la que carga el modelo para pronosticar, así que las librerías que use
el modelo elegido (LightGBM, Prophet, statsmodels...) tienen que ir en
**`api/requirements.txt`**, con versión fija, además de en
`airflow/requirements.txt`. Si faltan, la carga falla y se usa el ingenuo sin
avisar. Después reconstruye la API: `docker compose up -d --build api`.

## 5. Actualiza el texto del intervalo en la interfaz

Tu intervalo es del 80 % y el del ingenuo es del 90 %. En
`frontend/formato.py`, la función `descripcion_modelo()` explica el pronóstico
en la página Producto ("¿Cómo se calcula este pronóstico?"): ajusta el texto del
modelo entrenado para que diga el nivel de tu intervalo.

## 6. Pruébalo

Antes de ponerle el alias `champion`:

```python
import mlflow, pandas as pd
mlflow.set_tracking_uri("http://localhost:5000")
m = mlflow.pyfunc.load_model("models:/precio_alerta/<versión>")
print(m.predict(pd.DataFrame({"producto_id": ["tomate"] * 3, "horizonte": [1, 2, 3]})))
```

Debe imprimir 3 filas con `producto_id`, `fecha`, `precio`, `lim_inf` y `lim_sup`.

Después de ponerle el alias `champion` (y de esperar hasta 5 minutos):
- `GET http://localhost:8000/forecast/tomate`: el campo `modelo` debe decir
  `precio_alerta-v<versión>`. Si dice `ingenuo`, algo de los pasos 1 a 4 no cuadra.
- En la interfaz, la página Producto debe mostrar tu pronóstico y no una línea plana.
- Corre las pruebas: `python -m pytest api frontend`.
