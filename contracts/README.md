# Contratos

Acuerdos de cómo pasa la información entre las capas del proyecto.

| Contrato | Entre | Dónde está |
|---|---|---|
| 1. Tabla de precios | Datos → Modelado | [`db/init/01_schema.sql`](../db/init/01_schema.sql) |
| 2. JSON de la API | API → Interfaz | [`esquemas.py`](esquemas.py) |
| 3. Modelo en MLflow | Modelado → API | pendiente...... |
| Infraestructura de la API e interfaz | Infraestructura → API | [`infra-api.md`](infra-api.md) |
| Infraestructura del modelado | Infraestructura → Modelado | [`modelado.md`](modelado.md) |

## Datos para entrenar (pendiente modelado)

Entrena con los archivos de `data/procesado/` (los genera `python -m ingest.exportar`
y los versiona DVC), no consultando Postgres directo. Así lo que se entrena es
exactamente lo que queda versionado.

| Archivo | Contenido |
|---|---|
| `precios.csv` | `producto_id, fecha, precio` de todas las series |
| `productos.csv` | catálogo; `activo = True` son las que se pronostican |
| `clima_region.csv` | clima mensual promedio por región |
| `clima_zona.csv` | clima mensual por zona |
| `eventos_mes.csv` | un evento por fila y mes afectado (variable 0/1) |
| `manifiesto.json` | filas, rango de fechas y `version` de los datos |

En cada run de MLflow registra la versión de los datos:

```python
from ingest.exportar import version_datos
mlflow.log_param("datos_version", version_datos())
```

El DAG de Airflow corre `modelado/entrenar.py` justo después de exportar.

## Variables externas (para el modelado)

| Vista | Columnas | Uso |
|---|---|---|
| `v_clima_region` | `region, fecha, lluvia_mm, dias_lluvia, temp_media_c, zonas` | Clima mensual promedio por región; usar con rezago |
| `v_eventos_mes` | `evento_id, tipo, fecha` | Una fila por evento y mes afectado: variable 0/1 |

Ambas usan `fecha` en día 1 del mes, igual que `precios`, así que se unen directo.
La relación sugerida entre productos y regiones está en [`ingest/zonas.yml`](../ingest/zonas.yml).

## Contrato 1: reglas de la tabla `precios`

- Una serie es **mercado + producto + medida**. Cada serie tiene un `id` corto
  en la tabla `productos` (por ejemplo `frijol-negro`), que es el que usa la API.
- Una fila por serie y mes. `fecha` es siempre el día 1 del mes.
- No hay precios vacíos: un mes sin oferta no tiene fila. El modelado decide
  cómo tratar los huecos.
- Precios en quetzales (GTQ), al mayorista, tal como los publica el MAGA.
- `productos.activo = TRUE` marca las series que el producto pronostica. La
  lista y sus `id` cortos están en [`ingest/productos.yml`](../ingest/productos.yml).
  Las demás series tienen un `id` automático con `--` entre partes, por ejemplo
  `la-terminal--maiz-amarillo-de-primera--quintal`.
- Si una serie cambia de `id`, sus precios lo siguen (`ON UPDATE CASCADE`).
- La tabla `cargas` registra de qué archivo salió cada precio (`precios.carga_id`).
- La vista `v_ultimo_dato` da el último mes con dato real de cada serie.

## Contrato 2: JSON de la API

Los modelos de Pydantic de [`esquemas.py`](esquemas.py) definen lo que
devuelve cada endpoint; también se ven en <http://localhost:8000/docs>.
Hay respuestas reales de `/alerts`, `/scenario`, `/scenarios` y `/explain` en
[`ejemplos/`](ejemplos/) (las genera `python scripts/ejemplos_api.py` con el
modelo champion).

- Rutas en inglés (`/forecast/{producto}`), campos en español (`precio`, `lim_inf`).
- Los meses van como texto `AAAA-MM` (ISO 8601 de mes): los datos son mensuales,
  así que no hay día. Los precios van en quetzales por la `unidad` del producto.
- El pronóstico empieza el mes siguiente a `ultimo_dato_real` y llega hasta
  **3 meses** (`?meses=1` a `3`; en el cuerpo, `meses`, `duracion` y `desde` de
  1 a 3): el modelo se evaluó a 1, 2 y 3 meses.
- Errores: producto que no existe → **404** ("Producto no disponible: ...");
  horizonte fuera de rango → **422** con `{"detail": "horizonte permitido: 1 a 3
  meses"}`; producto sin precios, o con el último más de 6 meses más viejo que el
  último de la base → **503** con el motivo. Un producto de baja confianza no es
  un error: responde normal con `confianza: "baja"`.
- `confianza` (en `/products` y `/forecast`): `baja` si el modelo no le gana al
  ingenuo en ese producto (se usa el ingenuo) o si no hay modelo; `normal` si no.
  Es distinta de `contexto.confianza.nivel` de `/explain` (`alta`, `media` o
  `baja` según el error del backtesting).
- `modelo` dice qué generó el pronóstico: `precio_alerta-v<versión>` (el
  champion de MLflow) o `ingenuo` (el último precio, con un intervalo del 90 %
  medido con la volatilidad de los últimos 10 años).
- `GET /alerts` aplica la regla calibrada de [`modelado/alertas.py`](../modelado/alertas.py)
  al pronóstico del mes siguiente al último dato real: alza esperada de `umbral`
  (10 %) o más, un intervalo que no prevé una baja de más de 20 %, y un producto
  que no es de baja confianza (los que usan el ingenuo nunca se alertan). Cada
  alerta trae `nivel` (`alta` desde 20 %, `media`), `horizonte`, `lim_inf`,
  `lim_sup` y `confianza`; `oportunidades` trae las bajas (regla espejo) y
  `regla`, la descripción y la precisión en el backtesting. Sin alertas, las
  listas van vacías. `umbral` reemplaza el calibrado si se envía.
- `POST /explain` devuelve `recomendacion` (`comprar_ahora`, `esperar` o
  `indiferente`), calculada con reglas sobre el pronóstico: alza de 5 % o más,
  baja de 5 % o más, o ninguna. El LLM solo redacta el `resumen`; si no está
  disponible o cita cifras que no salen de los datos, `generado_por` es `plantilla`.
  `contexto` trae lo verificable del primer mes, que también recibe el LLM: las
  `variables` que más influyeron (importancia SHAP de LightGBM, en %; vacía con el
  ingenuo), la `comparacion` con el mismo mes del año pasado y el promedio de 3
  años, y la `confianza` (error promedio del modelo en ese producto).
- `POST /chat` recibe el historial (`mensajes`, el último del usuario) y devuelve
  la `respuesta`, las `herramientas_usadas` y las `cifras_no_verificadas` (cifras
  de la respuesta que no salen de los datos; normalmente vacío). Sin
  `OPENROUTER_API_KEY` responde 503.
- En el historial, cada mensaje del asistente puede llevar sus
  `cifras_no_verificadas` (las que se marcaron al responder). Las demás cifras de
  esa respuesta se aceptan en los turnos siguientes; las marcadas, no. Si no se
  envían, la API no sabe cuáles se marcaron y acepta todas las de ese mensaje.
- `GET /scenarios` lista los eventos que se pueden simular: los de
  `modelado.escenarios.ESCENARIOS` (bloqueos 2023, Eta e Iota 2020, COVID 2020)
  que estén en la tabla `eventos`.
  Además existe el escenario `personalizado`, con un `ajuste` (0.20 = 20 % más
  caro) que dura `duracion` meses.
- `POST /scenario` devuelve, por producto, el pronóstico normal (`base`) y el
  pronóstico con el escenario (`escenario`), con el `impacto` mes a mes. Para un
  evento se mide cuánto se apartó cada precio de lo normal para esa época del año
  durante el evento y el mes siguiente, y ese desvío se aplica al pronóstico desde
  el mes `desde`. Si no hay precios del producto en el evento, `con_datos` es
  `false` y el escenario no lo cambia. En los eventos, `confianza` es `baja` y
  `advertencia` lo dice en palabras; cada producto trae su `revision`: si el
  precio se movió al revés de lo esperado (bajó en unos bloqueos) o mucho más
  de lo que cambió en realidad, `mostrado` es `false`, el escenario no se aplica
  y `motivo` explica por qué. `senal` dice si el efecto se distingue de la
  variación de un año normal.
- `POST /menu` recibe `items` (`producto` y `cantidad` en la unidad del MAGA) y,
  opcionalmente, un escenario con los mismos campos. Devuelve el costo con los
  últimos precios reales y el costo esperado por mes; el rango total suma los
  extremos de cada producto.
- `POST /ingest` dispara el DAG `actualizar_datos` de Airflow y responde enseguida
  (202) con la `ejecucion` y el `estado` de cada tarea. Si ya hay una ejecución en
  cola o en curso, devuelve esa (200, `ya_en_curso: true`) y no lanza otra.
  `GET /ingest/{ejecucion}` da el avance y `POST /ingest/{ejecucion}/cancel`
  cancela una ejecución en cola o en curso (409 si ya terminó). La API se
  autentica en Airflow con un token que pide a `/auth/token`; si Airflow no
  responde, responde 503.
- Si `INGEST_TOKEN` tiene valor, lanzar y cancelar la ingesta exigen la cabecera
  `Authorization: Bearer <INGEST_TOKEN>` (401 si falta o no coincide). Consultar
  el avance no pide clave.
- `GET /model` devuelve el modelo cargado (`EstadoModelo`: `modelo`, `version`,
  `origen` "mlflow" o "respaldo", `cambio`). `POST /model/reload` vuelve a leer el
  alias en MLflow, carga la versión nueva si cambió y recalcula `/alerts`; pide
  la misma clave que `POST /ingest`. Lo llama el reentrenamiento
  (`modelado/entrenar.py`) después de mover el alias.

### Correspondencia entre los endpoints y el modelado

La API llama solo a [`modelado/servicio_pronostico.py`](../modelado/servicio_pronostico.py)
(vía `api.modelo.Pronosticador`) y convierte su salida al contrato en
`api/servicios.py` (capa de adaptación): no toca MLflow, los modelos ni el dataset.

| Endpoint | Función del modelado | Coincide | Ajuste |
|---|---|---|---|
| `GET /forecast/{producto}?meses=3` | `ServicioPronostico.pronosticar(producto, historial, meses)` | Sí, con ajuste | La propuesta decía `?semanas=6`; los datos son mensuales: `?meses=` de 1 a 3 (antes aceptaba hasta 6, pero el modelo solo cubre 1 a 3 y caía al ingenuo). Se agregó `confianza` (opcional). |
| `GET /alerts` | `servicio_pronostico.alertas(filas)` → `modelado.alertas.evaluar` (`generar_alertas()` en el backtesting) | Sí | `cambio` es fracción (0.10); `cambio_pct` del modelado es %. La API usa `cambio` y agrega `nombre`, `unidad` y `modelo`. `meses` se conserva, pero la regla mira el mes 1. |
| `POST /scenario` | `servicio_pronostico.escenario()` → `modelado.escenarios` (`pronosticar_escenario()` en el modelado) | Sí, con ajuste | La API ya tenía `base`/`escenario` por mes; el modelado da `diferencia_q`/`diferencia_pct` de un mes. Se adapta del lado de la API (`impacto`, `cambio_maximo`). `meses` máximo 3 (antes 6). |
| `POST /explain` | `ServicioPronostico.contexto_explicacion()` | Sí | Va en `contexto` (opcional): variables (SHAP), comparación histórica y confianza. |
| `GET /products` | `ServicioPronostico.productos(ids)` | Sí, con ajuste | Se agregó `confianza` (opcional). Son los **10** productos activos de `ingest/productos.yml`, no 20: el modelo sirve 16 de la selección, pero solo 10 están activos en la API. |

**Pendiente de acordar con la persona 3** (la API ya funciona sin decidirlo):

- Los campos `confianza` de `Producto` y `Pronostico` son nuevos y opcionales: el
  frontend actual los ignora. ¿Se muestran en la interfaz?
- El modelo se llama `precio_alerta` con el alias `champion`, no
  `precioalerta-pronostico@produccion`. Cambiarlo obliga a registrar de nuevo; la API
  lo acepta con `MODELO_NOMBRE` y `MODELO_ALIAS` en `.env`.
- Las fechas siguen como `AAAA-MM` y no `AAAA-MM-DD`: los datos son mensuales y el
  frontend y el LLM ya usan este formato.

### Pruebas de integración

`api/tests/test_contrato.py`: por endpoint, respuesta exitosa, producto inexistente
(404) y horizonte inválido (422), sin datos recientes (503), baja confianza (200) y que
los campos de cada respuesta sean los del modelo de Pydantic. Dentro del contenedor:

```bash
docker compose exec api pip install --user pytest
docker compose exec -e MODELO_CARGAR_AL_INICIO=0 api python -m pytest api -q -p no:cacheprovider
```

## Contrato 3: lo que la API espera del modelo (propuesta  para entrada y salida del modelo)

La API carga `models:/precio_alerta@champion` **una vez al arrancar** (con
`MODELO_NOMBRE` y `MODELO_ALIAS` se cambia) y llama a `predict()` así:

| | Columnas |
|---|---|
| Entrada | `producto_id` (texto), `horizonte` (1, 2, 3...: meses después del último dato real) |
| Salida | `producto_id`, `fecha` (día 1 del mes), `precio`, `lim_inf`, `lim_sup` |

- Si la salida no trae un producto (por ejemplo, porque el modelo no le gana al
  ingenuo en esa serie), la API usa el ingenuo para ese producto.
- La API revisa cada 5 minutos, en segundo plano, si el alias `champion` cambió
  de versión y, si cambió, carga la nueva sin reiniciar. Ninguna petición espera a
  MLflow.
- Si el modelo tiene `pronosticar_desde(datos)` (el de `modelado/servir.py` lo
  tiene), la API le pasa los precios de Postgres armados con
  `features.construir_dataset()`: el pronóstico parte del último mes cargado, no
  del último con que se entrenó.
- Copia de respaldo: cada modelo que carga de MLflow queda en el volumen
  `modelo-respaldo`. Si MLflow no responde al arrancar, la API carga esa copia y lo
  dice en el log (`ERROR ... COPIA DE RESPALDO`); sin copia, usa el ingenuo y el log
  dice `NO SE CARGÓ EL MODELO`.
- Caché: los pronósticos se guardan hasta que cambian los precios del producto o
  la versión del modelo; `/alerts`, hasta que algún producto gana un mes de datos.
- Pasos para conectar el modelo final (registro, entrada y salida, librerías y
  cómo probarlo): [`integracion-modelo.md`](integracion-modelo.md).
