# Contratos

Acuerdos de cómo pasa la información entre las capas del proyecto. Se cambian
solo por pull request aprobado por las otras dos personas del equipo.

| Contrato | Entre | Dónde está |
|---|---|---|
| 1. Tabla de precios | Datos → Modelado | [`db/init/01_schema.sql`](../db/init/01_schema.sql) |
| 2. JSON del pronóstico | Modelado → API | pendiente (persona 3) |
| 3. Modelo en MLflow | Modelado → API | pendiente (persona 2) |
| Infraestructura de la API e interfaz | Infraestructura → API | [`infra-api.md`](infra-api.md) |
| Infraestructura del modelado | Infraestructura → Modelado | [`modelado.md`](modelado.md) |

## Datos para entrenar (persona 2)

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
