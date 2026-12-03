# Contratos

Acuerdos de cómo pasa la información entre las capas del proyecto. Se cambian
solo por pull request aprobado por las otras dos personas del equipo.

| Contrato | Entre | Dónde está |
|---|---|---|
| 1. Tabla de precios | Datos → Modelado | [`db/init/01_schema.sql`](../db/init/01_schema.sql) |
| 2. JSON del pronóstico | Modelado → API | pendiente (persona 3) |
| 3. Modelo en MLflow | Modelado → API | pendiente (persona 2) |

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
