# PrecioAlerta GT

Pronostica los precios de los alimentos básicos en Guatemala a partir de los
[datos abiertos del MAGA](https://precios.maga.gob.gt/otros/datos-abiertos/) y
explica en lenguaje sencillo qué comprar y cuándo.

> Estado: en construcción. Por ahora solo la base de datos (paso 1).

## Requisitos

- Docker y Docker Compose
- Git

## Cómo levantarlo

```bash
git clone <url-del-repo>
cd precio-alerta-gt
cp .env.example .env        # y cambia la clave de Postgres
docker compose up -d
docker compose ps           # db debe aparecer como "healthy"
```

Para revisar que se crearon las tablas:

```bash
docker compose exec db psql -U precioalerta -d precios -c "\dt"
```

Debe mostrar las tablas `cargas`, `precios` y `productos`.

### Si cambias algo en `db/init/`

Los scripts de `db/init/` solo se ejecutan la primera vez, cuando el volumen
de Postgres está vacío. Para volver a crearlo desde cero (**borra los datos**):

```bash
docker compose down -v
docker compose up -d
```

## Estructura

```
precio-alerta-gt/
├── docker-compose.yml   # todos los servicios
├── .env.example         # variables de entorno (copiar como .env)
├── db/init/             # esquema de Postgres (contrato 1)
├── ingest/              # ingesta de datos del MAGA (paso 2)
├── contracts/           # contratos entre capas
└── data/raw/            # archivos descargados (no se suben a git)
```

## Fuente de datos

Precios mensuales al mayorista del Sistema de Información de Mercados del
Ministerio de Agricultura, Ganadería y Alimentación (MAGA) de Guatemala.

## Licencia

MIT. Ver [LICENSE](LICENSE).
