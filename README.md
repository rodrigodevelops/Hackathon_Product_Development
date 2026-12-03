# PrecioAlerta GT

Pronostica los precios de los alimentos básicos en Guatemala a partir de los
[datos abiertos del MAGA](https://precios.maga.gob.gt/otros/datos-abiertos/) y
explica en lenguaje sencillo qué comprar y cuándo.

> Estado: en construcción. Base de datos (paso 1) e ingesta del MAGA (paso 2).

## Requisitos

- Docker y Docker Compose
- Git
- Python 3.11 o más reciente (para correr la ingesta desde tu máquina)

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

## Cargar los precios del MAGA

Con la base de datos levantada, instala las dependencias una sola vez:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # en Mac o Linux: source .venv/bin/activate
pip install -r ingest/requirements.txt
```

Luego carga los datos, ya sea descargándolos del portal del MAGA:

```powershell
python -m ingest.cargar_maga --descargar
```

o usando un archivo que ya descargaste de
[datos abiertos](https://precios.maga.gob.gt/otros/datos-abiertos/) y guardaste en `data/raw/`:

```powershell
python -m ingest.cargar_maga --archivo "data/raw/<nombre del archivo>.zip"
```

La carga es idempotente: si el archivo ya se cargó, no hace nada. Al terminar
muestra las series activas, desde qué mes tienen datos y cuántos meses faltan.

### Cambiar los productos que se pronostican

La lista está en [`ingest/productos.yml`](ingest/productos.yml). Se cargan
**todas** las series del MAGA; la lista solo decide cuáles quedan activas y con
qué nombre corto las llama la API. Después de editarla:

```powershell
python -m ingest.cargar_maga --archivo "data/raw/<nombre del archivo>.zip" --forzar
```

### Pruebas

```powershell
python -m pytest ingest
```

## Estructura

```
precio-alerta-gt/
├── docker-compose.yml   # todos los servicios
├── .env.example         # variables de entorno (copiar como .env)
├── db/init/             # esquema de Postgres (contrato 1)
├── ingest/              # ingesta de datos del MAGA
│   ├── cargar_maga.py   #   comando principal: valida y carga en Postgres
│   ├── maga.py          #   lectura y limpieza (sin base de datos)
│   ├── descargar.py     #   busca y descarga el archivo vigente del portal
│   ├── productos.yml    #   series activas y sus nombres cortos
│   └── tests/           #   pruebas con pytest
├── contracts/           # contratos entre capas
└── data/raw/            # archivos descargados (no se suben a git)
```

## Fuente de datos

Precios mensuales al mayorista del Sistema de Información de Mercados del
Ministerio de Agricultura, Ganadería y Alimentación (MAGA) de Guatemala.

## Licencia

MIT. Ver [LICENSE](LICENSE).
