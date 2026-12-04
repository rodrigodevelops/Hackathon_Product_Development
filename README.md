# PrecioAlerta GT

Pronostica los precios de los alimentos básicos en Guatemala a partir de los
[datos abiertos del MAGA](https://precios.maga.gob.gt/otros/datos-abiertos/) y
explica en lenguaje sencillo qué comprar y cuándo.

> Estado: en construcción. Infraestructura completa; la API y la interfaz son por ahora esqueletos.

## Requisitos

- Docker y Docker Compose
- Git
- Python 3.11 o más reciente (para correr la ingesta desde tu máquina)

## Cómo levantarlo

```bash
git clone <url-del-repo>
cd precio-alerta-gt
cp .env.example .env        # y cambia la clave de Postgres
docker compose up -d --build
docker compose ps           # todos "healthy", menos airflow-init, que termina solo
```

| Servicio | Dirección |
|---|---|
| Postgres | `localhost:5432` |
| MLflow | <http://localhost:5000> |
| Airflow | <http://localhost:8080> (sin usuario ni clave) |
| API | <http://localhost:8000> (documentación en `/docs`) |
| Interfaz | <http://localhost:8501> |

Docker Desktop necesita al menos 4 GB de memoria asignada para Airflow
(Settings > Resources).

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

## Cargar las variables externas

```powershell
python -m ingest.cargar_eventos          # calendario de eventos (segundos)
python -m ingest.cargar_clima            # clima desde 1997 (uno o dos minutos)
python -m ingest.cargar_clima --meses 6  # actualización: solo los últimos 6 meses
```

- **Eventos** ([`ingest/eventos.yml`](ingest/eventos.yml)): huracanes, COVID-19,
  bloqueos. La vista `v_eventos_mes` da una fila por evento y mes afectado, para
  usarla como variable 0/1.
- **Clima** ([`ingest/zonas.yml`](ingest/zonas.yml)): lluvia total, días con
  lluvia y temperatura media por mes, en 10 zonas productoras. La vista
  `v_clima_region` da el promedio por región (`granos`, `altiplano`, `oriente`,
  `costa_sur`). Solo se guardan meses completos.

Las tablas se crean solas la primera vez que corre cualquier script de ingesta;
no hace falta borrar el volumen de Postgres.

### Validar los datos

```powershell
python -m ingest.validar
```

Revisa que las series activas tengan precios recientes, que todas las zonas
tengan el clima al día y que haya eventos. Si encuentra un error termina con
código 1, y en Airflow eso detiene el entrenamiento.

### Pruebas

```powershell
python -m pytest ingest
```

## Versionar los datos (DVC)

`data/raw/` (los archivos del MAGA) y `data/procesado/` (la foto limpia con la
que se entrena) se versionan con [DVC](https://dvc.org/). Git guarda solo los
archivos `data/*.dvc`, que son la huella de los datos; los datos viven en el
remoto de DVC, en [DagsHub](https://dagshub.com/rodrigodevelops/Hackathon_Product_Development).

**Para bajar los datos** después de clonar el repositorio (no necesita cuenta):

```powershell
pip install "dvc==3.67.1"
dvc pull
```

**Para poder subir datos** (`dvc push`) hay que ser colaborador del repositorio
en DagsHub y configurar un token una sola vez. El token se crea en DagsHub en
avatar → Your Settings → Tokens:

```powershell
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <tu-usuario-de-dagshub>
dvc remote modify origin --local password <tu-token>
```

El `--local` guarda el token en `.dvc/config.local`, que nunca se sube a Git.
En `.dvc/config` solo queda la dirección del remoto.

**Para publicar una versión nueva** (después de que corre el DAG o de una carga a mano):

```powershell
python -m ingest.exportar        # actualiza data/procesado y dice si cambió la versión
dvc add data/raw data/procesado
git add data/raw.dvc data/procesado.dvc
git commit -m "Datos: precios a <mes>"
dvc push
git push
```

Si la versión no cambió, `dvc add` no modifica nada y no hace falta commit.

**Para volver a los datos de un commit anterior:**

```powershell
git checkout <commit>
dvc checkout
```

Cada exportación escribe `data/procesado/manifiesto.json` con filas, rango de
fechas y una `version` de 12 caracteres. Esa versión se registra en MLflow con
cada modelo, así se sabe con qué datos se entrenó.

## Airflow

El DAG `actualizar_datos` ([`airflow/dags/actualizar_datos.py`](airflow/dags/actualizar_datos.py))
corre el día 10 de cada mes a las 6:00 (hora de Guatemala):

```
cargar_precios_maga → cargar_eventos → cargar_clima → validar_datos → exportar_datos → entrenar_modelos
```

Cada tarea llama a los mismos scripts de `ingest/` que se corren a mano.
`entrenar_modelos` corre `modelado/entrenar.py` cuando exista; mientras tanto
solo avisa que está pendiente.

Para correrlo sin esperar al día 10: abre <http://localhost:8080>, entra al DAG
`actualizar_datos` y presiona **Trigger**. O desde la terminal:

```powershell
docker compose exec airflow-scheduler airflow dags trigger actualizar_datos
```

Las tareas corren dentro de Docker, así que se conectan a `db:5432` y a
`http://mlflow:5000`, no a `localhost`. Si una tarea necesita otra librería de
Python, agrégala a [`airflow/requirements.txt`](airflow/requirements.txt) y
vuelve a construir con `docker compose up -d --build`.

## MLflow

Guarda los experimentos del modelado y el Model Registry. Usa la base `mlflow`
del mismo Postgres y guarda los archivos de los modelos en el volumen
`mlartifacts`.

Para comprobar que funciona de punta a punta (registrar, poner alias y cargar un modelo):

```powershell
pip install -r scripts/requirements.txt
python scripts/probar_mlflow.py
```

Reglas para el equipo:

- **Misma versión:** el cliente debe ser `mlflow==3.17.2`, igual que el servidor
  ([`mlflow/Dockerfile`](mlflow/Dockerfile)).
- **Desde tu máquina:** `MLFLOW_TRACKING_URI=http://localhost:5000`.
- **Desde otro contenedor** (API, Airflow): `MLFLOW_TRACKING_URI=http://mlflow:5000`.
- Si agregas un servicio que llame a MLflow con otro nombre de host, súmalo a
  `--allowed-hosts` en el compose; si no, MLflow responde 403.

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
│   ├── cargar_clima.py  #   clima mensual por zona (Open-Meteo)
│   ├── cargar_eventos.py#   calendario de eventos
│   ├── zonas.yml        #   zonas productoras donde se mide el clima
│   ├── eventos.yml      #   eventos que alteraron los precios
│   ├── validar.py       #   revisa que los datos estén listos para entrenar
│   ├── exportar.py      #   foto de los datos limpios a data/procesado/
│   └── tests/           #   pruebas con pytest
├── api/                 # API en FastAPI (persona 3)
├── frontend/            # interfaz en Streamlit (persona 3)
├── mlflow/Dockerfile    # servidor de MLflow con driver de Postgres
├── airflow/
│   ├── Dockerfile       #   Airflow 3.3.2 con las dependencias de ingest/
│   ├── requirements.txt #   librerías que usan las tareas
│   ├── crear_bd.py      #   crea la base "airflow" si falta
│   └── dags/            #   DAG mensual actualizar_datos
├── scripts/             # utilidades (prueba de MLflow)
├── contracts/           # contratos entre capas
└── data/                # versionado con DVC, no con git
    ├── raw/             #   archivos descargados del MAGA
    └── procesado/       #   datos limpios exportados de Postgres (con esto se entrena)
```

## Fuentes de datos

- **Precios:** precios mensuales al mayorista del Sistema de Información de
  Mercados del Ministerio de Agricultura, Ganadería y Alimentación (MAGA) de Guatemala.
- **Clima:** [Open-Meteo](https://open-meteo.com/) (Zippenfenig, P., 2023,
  Open-Meteo.com Weather API, Zenodo), con datos del reanálisis ERA5 del
  Copernicus Climate Change Service (Hersbach, H. et al., 2020). Uso no comercial.

## Licencia

MIT. Ver [LICENSE](LICENSE).
