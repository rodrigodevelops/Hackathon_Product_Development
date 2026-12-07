# PrecioAlerta GT

Pronostica los precios de los alimentos básicos en Guatemala a partir de los
[datos abiertos del MAGA](https://precios.maga.gob.gt/otros/datos-abiertos/) y
explica en lenguaje sencillo qué comprar y cuándo.

> Estado: infraestructura, API e interfaz completas. El modelado (`modelado/`)
> está en desarrollo: mientras no haya un modelo registrado en MLflow, la API
> pronostica con un modelo ingenuo (repite el último precio).

## Inicio rápido

Requisitos: Docker Desktop (con al menos 4 GB de memoria en Settings >
Resources), Git y Python 3.11 o más reciente.

```powershell
git clone https://github.com/rodrigodevelops/Hackathon_Product_Development.git
cd Hackathon_Product_Development
copy .env.example .env               # en Mac o Linux: cp .env.example .env
```

Abre `.env` y cambia `POSTGRES_PASSWORD` (solo letras, números y guiones) y
`AIRFLOW_SECRET` (genera uno con `python -c "import secrets; print(secrets.token_hex(32))"`).
Para usar el LLM, pon tu `OPENROUTER_API_KEY`. Después:

```powershell
docker compose up -d --build         # la primera vez tarda varios minutos
python scripts/verificar.py --dag    # espera a que todo arranque, carga los datos y revisa todo
```

`--dag` corre el DAG de Airflow una vez: descarga los precios del MAGA y 30
años de clima, valida, exporta y entrena. Tarda unos minutos y necesita
internet. Debe terminar con **Todo funciona**.

| Servicio | Dirección |
|---|---|
| Interfaz | <http://localhost:8501> |
| API | <http://localhost:8000> (documentación en `/docs`) |
| Airflow | <http://localhost:8080> (sin usuario ni clave) |
| MLflow | <http://localhost:5000> |
| Postgres | `localhost:5432` |

Para revisar el sistema en cualquier momento (por ejemplo antes de una demo),
sin volver a cargar datos: `python scripts/verificar.py`.

### Prueba desde cero

Para comprobar que el repositorio funciona en una máquina limpia sin tocar tu
instalación, clónalo en otra carpeta y levántalo con otro nombre de proyecto
(`-p`), que usa volúmenes nuevos y vacíos:

```powershell
docker compose down                  # en tu carpeta de siempre: libera los puertos (no borra datos)
cd C:\temp
git clone https://github.com/rodrigodevelops/Hackathon_Product_Development.git prueba-limpia
cd prueba-limpia
copy ..\ruta\a\tu\.env .env          # o crea uno nuevo desde .env.example
docker compose -p prueba-limpia up -d --build
python scripts/verificar.py -p prueba-limpia --dag
```

Al terminar, bórrala con `docker compose -p prueba-limpia down -v` y vuelve a
levantar tu instalación con `docker compose up -d` en tu carpeta de siempre.

## Para el equipo

Cada capa tiene una guía con lo que necesita saber de la infraestructura:

- **Modelado (persona 2):** [`contracts/modelado.md`](contracts/modelado.md)
- **API e interfaz:** [`contracts/infra-api.md`](contracts/infra-api.md)
- **Contratos de datos entre capas:** [`contracts/README.md`](contracts/README.md)

Cómo trabajamos:

- **Cada integrante crea su propio `.env`** desde `.env.example`; no se
  comparte. Tampoco el token de DagsHub, que va en `.dvc/config.local`.
- **Cada máquina entrena su propio modelo:** cada integrante tiene su propio
  MLflow local, así que un modelo registrado en una máquina no aparece en las
  demás. El DAG entrena en cada una con los mismos datos versionados.
- **Antes de subir tus cambios:** `python -m pytest api frontend ingest scripts`
  y, si tocaste algo de Docker, `docker compose up -d --build` y
  `python scripts/verificar.py`. GitHub corre las mismas pruebas y busca
  secretos en cada PR.

## Cargar los datos a mano

El DAG de Airflow hace todo esto solo. Para correr cada paso desde tu máquina
(útil al desarrollar), instala las dependencias una sola vez:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # en Mac o Linux: source .venv/bin/activate
pip install -r ingest/requirements.txt
```

### Precios del MAGA

Descargándolos del portal del MAGA:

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

### Variables externas

```powershell
python -m ingest.cargar_eventos          # calendario de eventos (segundos)
python -m ingest.cargar_clima            # clima desde 1997 (uno o dos minutos)
python -m ingest.cargar_clima --meses 6  # actualización: últimos 6 meses (una zona sin datos baja toda su historia)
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
python -m pytest ingest scripts
```

## Versionar los datos (DVC)

`data/raw/` (los archivos del MAGA) y `data/procesado/` (la foto limpia con la
que se entrena) se versionan con [DVC](https://dvc.org/). Git guarda solo los
archivos `data/*.dvc`, que son la huella de los datos; los datos viven en el
remoto de DVC, en [DagsHub](https://dagshub.com/rodrigodevelops/Hackathon_Product_Development).

**No hace falta DVC para correr el proyecto:** `python scripts/verificar.py --dag`
descarga los datos directo del MAGA y de Open-Meteo. DVC sirve para versionar
y para reproducir un entrenamiento con los datos exactos de un commit.

**Para usar DVC** hace falta una cuenta gratuita en DagsHub y un token, también
para solo leer: el repositorio de DagsHub está conectado a GitHub y su
almacenamiento responde 401 a quien no se identifica, aunque el repositorio
sea público. El token se crea en DagsHub en avatar → Your Settings → Tokens.
Se configura una sola vez, después de clonar:

```powershell
pip install "dvc==3.67.1"
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <tu-usuario-de-dagshub>
dvc remote modify origin --local password <tu-token>
dvc pull
```

Sirve el token de **cualquier** cuenta de DagsHub: para leer no hace falta ser
colaborador del repositorio. Para **subir** datos (`dvc push`) sí.

El `--local` guarda el token en `.dvc/config.local`, que nunca se sube a Git.
En `.dvc/config` solo queda la dirección del remoto.

**Para publicar una versión nueva** (después de que corre el DAG o de una carga a mano):

```powershell
python -m ingest.exportar        # actualiza data/procesado y dice si cambió la versión
dvc add data/raw data/procesado
git add data/raw.dvc data/procesado.dvc
git commit -m "Datos: precios a <mes>"
dvc push
dvc status -c                    # debe decir "in sync"; si no, repite dvc push
git push
```

Si la versión no cambió, `dvc add` no modifica nada y no hace falta commit.
**Nunca hagas `git push` si `dvc push` falló o se cortó:** GitHub quedaría con
huellas de datos que no existen en DagsHub, y `dvc pull` fallaría a todos con
"Some of the cache files do not exist neither locally nor on remote".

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

## API e interfaz

La API ([`api/`](api/), FastAPI) lee los precios de Postgres, pronostica con el
modelo de MLflow y llama al LLM. La interfaz ([`frontend/`](frontend/), Streamlit)
solo habla con la API. Todos los endpoints se pueden probar desde
<http://localhost:8000/docs> (**Try it out**).

### Qué hay en la interfaz

| Página | Para qué sirve |
|---|---|
| **Inicio** | Alertas de alza y tabla de todos los productos con su precio esperado. |
| **Producto** | Historial, pronóstico con su rango y botón **Simplificar explicación** (LLM). |
| **Mi menú** | Lista de compras editable y su costo hoy y en los próximos meses, con escenario opcional. |
| **¿Y si...?** | Cómo cambiaría el pronóstico si se repitiera un evento pasado (bloqueos, tormentas, COVID) o si los precios subieran o bajaran. |
| **Pregúntale** | Chat en lenguaje natural sobre precios, pronósticos y escenarios. |
| **Actualizar datos** (menú lateral, sección plegada "Administración") | Lanza la ingesta en Airflow, muestra el avance de cada tarea y permite cancelarla. |

### Endpoints

Rutas en inglés y campos en español; los meses van como `AAAA-MM`. El JSON de
cada respuesta está en [`contracts/esquemas.py`](contracts/esquemas.py) y se
describe en el contrato 2 de [`contracts/README.md`](contracts/README.md).

| Método y ruta | Qué hace |
|---|---|
| `GET /health` | Estado de la API, Postgres y MLflow (200 o 503). |
| `GET /products` | Productos que se pronostican y su último mes con dato real. |
| `GET /prices/{producto}?desde=AAAA-MM` | Historial mensual de precios. |
| `GET /forecast/{producto}?meses=1..6` | Pronóstico con su rango probable. |
| `GET /alerts?umbral=0.10&meses=3` | Productos con alza esperada mayor o igual al umbral. |
| `POST /explain` | Explicación del pronóstico en lenguaje sencillo y recomendación (comprar ahora, esperar o indiferente). |
| `POST /chat` | Respuesta del asistente a una conversación. |
| `GET /scenarios` | Eventos pasados que se pueden simular. |
| `POST /scenario` | Pronóstico normal y con el escenario, por producto. |
| `POST /menu` | Costo de una lista de compras por mes, con escenario opcional. |
| `POST /ingest` | Lanza la ingesta (DAG `actualizar_datos`); responde enseguida. |
| `GET /ingest/{ejecucion}` | Avance de una ingesta y de cada tarea. |
| `POST /ingest/{ejecucion}/cancel` | Cancela una ingesta en cola o en curso. |

### Variables de entorno de la API

Además de las de Postgres y MLflow (ver [`contracts/infra-api.md`](contracts/infra-api.md)).
Todas son opcionales: sin ellas la API arranca igual.

| Variable | Para qué | Si está vacía |
|---|---|---|
| `OPENROUTER_API_KEY` | Clave de [OpenRouter](https://openrouter.ai/) para el LLM. | `/explain` responde con una plantilla y `/chat` con 503. |
| `OPENROUTER_MODEL` | Modelo de lenguaje. | `anthropic/claude-haiku-5.5`. |
| `AIRFLOW_URL` | Dirección de Airflow para `POST /ingest`. | `http://localhost:8080` en tu máquina; dentro de Docker la pone el compose. |
| `AIRFLOW_USERNAME`, `AIRFLOW_PASSWORD` | Credenciales con que la API pide el token de Airflow. | Usa el modo sin inicio de sesión que trae el compose. |
| `INGEST_TOKEN` | Clave para lanzar o cancelar la ingesta. | Cualquiera puede hacerlo (bien en tu máquina y en la demo). En un servidor público, ponle una clave larga. |

### Cómo funciona

- **Pronóstico:** usa el modelo `models:/precio_alerta@champion` de MLflow y
  revisa cada 5 minutos si cambió, así que un modelo nuevo se toma sin reiniciar.
  Si no hay champion, usa un modelo ingenuo: repite el último precio, con un
  rango del 90 % medido con cuánto se movió el precio en los últimos 10 años.
  El campo `modelo` de cada respuesta dice cuál se usó.
- **Asistente:** el LLM consulta los datos con herramientas que usan la misma
  lógica que los endpoints, y hace las cuentas con una calculadora. Toda cifra
  de la respuesta se compara con los datos: si no sale de ellos, se le pide
  corregir y, si insiste, se marca como no verificada. La recomendación de
  `/explain` sale de reglas (±5 %), no del LLM. Solo usa proveedores que no
  guardan los datos.
- **Escenarios:** para cada producto se mide cuánto se apartó su precio de lo
  normal para esa época del año durante el evento, y ese desvío se aplica al
  pronóstico. Muestra qué pasaría si se repitiera, no una predicción. Los
  eventos salen de [`ingest/eventos.yml`](ingest/eventos.yml) y los carga el DAG.
- **Ingesta:** `POST /ingest` lanza el DAG de Airflow con un token que pide a
  `/auth/token`. Si ya hay una ejecución activa, devuelve esa en vez de lanzar
  otra.

### Correr la API y la interfaz en tu máquina

Más rápido para programar: Postgres, MLflow y Airflow en Docker, la API y la
interfaz en tu máquina (leen el `.env`).

```powershell
docker compose up -d db mlflow airflow-apiserver airflow-scheduler airflow-dag-processor
pip install -r api/requirements.txt -r frontend/requirements.txt
uvicorn api.main:app --reload           # http://localhost:8000/docs
streamlit run frontend/app.py           # en otra terminal: http://localhost:8501
python -m pytest api frontend           # pruebas, sin base ni LLM reales
```

### Problemas comunes de la API

| Síntoma | Causa | Solución |
|---|---|---|
| "Pregúntale" dice "El chat necesita OPENROUTER_API_KEY en el .env" | Falta la clave del LLM | Ponerla en `.env` y recrear la API: `docker compose up -d api` |
| "¿Y si...?" solo ofrece el escenario personalizado | La tabla `eventos` está vacía | Correr el DAG `actualizar_datos` (o `python -m ingest.cargar_eventos`) |
| "Actualizar datos" dice que no se pudo conectar con Airflow | Airflow está apagado o arrancando | `docker compose up -d` y esperar a que `airflow-apiserver` esté *healthy* |
| La ingesta termina como fallida en `exportar_datos` (Linux o WSL) | Airflow corre con el usuario 50000 y no puede escribir en `data/` | Correr Airflow con tu usuario; los precios, eventos y clima sí se cargan |
| El primer pronóstico tarda unos segundos | La API carga el modelo de MLflow | Normal; las siguientes consultas son rápidas |

## Problemas comunes

| Síntoma | Causa | Solución |
|---|---|---|
| Un servicio no se conecta a Postgres después de cambiar la clave | `POSTGRES_PASSWORD` solo se aplica la primera vez que arranca Postgres | Cambiarla también dentro de la base: `docker compose exec db psql -U precioalerta -d precios -c "ALTER USER precioalerta WITH PASSWORD 'nueva';"`, luego `docker compose up -d` |
| MLflow o Airflow no conectan, y la clave tiene `@ : / #` | La clave va dentro de una URL de conexión | Usar solo letras, números y guiones |
| Un cambio en `db/init/` no se aplica | Esos scripts solo corren con el volumen vacío | Los scripts de ingesta aplican `01_` y `02_` solos; para empezar de cero: `docker compose down -v` (**borra los datos**) |
| MLflow responde 403 a otro contenedor | Su nombre de host no está en `--allowed-hosts` | Agregarlo en `docker-compose.yml` |
| Las tareas de Airflow fallan sin log, o la interfaz no muestra logs | Los servicios de Airflow no comparten el secreto | Revisar que `AIRFLOW_SECRET` esté en `.env` y recrear: `docker compose up -d` |
| Airflow se reinicia o se queda lento | Poca memoria para Docker | Subir a 4 GB o más en Docker Desktop > Settings > Resources |
| `dvc push` da 401 | Falta el token de DagsHub o está mal | Repetir la configuración del token (sección DVC) |
| `cargar_clima` dice que la lluvia viene vacía | El modelo de Open-Meteo no trae lluvia diaria | Diagnosticar con `python -m ingest.cargar_clima --diagnosticar`; usar `era5` |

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
├── api/                 # API en FastAPI (ver "API e interfaz")
├── frontend/            # interfaz en Streamlit
├── mlflow/Dockerfile    # servidor de MLflow con driver de Postgres
├── airflow/
│   ├── Dockerfile       #   Airflow 3.3.2 con las dependencias de ingest/
│   ├── requirements.txt #   librerías que usan las tareas
│   ├── crear_bd.py      #   crea la base "airflow" si falta
│   └── dags/            #   DAG mensual actualizar_datos
├── scripts/
│   ├── verificar.py     #   revisa que todo funcione (servicios, direcciones, datos, DAG)
│   └── probar_mlflow.py #   prueba de punta a punta de MLflow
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
