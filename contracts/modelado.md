# Contrato de infraestructura: modelado

Acuerdo entre infraestructura (persona 1) y modelado (persona 2) sobre cómo
entrena el modelado, de dónde saca los datos y cómo deja el modelo para la API.

## Cómo empezar

```powershell
git clone https://github.com/rodrigodevelops/Hackathon_Product_Development.git
cd Hackathon_Product_Development
copy .env.example .env               # cambia POSTGRES_PASSWORD y AIRFLOW_SECRET
docker compose up -d --build
python scripts/verificar.py --dag    # carga todos los datos (unos minutos, necesita internet)
```

Al terminar tienes `data/procesado/` con los datos listos y MLflow en
<http://localhost:5000>.

Si solo quieres los archivos sin levantar nada, o necesitas los datos exactos
de un commit anterior, usa DVC. Necesitas una cuenta gratuita en DagsHub y un
token, incluso para leer (ver la sección DVC del [README](../README.md)).

## Los datos

Entrena **solo** con los archivos de `data/procesado/`, no consultando Postgres.
Son la foto versionada con DVC: así cualquiera puede reproducir tu modelo con
los mismos datos. El detalle de cada archivo está en [README.md](README.md).

Cosas que conviene saber de los datos:

- **Retraso:** el MAGA publica con unos 3 meses de retraso. El último precio
  real está en `manifiesto.json` (`archivos["precios.csv"]["hasta"]`); el
  pronóstico empieza el mes siguiente.
- **Series activas:** `productos.csv` con `activo = True` (las 10 de
  `ingest/productos.yml`). `precios.csv` trae las 319 series; filtra.
- **Huecos:** las 10 activas no tienen meses faltantes; otras series sí.
- **Clima:** usa la anomalía (lluvia del mes contra el promedio de ese mismo
  mes en esa región), no los milímetros. ERA5 tiene unos 25 km de resolución y
  algunas zonas salen con niveles poco realistas (Quetzaltenango, demasiado
  alto); la anomalía cancela ese error. La relación sugerida entre productos y
  regiones está en `ingest/zonas.yml`.
- **Eventos:** `eventos_mes.csv` tiene una fila por evento y mes afectado;
  conviértelo en columnas 0/1.

## Dónde va el código

- Todo en la carpeta `modelado/`, con un `modelado/__init__.py` vacío.
- El punto de entrada es `modelado/entrenar.py`. Debe correr así, desde la raíz
  del repositorio: `python -m modelado.entrenar`. Es exactamente lo que ejecuta
  la tarea `entrenar_modelos` del DAG, que hoy dice "pendiente" y empieza a
  entrenar sola en cuanto ese archivo existe.
- Si algo falla, el script debe terminar con error (una excepción o
  `sys.exit(1)`), para que Airflow marque la tarea en rojo.
- Rutas relativas a la raíz del repositorio (`data/procesado/precios.csv`),
  nunca rutas de tu máquina (`C:\Users\...`): dentro de Airflow el repositorio
  vive en `/opt/airflow/proyecto`.

## Librerías: en dos lugares

El entrenamiento corre en tu máquina mientras desarrollas y **dentro de la
imagen de Airflow** cuando lo corre el DAG. Cada librería nueva va en:

1. `modelado/requirements.txt`, para tu entorno local.
2. [`airflow/requirements.txt`](../airflow/requirements.txt), para que exista
   dentro de Airflow. Después: `docker compose up -d --build`.

Usa versiones fijas. Si una librería necesita compilar o paquetes del sistema
(Prophet, por ejemplo), pruébala pronto dentro de Docker: es lo que más se
complica.

## MLflow

- **Dirección:** léela de la variable `MLFLOW_TRACKING_URI` (en tu máquina
  sale del `.env`: `http://localhost:5000`; dentro de Airflow ya vale
  `http://mlflow:5000`). No la escribas en el código.
- **Versión:** tu cliente debe ser `mlflow==3.17.2`, igual que el servidor.
- **Versión de los datos** en cada run:

  ```python
  from ingest.exportar import version_datos
  mlflow.log_param("datos_version", version_datos())
  ```

- **El modelo para la API (contrato 3):** se registra como `precio_alerta` y
  la versión que usa la API lleva el alias `champion`. La API lo carga con
  `mlflow.pyfunc.load_model("models:/precio_alerta@champion")`, así que debe
  ser un `pyfunc` (si es SARIMA, LightGBM u otro, envuélvelo en una clase
  `mlflow.pyfunc.PythonModel`). La entrada y salida de `predict()` las acuerdas
  con la persona 3 y se documentan en `contracts/README.md`.
- **Cuándo mover `champion`:** solo cuando el modelo nuevo le gane al actual
  en el backtest. El DAG reentrena cada mes; si el nuevo no mejora, el alias
  se queda donde estaba.

## Cada máquina entrena su propio modelo

Cada integrante tiene su propio MLflow local, así que un modelo registrado en
tu máquina no aparece en las de los demás. Por eso `entrenar.py` debe poder
correr de principio a fin sin intervención: el DAG lo ejecuta en cada máquina
y todas terminan con un `champion` entrenado con los mismos datos versionados.
Esto también demuestra que el entrenamiento es reproducible.

## Cómo probar

```powershell
python -m modelado.entrenar      # en tu máquina, con .venv activo
```

Y dentro de Airflow, antes de abrir el pull request:

```powershell
docker compose up -d --build
python scripts/verificar.py --dag
```

La tarea `entrenar_modelos` debe quedar en verde y el modelo debe aparecer en
<http://localhost:5000> con el alias `champion`.

## Cambios a este contrato

Cambios a `airflow/requirements.txt`, al DAG o al compose: por pull request,
los aprueba la persona 1.
