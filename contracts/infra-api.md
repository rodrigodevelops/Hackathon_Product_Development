# Contrato de infraestructura: API e interfaz

Acuerdo entre infraestructura (persona 1) y API e interfaz (persona 3) sobre
cómo corren `api/` y `frontend/` dentro de `docker compose`. Ya existe un
esqueleto que funciona: reemplaza el contenido, no la estructura.

## Lo que ya está listo

- `api/` y `frontend/` con su `Dockerfile`, `requirements.txt` y un archivo de
  esqueleto (`api/main.py`, `frontend/app.py`).
- Los servicios `api` y `frontend` en `docker-compose.yml`, con healthcheck y
  orden de arranque: `db` y `mlflow` → `api` → `frontend`.

## Reglas

1. **Punto de entrada de la API:** el objeto `app` de FastAPI vive en
   `api/main.py`. Puedes crear más archivos dentro de `api/` e importarlos
   como `from api.algo import ...`.
2. **`GET /health` es obligatorio.** Debe devolver 200 cuando la API está lista
   y 503 si no. El esqueleto ya lo implementa (revisa Postgres y MLflow):
   consérvalo o mantenlo equivalente. Docker no deja arrancar la interfaz
   hasta que `/health` responde 200.
3. **La interfaz solo habla con la API**, usando la variable `API_URL`.
   Nunca se conecta directo a Postgres ni a MLflow. Si la interfaz necesita un
   dato, la API lo expone en un endpoint.
4. **Punto de entrada de la interfaz:** `frontend/app.py`.
5. **Configuración solo por variables de entorno.** Nada de direcciones, claves
   ni nombres de modelos escritos en el código. Si necesitas una variable nueva,
   agrégala al servicio `api` en `docker-compose.yml` y a `.env.example`.
6. **Dependencias:** agrégalas a `api/requirements.txt` o
   `frontend/requirements.txt`, con versión fija. MLflow debe ser `3.17.2`,
   igual que el servidor.
7. **Modelos de Pydantic compartidos** (contrato 2) van en `contracts/`,
   que ya se copia dentro de la imagen de la API.

## Variables de entorno que recibe la API

| Variable | Valor dentro de Docker | Para qué |
|---|---|---|
| `POSTGRES_HOST` | `db` | Base de precios (leer `precios`, `productos`, vistas) |
| `POSTGRES_PORT` | `5432` | |
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | del `.env` | |
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` | Cargar `models:/precio_alerta@champion` |
| `OPENROUTER_API_KEY` | del `.env` | LLM |
| `OPENROUTER_MODEL` | del `.env` | Modelo de lenguaje por defecto |
| `AIRFLOW_URL` | `http://airflow-apiserver:8080` | `POST /ingest` dispara el DAG `actualizar_datos` |
| `AIRFLOW_USERNAME`, `AIRFLOW_PASSWORD` | del `.env` (vacíos por defecto) | Pedir el token de Airflow; vacíos = modo sin inicio de sesión |
| `INGEST_TOKEN` | del `.env` (vacía por defecto) | Clave para lanzar o cancelar la ingesta; vacía = sin clave |

La interfaz recibe solo `API_URL=http://api:8000`.

## Puertos en tu máquina

| Servicio | Dirección |
|---|---|
| API | <http://localhost:8000> (documentación en `/docs`) |
| Interfaz | <http://localhost:8501> |

## Cómo trabajar

Para programar es más rápido correr la API y la interfaz en tu máquina, con
Postgres y MLflow en Docker:

```powershell
docker compose up -d db mlflow
pip install -r api/requirements.txt -r frontend/requirements.txt
uvicorn api.main:app --reload           # http://localhost:8000/docs
streamlit run frontend/app.py           # en otra terminal
```

En tu máquina las variables salen del `.env` (Postgres en `localhost`, MLflow
en `http://localhost:5000`).

Antes de subir tus cambios, prueba que funcione dentro de Docker:

```powershell
docker compose up -d --build api frontend
docker compose ps        # api y frontend deben decir "healthy"
```
