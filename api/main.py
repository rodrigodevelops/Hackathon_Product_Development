"""API de PrecioAlerta GT.

GET /health lo usa docker compose para saber si la API está lista
(ver contracts/infra-api.md): no depende del modelo, que puede no existir aún.
Los demás endpoints están en api/routers/.

Correr en tu máquina, desde la raíz del repositorio:
    uvicorn api.main:app --reload
"""

import os
from pathlib import Path

import logging
from contextlib import asynccontextmanager

import psycopg
import requests
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api import servicios
from api.modelo import HORIZONTE_MAX
from api.routers import datos, escenarios, ingesta, llm, modelo

# En tu máquina lee el .env de la raíz del repo. Dentro de Docker no hay .env
# (lo excluye .dockerignore) y las variables las pone docker-compose.yml.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

log = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    """Carga el modelo una sola vez al arrancar, no en la primera petición. Si MLflow no responde, el
    servicio lo dice en el log y usa la copia de respaldo o el ingenuo; la API arranca igual."""
    if os.getenv("MODELO_CARGAR_AL_INICIO", "1") == "1":
        log.info("Modelo al arrancar: %s", servicios.pronosticador().cargar())
    yield


app = FastAPI(
    title="PrecioAlerta GT",
    description="Pronóstico de precios de alimentos básicos en Guatemala.",
    version="0.7.0",
    lifespan=ciclo_de_vida,
)
app.include_router(datos.router)
app.include_router(llm.router)
app.include_router(escenarios.router)
app.include_router(ingesta.router)
app.include_router(modelo.router)


@app.exception_handler(psycopg.OperationalError)
def base_no_responde(request, exc):
    """Postgres caído o lento: 503 (servicio no disponible) en vez de 500."""
    return JSONResponse({"detail": "La base de datos no responde. Intenta de nuevo en unos minutos."},
                        status_code=503)


@app.exception_handler(servicios.HorizonteInvalido)
def horizonte_invalido(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.exception_handler(RequestValidationError)
async def validacion(request, exc: RequestValidationError):
    """Un horizonte fuera de rango (`meses`, en la URL o en el cuerpo) da un mensaje claro; lo demás, el
    detalle de siempre de FastAPI."""
    if any(e.get("loc") and e["loc"][-1] == "meses" for e in exc.errors()):
        return JSONResponse({"detail": f"horizonte permitido: 1 a {HORIZONTE_MAX} meses"}, status_code=422)
    return await request_validation_exception_handler(request, exc)


@app.exception_handler(servicios.SinDatosRecientes)
def sin_datos_recientes(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=503)


def revisar_db() -> str:
    with psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
        dbname=os.getenv("POSTGRES_DB"),
        connect_timeout=3,
    ) as con:
        con.execute("SELECT 1")
    return "ok"


def revisar_mlflow() -> str:
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    requests.get(f"{uri}/health", timeout=3).raise_for_status()
    return "ok"


@app.get("/health", tags=["infraestructura"])
def health():
    """Estado de la API y de los servicios de los que depende. 200 si todo responde, 503 si no."""
    estado = {}
    for nombre, revisar in [("db", revisar_db), ("mlflow", revisar_mlflow)]:
        try:
            estado[nombre] = revisar()
        except Exception as e:
            estado[nombre] = f"error: {type(e).__name__}"
    todo_ok = all(v == "ok" for v in estado.values())
    return JSONResponse({"estado": "ok" if todo_ok else "error", **estado},
                        status_code=200 if todo_ok else 503)
