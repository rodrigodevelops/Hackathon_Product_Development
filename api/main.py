"""API de PrecioAlerta GT.

GET /health lo usa docker compose para saber si la API está lista
(ver contracts/infra-api.md): no depende del modelo, que puede no existir aún.
Los demás endpoints están en api/routers/.

Correr en tu máquina, desde la raíz del repositorio:
    uvicorn api.main:app --reload
"""

import os
from pathlib import Path

import psycopg
import requests
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from api.routers import datos, escenarios, ingesta, llm

# En tu máquina lee el .env de la raíz del repo. Dentro de Docker no hay .env
# (lo excluye .dockerignore) y las variables las pone docker-compose.yml.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

app = FastAPI(
    title="PrecioAlerta GT",
    description="Pronóstico de precios de alimentos básicos en Guatemala.",
    version="0.5.0",
)
app.include_router(datos.router)
app.include_router(llm.router)
app.include_router(escenarios.router)
app.include_router(ingesta.router)


@app.exception_handler(psycopg.OperationalError)
def base_no_responde(request, exc):
    """Postgres caído o lento: 503 (servicio no disponible) en vez de 500."""
    return JSONResponse({"detail": "La base de datos no responde. Intenta de nuevo en unos minutos."},
                        status_code=503)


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
