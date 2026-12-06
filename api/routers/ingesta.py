"""Endpoint de ingesta: dispara el DAG de Airflow que actualiza los datos."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from contracts.esquemas import Ingesta
from fastapi import APIRouter, Depends, HTTPException, Path, Response

from api.airflow import AirflowNoDisponible, ClienteAirflow, EjecucionNoEncontrada

router = APIRouter(tags=["ingesta"])


@lru_cache
def airflow() -> ClienteAirflow:
    return ClienteAirflow()


Airflow = Annotated[ClienteAirflow, Depends(airflow)]


@router.post("/ingest", response_model=Ingesta, status_code=202,
             responses={200: {"description": "Ya había una ingesta en curso: se devuelve esa"},
                        503: {"description": "Airflow no responde, rechaza el token o no tiene el DAG"}})
def ingest(airflow: Airflow, response: Response):
    """Dispara la ingesta de los datos más recientes (DAG `actualizar_datos` de Airflow:
    precios del MAGA, eventos, clima, validación y entrenamiento). Responde enseguida;
    el avance se consulta en `GET /ingest/{ejecucion}`."""
    try:
        ingesta = airflow.disparar()
    except AirflowNoDisponible as e:
        raise HTTPException(503, str(e)) from e
    if ingesta.ya_en_curso:
        response.status_code = 200
    return ingesta


@router.get("/ingest/{ejecucion}", response_model=Ingesta)
def ingest_status(airflow: Airflow,
                  ejecucion: Annotated[str, Path(pattern=r"^[A-Za-z0-9_.:+-]{1,250}$",
                                                 description="id que devolvió POST /ingest")]):
    """Estado de una ingesta y de cada una de sus tareas."""
    try:
        return airflow.estado(ejecucion)
    except EjecucionNoEncontrada as e:
        raise HTTPException(404, str(e)) from e
    except AirflowNoDisponible as e:
        raise HTTPException(503, str(e)) from e
