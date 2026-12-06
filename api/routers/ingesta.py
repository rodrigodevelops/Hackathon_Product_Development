"""Endpoints de ingesta: disparan, consultan y cancelan el DAG de Airflow que
actualiza los datos.

Lanzar y cancelar piden la clave INGEST_TOKEN (cabecera `Authorization: Bearer`)
si está configurada. Vacía, cualquiera puede hacerlo: bien en una máquina local,
no en un servidor público. Consultar el avance siempre está abierto: solo lee.
"""

from __future__ import annotations

import logging
import os
import secrets
from functools import lru_cache
from typing import Annotated

from contracts.esquemas import Ingesta
from fastapi import APIRouter, Depends, HTTPException, Path, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from api.airflow import AirflowNoDisponible, ClienteAirflow, EjecucionNoEncontrada, EjecucionTerminada

router = APIRouter(tags=["ingesta"])
log = logging.getLogger(__name__)

if not os.getenv("INGEST_TOKEN"):
    log.warning("POST /ingest no pide clave (INGEST_TOKEN vacío): cualquiera puede actualizar "
                "los datos. Bien en una máquina local; en un servidor público, ponle una clave.")


@lru_cache
def airflow() -> ClienteAirflow:
    return ClienteAirflow()


def exigir_clave(credenciales: Annotated[HTTPAuthorizationCredentials | None,
                                         Depends(HTTPBearer(auto_error=False))]) -> None:
    """Si INGEST_TOKEN tiene valor, la petición debe traer esa clave."""
    clave = os.getenv("INGEST_TOKEN")
    if not clave:
        return
    enviada = credenciales.credentials if credenciales else ""
    if not secrets.compare_digest(enviada.encode(), clave.encode()):
        raise HTTPException(401, "Falta la clave para actualizar los datos o no es correcta",
                            headers={"WWW-Authenticate": "Bearer"})


Airflow = Annotated[ClienteAirflow, Depends(airflow)]
Ejecucion = Annotated[str, Path(pattern=r"^[A-Za-z0-9_.:+-]{1,250}$",
                                description="id que devolvió POST /ingest")]
NO_DISPONIBLE = {503: {"description": "Airflow no responde, rechaza el token o no tiene el DAG"}}
SIN_CLAVE = {401: {"description": "Falta INGEST_TOKEN o no es correcta (solo si está configurada)"}}


@router.post("/ingest", response_model=Ingesta, status_code=202, dependencies=[Depends(exigir_clave)],
             responses={200: {"description": "Ya había una ingesta en curso: se devuelve esa"},
                        **SIN_CLAVE, **NO_DISPONIBLE})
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


@router.get("/ingest/{ejecucion}", response_model=Ingesta, responses=NO_DISPONIBLE)
def ingest_status(airflow: Airflow, ejecucion: Ejecucion):
    """Estado de una ingesta y de cada una de sus tareas."""
    try:
        return airflow.estado(ejecucion)
    except EjecucionNoEncontrada as e:
        raise HTTPException(404, str(e)) from e
    except AirflowNoDisponible as e:
        raise HTTPException(503, str(e)) from e


@router.post("/ingest/{ejecucion}/cancel", response_model=Ingesta, dependencies=[Depends(exigir_clave)],
             responses={409: {"description": "La ingesta ya terminó"}, **SIN_CLAVE, **NO_DISPONIBLE})
def ingest_cancel(airflow: Airflow, ejecucion: Ejecucion):
    """Cancela una ingesta en cola o en curso (por ejemplo, si quedó esperando un
    reintento porque el sitio del MAGA no respondió). Después se puede lanzar otra."""
    try:
        return airflow.cancelar(ejecucion)
    except EjecucionNoEncontrada as e:
        raise HTTPException(404, str(e)) from e
    except EjecucionTerminada as e:
        raise HTTPException(409, str(e)) from e
    except AirflowNoDisponible as e:
        raise HTTPException(503, str(e)) from e
