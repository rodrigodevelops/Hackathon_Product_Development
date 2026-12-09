"""El modelo que usa la API: cuál está cargado y recargarlo sin reiniciar.

POST /model/reload lo llama el reentrenamiento (modelado/entrenar.py, DAG reentrenar_modelo) después de
mover el alias de producción: la API carga la versión nueva y vacía la caché de pronósticos y de /alerts.
Pide la misma clave que POST /ingest (INGEST_TOKEN) si está configurada.
"""

from __future__ import annotations

from typing import Annotated

from contracts.esquemas import EstadoModelo
from fastapi import APIRouter, Depends

from api import servicios
from api.db import Repositorio
from api.modelo import Pronosticador
from api.routers.ingesta import SIN_CLAVE, exigir_clave

router = APIRouter(tags=["modelo"])
Modelo = Annotated[Pronosticador, Depends(servicios.pronosticador)]
Repo = Annotated[Repositorio, Depends(servicios.repositorio)]


@router.get("/model", response_model=EstadoModelo)
def model(modelo: Modelo):
    """El modelo cargado: nombre y versión en MLflow, y si vino de MLflow o de la copia de respaldo."""
    return servicios.estado_modelo(modelo)


@router.post("/model/reload", response_model=EstadoModelo, dependencies=[Depends(exigir_clave)],
             responses=SIN_CLAVE)
def model_reload(modelo: Modelo, repo: Repo):
    """Vuelve a leer el alias del modelo en MLflow ya (sin esperar la revisión de cada 5 minutos), carga la
    versión nueva si cambió, vacía la caché de pronósticos y vuelve a calcular /alerts con el modelo nuevo.
    Si MLflow no responde, sigue con el modelo que tenía."""
    return servicios.recargar_modelo(modelo, repo)
