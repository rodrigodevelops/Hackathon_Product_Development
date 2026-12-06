"""Endpoints del LLM: /explain y /chat."""

from __future__ import annotations

from typing import Annotated

from contracts.esquemas import Explicacion, RespuestaChat, SolicitudChat, SolicitudExplicacion
from fastapi import APIRouter, Depends, HTTPException

from api import servicios
from api.db import Repositorio
from api.llm import asistente
from api.modelo import Pronosticador

router = APIRouter(tags=["LLM"])

Repo = Annotated[Repositorio, Depends(servicios.repositorio)]
Modelo = Annotated[Pronosticador, Depends(servicios.pronosticador)]
Cliente = Annotated[object, Depends(asistente.llm)]


@router.post("/explain", response_model=Explicacion)
def explain(solicitud: SolicitudExplicacion, repo: Repo, modelo: Modelo, cliente: Cliente):
    """Explica el pronóstico de un producto en lenguaje sencillo. La recomendación sale
    de reglas sobre el pronóstico; si no hay LLM, o si el LLM cita cifras que no salen
    de los datos, responde con una plantilla (`generado_por = "plantilla"`)."""
    try:
        return asistente.explicar(solicitud.producto, solicitud.meses, repo, modelo, cliente)
    except servicios.NoEncontrado as e:
        raise HTTPException(404, str(e)) from e


@router.post("/chat", response_model=RespuestaChat)
def chat(solicitud: SolicitudChat, repo: Repo, modelo: Modelo, cliente: Cliente):
    """Responde preguntas en lenguaje natural. El LLM consulta los datos con herramientas;
    las cifras que no salen de ellas se listan en `cifras_no_verificadas`."""
    if solicitud.mensajes[-1].rol != "usuario":
        raise HTTPException(422, "El último mensaje debe ser del usuario")
    try:
        return asistente.conversar(solicitud.mensajes, repo, modelo, cliente)
    except asistente.LLMNoDisponible as e:
        raise HTTPException(503, str(e)) from e
