"""Endpoints del simulador: /scenarios, /scenario y /menu."""

from __future__ import annotations

from typing import Annotated

from contracts.esquemas import CostoMenu, Escenario, ResultadoEscenario, SolicitudEscenario, SolicitudMenu
from fastapi import APIRouter, Depends, HTTPException

from api import escenarios, servicios
from api.db import Repositorio
from api.modelo import Pronosticador

router = APIRouter(tags=["escenarios"])

Repo = Annotated[Repositorio, Depends(servicios.repositorio)]
Modelo = Annotated[Pronosticador, Depends(servicios.pronosticador)]


@router.get("/scenarios", response_model=list[Escenario])
def scenarios(repo: Repo):
    """Eventos pasados que se pueden simular. Además existe el escenario 'personalizado'."""
    return escenarios.listar(repo)


@router.post("/scenario", response_model=ResultadoEscenario)
def scenario(solicitud: SolicitudEscenario, repo: Repo, modelo: Modelo):
    """Pronóstico si se repitiera un evento pasado (o con un ajuste personalizado),
    junto al pronóstico normal de cada producto."""
    try:
        return escenarios.simular(repo, modelo, solicitud)
    except servicios.NoEncontrado as e:
        raise HTTPException(404, str(e)) from e


@router.post("/menu", response_model=CostoMenu)
def menu(solicitud: SolicitudMenu, repo: Repo, modelo: Modelo):
    """Costo de una lista de compras hoy y en los meses pronosticados, con su rango.
    Acepta un escenario opcional (mismos campos que /scenario)."""
    try:
        return escenarios.costo_menu(repo, modelo, solicitud)
    except servicios.NoEncontrado as e:
        raise HTTPException(404, str(e)) from e
