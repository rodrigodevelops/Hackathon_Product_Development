"""Endpoints de datos y pronóstico: /products, /prices, /forecast, /alerts."""

from __future__ import annotations

from datetime import date
from typing import Annotated

from contracts.esquemas import Alertas, Historial, Producto, Pronostico
from fastapi import APIRouter, Depends, HTTPException, Query

from api import servicios
from api.db import Repositorio
from api.modelo import HORIZONTE_MAX, Pronosticador

router = APIRouter()

Repo = Annotated[Repositorio, Depends(servicios.repositorio)]
Modelo = Annotated[Pronosticador, Depends(servicios.pronosticador)]
Meses = Annotated[int, Query(ge=1, le=HORIZONTE_MAX, description="Meses a pronosticar después del último "
                                                                  "dato real: 1 a 3")]


@router.get("/products", response_model=list[Producto], tags=["datos"])
def products(repo: Repo, modelo: Modelo):
    """Productos que se pronostican, con su último mes con dato real y su confianza ('baja' si se
    pronostican con el ingenuo)."""
    return servicios.listar_productos(repo, modelo)


@router.get("/prices/{producto}", response_model=Historial, tags=["datos"])
def prices(producto: str, repo: Repo,
           desde: Annotated[str | None, Query(pattern=r"^\d{4}-\d{2}$",
                                              description="Primer mes, AAAA-MM")] = None):
    """Historial mensual de precios al mayorista."""
    inicio = date(int(desde[:4]), int(desde[5:]), 1) if desde else None
    try:
        return servicios.historial(repo, producto, inicio)
    except servicios.NoEncontrado as e:
        raise HTTPException(404, str(e)) from e


@router.get("/forecast/{producto}", response_model=Pronostico, tags=["pronóstico"])
def forecast(producto: str, repo: Repo, modelo: Modelo, meses: Meses = 3):
    """Pronóstico de 1 a 3 meses con intervalo. El MAGA publica con unos 3 meses de retraso,
    así que el pronóstico empieza el mes siguiente al último dato real. 404 si el producto no
    existe, 422 si el horizonte no es de 1 a 3 meses, 503 si no hay datos recientes."""
    try:
        return servicios.pronostico(repo, modelo, producto, meses)
    except servicios.NoEncontrado as e:
        raise HTTPException(404, str(e)) from e


@router.get("/alerts", response_model=Alertas, tags=["pronóstico"])
def alerts(repo: Repo, modelo: Modelo, meses: Meses = 3,
           umbral: Annotated[float | None, Query(gt=0, le=1, description="0.10 = alza de 10 % o más. "
                                                 "Vacío = el umbral calibrado (ver 'regla')")] = None):
    """Alertas de alza (y oportunidades de baja) a 1 mes, con la regla calibrada en el backtesting:
    alza de al menos el umbral, un intervalo que no prevé una baja fuerte y un producto que no es de
    baja confianza. Listas vacías si no hay."""
    return servicios.alertas(repo, modelo, umbral, meses)
