"""Lógica de negocio compartida por los endpoints y, después, por las
herramientas del LLM: así el chat y la API dan siempre los mismos números."""

from __future__ import annotations

from datetime import date
from functools import lru_cache

from contracts.esquemas import (Alerta, Alertas, Historial, Producto, Pronostico,
                                PuntoPrecio, PuntoPronostico)

from api.db import InfoProducto, Repositorio
from api.modelo import Pronosticador


class NoEncontrado(Exception):
    """El producto no existe o no se pronostica."""


def mes(f: date) -> str:
    return f.strftime("%Y-%m")


@lru_cache
def repositorio() -> Repositorio:
    return Repositorio()


@lru_cache
def pronosticador() -> Pronosticador:
    return Pronosticador()


def a_producto(p: InfoProducto) -> Producto:
    return Producto(id=p.id, nombre=p.nombre, grupo=p.grupo, mercado=p.mercado,
                    unidad=p.unidad, ultimo_dato=mes(p.ultimo_dato) if p.ultimo_dato else None,
                    meses_con_dato=p.meses_con_dato)


def listar_productos(repo: Repositorio) -> list[Producto]:
    return [a_producto(p) for p in repo.productos_activos()]


def historial(repo: Repositorio, producto_id: str, desde: date | None = None) -> Historial:
    info = repo.producto(producto_id)
    if info is None:
        raise NoEncontrado(f"No existe el producto '{producto_id}'")
    precios = repo.historial(producto_id, desde)
    return Historial(producto=producto_id, unidad=info.unidad,
                     precios=[PuntoPrecio(mes=mes(f), precio=p) for f, p in precios])


def pronostico(repo: Repositorio, modelo: Pronosticador, producto_id: str, meses: int) -> Pronostico:
    info = repo.producto(producto_id)
    if info is None or not info.activo:
        raise NoEncontrado(f"'{producto_id}' no es un producto que se pronostique. "
                           "Consulta la lista en /products")
    hist = repo.historial(producto_id)
    if not hist:
        raise NoEncontrado(f"'{producto_id}' no tiene precios cargados")
    nombre, puntos = modelo.pronosticar(producto_id, hist, meses)
    ultima_fecha, ultimo_precio = hist[-1]
    return Pronostico(
        producto=producto_id, unidad=info.unidad, modelo=nombre,
        ultimo_dato_real=mes(ultima_fecha), ultimo_precio=ultimo_precio,
        pronostico=[PuntoPronostico(mes=mes(p.fecha), precio=p.precio,
                                    lim_inf=p.lim_inf, lim_sup=p.lim_sup) for p in puntos],
    )


def alertas(repo: Repositorio, modelo: Pronosticador, umbral: float, meses: int) -> Alertas:
    """Productos cuyo precio esperado sube al menos `umbral` (0.10 = 10 %) sobre
    el último precio real en algún mes del horizonte. Se reporta el mes de mayor alza."""
    lista = []
    for info in repo.productos_activos():
        try:
            pr = pronostico(repo, modelo, info.id, meses)
        except NoEncontrado:
            continue
        pico = max(pr.pronostico, key=lambda p: p.precio)
        cambio = pico.precio / pr.ultimo_precio - 1
        if cambio >= umbral:
            lista.append(Alerta(producto=info.id, nombre=info.nombre, unidad=info.unidad,
                                mes=pico.mes, precio_actual=pr.ultimo_precio,
                                precio_esperado=pico.precio, cambio=round(cambio, 4),
                                modelo=pr.modelo))
    lista.sort(key=lambda a: a.cambio, reverse=True)
    return Alertas(umbral=umbral, meses=meses, alertas=lista)
