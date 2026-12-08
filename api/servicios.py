"""Lógica de negocio compartida por los endpoints y, después, por las
herramientas del LLM: así el chat y la API dan siempre los mismos números."""

from __future__ import annotations

from datetime import date
from functools import lru_cache

from contracts.esquemas import (Alerta, Alertas, ComparacionHistorica, ConfianzaPronostico,
                                ContextoExplicacion, Historial, InfluenciaVariable, Producto, Pronostico,
                                PuntoPrecio, PuntoPronostico, ReglaAlerta)
from modelado import alertas as reglas_alerta
from modelado import explicacion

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


def alertas(repo: Repositorio, modelo: Pronosticador, umbral: float | None = None, meses: int = 3) -> Alertas:
    """Alertas de alza y de baja con la regla calibrada de modelado/alertas.py, sobre el pronóstico del mes
    siguiente al último dato real. `umbral` (0.10 = 10 %) reemplaza al calibrado si se da. Un producto que
    usa el modelo ingenuo es de baja confianza y nunca se alerta. `meses` se conserva por compatibilidad:
    la regla se calibró a 1 mes."""
    regla = reglas_alerta.resumen_regla(umbral)
    filas, pronosticos = [], {}
    for info in repo.productos_activos():
        try:
            pr = pronostico(repo, modelo, info.id, max(meses, regla["horizonte"]))
        except NoEncontrado:
            continue
        p = pr.pronostico[regla["horizonte"] - 1]
        pronosticos[info.id] = (info, pr)
        filas.append({"producto": info.id, "mes": p.mes, "precio_actual": pr.ultimo_precio, "precio": p.precio,
                      "lim_inf": p.lim_inf, "lim_sup": p.lim_sup, "horizonte": regla["horizonte"],
                      "confianza": "baja" if pr.modelo == "ingenuo" else "normal"})
    r = reglas_alerta.evaluar(filas, regla["umbral"], regla["margen"])

    def a_alerta(a: dict) -> Alerta:
        info, pr = pronosticos[a["producto"]]
        return Alerta(producto=a["producto"], nombre=info.nombre, unidad=info.unidad, mes=a["mes"],
                      precio_actual=a["precio_actual"], precio_esperado=a["precio_esperado"],
                      cambio=round(a["precio_esperado"] / a["precio_actual"] - 1, 4), modelo=pr.modelo,
                      tipo=a["tipo"], nivel=a["nivel"], horizonte=a["horizonte"], lim_inf=a["lim_inf"],
                      lim_sup=a["lim_sup"], confianza=a["confianza"])
    return Alertas(umbral=regla["umbral"], meses=meses, alertas=[a_alerta(a) for a in r["alertas"]],
                   oportunidades=[a_alerta(a) for a in r["oportunidades"]], regla=ReglaAlerta(**regla))


def contexto(repo: Repositorio, modelo: Pronosticador, pron: Pronostico) -> ContextoExplicacion:
    """Lo verificable detrás del pronóstico del primer mes: variables (SHAP), comparación con el mismo mes
    de otros años y el error histórico del modelo en el producto."""
    primero = pron.pronostico[0]
    x = modelo.explicar(pron.producto, 1)
    ingenuo = pron.modelo == "ingenuo"
    error = None if x is None else x["error_ingenuo_pct" if ingenuo else "error_promedio_pct"]
    conf = explicacion.confianza(error, None if x is None else x["error_ingenuo_pct"], 1, baja=ingenuo)
    return ContextoExplicacion(
        horizonte=1,
        variables=[InfluenciaVariable(**v) for v in (x["variables"] if x and not ingenuo else [])],
        cambio_base_pct=None if x is None or ingenuo else x["cambio_base_pct"],
        comparacion=ComparacionHistorica(**explicacion.comparacion_historica(repo.historial(pron.producto),
                                                                             primero.mes)),
        confianza=ConfianzaPronostico(**conf))
