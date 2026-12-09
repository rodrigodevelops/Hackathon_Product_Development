"""Lógica de negocio compartida por los endpoints y por las herramientas del LLM: así el chat y la API
dan siempre los mismos números.

Capa de adaptación: los pronósticos, las alertas, los escenarios y el contexto los da el servicio del
modelado (modelado/servicio_pronostico.py, vía api.modelo.Pronosticador); aquí solo se leen los precios
de Postgres (api.db) y se convierte la salida a los modelos de Pydantic del contrato (contracts/esquemas.py).
"""

from __future__ import annotations

import logging
import time
from datetime import date
from functools import lru_cache

from contracts.esquemas import (Alerta, Alertas, ComparacionHistorica, ConfianzaPronostico,
                                ContextoExplicacion, EstadoModelo, Historial, InfluenciaVariable, Producto,
                                Pronostico, PuntoPrecio, PuntoPronostico, ReglaAlerta)
from modelado import servicio_pronostico as SP

from api.db import InfoProducto, Repositorio
from api.modelo import Pronosticador

log = logging.getLogger(__name__)


class NoEncontrado(Exception):
    """El producto no existe o no se pronostica (404)."""


class SinDatosRecientes(Exception):
    """El producto no tiene precios, o son muy viejos (503)."""


HorizonteInvalido = SP.HorizonteInvalido   # 422: horizonte permitido: 1 a 3 meses


def mes(f: date) -> str:
    return f.strftime("%Y-%m")


@lru_cache
def repositorio() -> Repositorio:
    return Repositorio()


@lru_cache
def pronosticador() -> Pronosticador:
    return Pronosticador()


# Los eventos (para no corregir sus picos al armar las variables) cambian casi nunca: 5 minutos de caché.
_EVENTOS: dict = {"en": -1e9, "valor": []}


def eventos_cacheados(repo: Repositorio) -> list:
    if time.monotonic() - _EVENTOS["en"] > 300:
        try:
            _EVENTOS["valor"] = list(repo.eventos())
        except Exception:      # un repositorio sin eventos (pruebas) o la tabla vacía
            _EVENTOS["valor"] = []
        _EVENTOS["en"] = time.monotonic()
    return _EVENTOS["valor"]


# La última respuesta de /alerts y la firma de los datos con que se calculó (ver alertas()).
_ALERTAS: dict = {}


_ULTIMO: dict = {"en": -1e9, "repo": None, "valor": None}


def _ultimo_de_la_base(repo: Repositorio) -> date | None:
    """El último mes con precio de toda la base (para saber si un producto quedó sin datos recientes).
    Un minuto de caché: un escenario de todos los productos lo pide una vez por producto."""
    if _ULTIMO["repo"] is not repo or time.monotonic() - _ULTIMO["en"] > 60:
        fechas = [p.ultimo_dato for p in repo.productos_activos() if p.ultimo_dato]
        _ULTIMO.update(en=time.monotonic(), repo=repo, valor=max(fechas) if fechas else None)
    return _ULTIMO["valor"]


def a_producto(p: InfoProducto, confianza: str | None = None) -> Producto:
    return Producto(id=p.id, nombre=p.nombre, grupo=p.grupo, mercado=p.mercado,
                    unidad=p.unidad, ultimo_dato=mes(p.ultimo_dato) if p.ultimo_dato else None,
                    meses_con_dato=p.meses_con_dato, confianza=confianza)


def listar_productos(repo: Repositorio, modelo: Pronosticador | None = None) -> list[Producto]:
    activos = repo.productos_activos()
    conf = modelo.productos([p.id for p in activos]) if modelo is not None else {}
    return [a_producto(p, conf.get(p.id, {}).get("confianza")) for p in activos]


def historial(repo: Repositorio, producto_id: str, desde: date | None = None) -> Historial:
    info = repo.producto(producto_id)
    if info is None:
        raise NoEncontrado(f"No existe el producto '{producto_id}'")
    precios = repo.historial(producto_id, desde)
    return Historial(producto=producto_id, unidad=info.unidad,
                     precios=[PuntoPrecio(mes=mes(f), precio=p) for f, p in precios])


def pronostico(repo: Repositorio, modelo: Pronosticador, producto_id: str, meses: int,
               ultimo_de_la_base: date | None = None) -> Pronostico:
    """Pronóstico de 1 a 3 meses desde el último precio de Postgres. NoEncontrado (404), HorizonteInvalido
    (422) o SinDatosRecientes (503). Un producto de baja confianza responde normal, con confianza 'baja'."""
    SP.validar_horizonte(meses)
    info = repo.producto(producto_id)
    if info is None or not info.activo:
        raise NoEncontrado(f"Producto no disponible: '{producto_id}' no es un producto que se pronostique. "
                           "Consulta la lista en /products")
    hist = repo.historial(producto_id)
    try:
        SP.revisar_recientes(producto_id, hist, ultimo_de_la_base or (hist and _ultimo_de_la_base(repo)))
    except SP.SinDatosRecientes as e:
        raise SinDatosRecientes(str(e)) from e
    nombre, puntos = modelo.pronosticar(producto_id, hist, meses, eventos_cacheados(repo))
    ultima_fecha, ultimo_precio = hist[-1]
    return Pronostico(
        producto=producto_id, unidad=info.unidad, modelo=nombre,
        ultimo_dato_real=mes(ultima_fecha), ultimo_precio=ultimo_precio,
        pronostico=[PuntoPronostico(mes=mes(p.fecha), precio=p.precio,
                                    lim_inf=p.lim_inf, lim_sup=p.lim_sup) for p in puntos],
        confianza=SP.confianza_de(nombre),
    )


def alertas(repo: Repositorio, modelo: Pronosticador, umbral: float | None = None, meses: int = 3) -> Alertas:
    """Alertas de alza y de baja con la regla calibrada (modelado/alertas.py, vía el servicio), sobre el
    pronóstico del mes siguiente al último dato real. `umbral` (0.10 = 10 %) reemplaza al calibrado. Un
    producto de baja confianza (usa el ingenuo) nunca se alerta. `meses` se conserva por compatibilidad: la
    regla se calibró a 1 mes. Los pronósticos quedan en la caché del servicio hasta que cambien los precios."""
    SP.validar_horizonte(meses)
    horizonte = SP.regla_alerta(umbral)["horizonte"]
    activos = repo.productos_activos()
    # Caché hasta que lleguen datos nuevos: la firma cambia si un producto gana un mes o cambia el modelo.
    firma = (umbral, meses, modelo.nombre_champion, tuple((p.id, p.ultimo_dato, p.meses_con_dato) for p in activos))
    if _ALERTAS.get("firma") == firma:
        return _ALERTAS["valor"]
    ultimo = max((p.ultimo_dato for p in activos if p.ultimo_dato), default=None)
    filas, pronosticos = [], {}
    for info in activos:
        try:
            pr = pronostico(repo, modelo, info.id, max(meses, horizonte), ultimo)
        except (NoEncontrado, SinDatosRecientes):
            continue
        p = pr.pronostico[horizonte - 1]
        pronosticos[info.id] = (info, pr)
        filas.append({"producto": info.id, "mes": p.mes, "precio_actual": pr.ultimo_precio, "precio": p.precio,
                      "lim_inf": p.lim_inf, "lim_sup": p.lim_sup, "horizonte": horizonte,
                      "confianza": pr.confianza})
    r = SP.alertas(filas, umbral)

    def a_alerta(a: dict) -> Alerta:
        info, pr = pronosticos[a["producto"]]
        return Alerta(producto=a["producto"], nombre=info.nombre, unidad=info.unidad, mes=a["mes"],
                      precio_actual=a["precio_actual"], precio_esperado=a["precio_esperado"],
                      cambio=round(a["precio_esperado"] / a["precio_actual"] - 1, 4), modelo=pr.modelo,
                      tipo=a["tipo"], nivel=a["nivel"], horizonte=a["horizonte"], lim_inf=a["lim_inf"],
                      lim_sup=a["lim_sup"], confianza=a["confianza"])
    resultado = Alertas(umbral=r["regla"]["umbral"], meses=meses, alertas=[a_alerta(a) for a in r["alertas"]],
                        oportunidades=[a_alerta(a) for a in r["oportunidades"]], regla=ReglaAlerta(**r["regla"]))
    _ALERTAS.update(firma=firma, valor=resultado)
    return resultado


def estado_modelo(modelo: Pronosticador) -> EstadoModelo:
    return EstadoModelo(modelo=modelo.nombre_champion or SP.INGENUO, version=modelo.version,
                        origen=modelo.origen)


def recargar_modelo(modelo: Pronosticador, repo: Repositorio | None = None) -> EstadoModelo:
    """Carga la versión a la que apunta el alias, vacía las cachés (pronósticos, /alerts y último mes) y, con
    `repo`, vuelve a calcular /alerts: así la primera persona que la pide no espera los pronósticos."""
    r = modelo.recargar()
    _ALERTAS.clear()
    _ULTIMO.update(en=-1e9)
    if repo is not None:
        try:
            alertas(repo, modelo)
        except Exception as e:      # la base no responde: /alerts se calculará en la próxima petición
            log.warning("No se pudo volver a calcular /alerts después de recargar el modelo: %s", e)
    return EstadoModelo(**r)


def contexto(repo: Repositorio, modelo: Pronosticador, pron: Pronostico) -> ContextoExplicacion:
    """Lo verificable detrás del pronóstico del primer mes: variables (SHAP), comparación con el mismo mes
    de otros años y el error histórico del modelo en el producto."""
    c = modelo.contexto_explicacion(pron.producto, repo.historial(pron.producto), pron.pronostico[0].mes,
                                    pron.modelo, eventos_cacheados(repo))
    return ContextoExplicacion(horizonte=c["horizonte"],
                               variables=[InfluenciaVariable(**v) for v in c["variables"]],
                               cambio_base_pct=c["cambio_base_pct"],
                               comparacion=ComparacionHistorica(**c["comparacion"]),
                               confianza=ConfianzaPronostico(**c["confianza"]))
