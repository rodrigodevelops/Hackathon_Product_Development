"""Simulador de escenarios ("¿y si hay bloqueos como en 2023?") y costo de un menú.

Método (análogo histórico): para cada producto se mide cuánto se apartó su precio
de lo normal para esa época del año durante un evento pasado (y el mes siguiente),
y ese mismo desvío se aplica al pronóstico, mes a mes. "Lo normal" es la mediana
del cambio de precio en los mismos meses de los demás años, para no confundir el
efecto del evento con la temporada.

Es lo que pasaría si se repitiera lo de entonces, no una predicción de que vaya a
pasar. Si el modelo de pronóstico llega a usar los eventos como variable, este
módulo se puede cambiar por el modelo sin tocar el contrato.
"""

from __future__ import annotations

import math
import statistics
from datetime import date

from contracts.esquemas import (CostoMenu, CostoMes, Escenario, ImpactoProducto, LineaMenu,
                                ParametrosEscenario, PuntoPronostico, ResultadoEscenario,
                                SolicitudEscenario, SolicitudMenu)

from api import servicios
from api.db import Evento, Repositorio
from api.modelo import Pronosticador

PERSONALIZADO = "personalizado"
MIN_ANIOS_BASE = 3     # años con datos para estimar "lo normal"; con menos, lo normal = sin cambio


def _indice(f: date) -> int:
    return f.year * 12 + f.month - 1


def meses_afectados(evento: Evento) -> int:
    """Meses del evento más el siguiente (los precios tardan en volver)."""
    return _indice(evento.fin) - _indice(evento.inicio) + 2


def perfil_evento(historial: list[tuple[date, float]], evento: Evento) -> list[float] | None:
    """Desvío del precio frente a lo normal en cada mes afectado por el evento, medido
    desde el mes anterior (0.2 = 20 % más caro de lo normal). None si no hay precio
    del mes anterior al evento: no se puede medir."""
    serie = {_indice(f): p for f, p in historial}
    t0 = _indice(evento.inicio) - 1
    if t0 not in serie:
        return None
    perfil, previo = [], 0.0
    for k in range(1, meses_afectados(evento) + 1):
        if t0 + k not in serie:        # mes sin oferta: se mantiene el desvío anterior
            perfil.append(previo)
            continue
        observado = math.log(serie[t0 + k] / serie[t0])
        normales = [math.log(serie[a + k] / serie[a])
                    for a in range(t0 % 12, max(serie) + 1, 12)
                    if a != t0 and a in serie and a + k in serie]
        normal = statistics.median(normales) if len(normales) >= MIN_ANIOS_BASE else 0.0
        previo = round(math.exp(observado - normal) - 1, 4)
        perfil.append(previo)
    return perfil


def _mes(f: date) -> str:
    return f.strftime("%Y-%m")


_MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
          "septiembre", "octubre", "noviembre", "diciembre"]


def _mes_largo(mes: str) -> str:
    """'2026-08' -> 'agosto de 2026'."""
    a, m = mes.split("-")
    return f"{_MESES[int(m) - 1]} de {a}"


def describir(repo: Repositorio, p: ParametrosEscenario) -> tuple[Escenario, Evento | None]:
    if p.escenario == PERSONALIZADO:
        signo = "más caros" if p.ajuste >= 0 else "más baratos"
        return Escenario(id=PERSONALIZADO, nombre=f"Precios {abs(p.ajuste) * 100:.0f} % {signo}",
                         tipo=PERSONALIZADO, meses_afectados=p.duracion,
                         descripcion=f"Ajuste fijo durante {p.duracion} "
                                     f"{'mes' if p.duracion == 1 else 'meses'}"), None
    evento = next((e for e in repo.eventos() if e.id == p.escenario), None)
    if evento is None:
        raise servicios.NoEncontrado(f"No existe el escenario '{p.escenario}'. Consulta la lista en /scenarios")
    return Escenario(id=evento.id, nombre=evento.nombre, tipo=evento.tipo,
                     descripcion=evento.descripcion, inicio=_mes(evento.inicio),
                     fin=_mes(evento.fin), meses_afectados=meses_afectados(evento)), evento


def listar(repo: Repositorio) -> list[Escenario]:
    return [Escenario(id=e.id, nombre=e.nombre, tipo=e.tipo, descripcion=e.descripcion,
                      inicio=_mes(e.inicio), fin=_mes(e.fin), meses_afectados=meses_afectados(e))
            for e in repo.eventos()]


def _impacto(perfil: list[float] | None, desde: int, meses: int) -> list[float]:
    """Impacto por mes del horizonte: el perfil empieza en el mes `desde` (1 = el primero)."""
    perfil = perfil or []
    return [perfil[j - desde + 1] if 0 <= j - desde + 1 < len(perfil) else 0.0
            for j in range(meses)]


def _aplicar(puntos: list[PuntoPronostico], impacto: list[float]) -> list[PuntoPronostico]:
    return [PuntoPronostico(mes=p.mes, precio=round(p.precio * (1 + i), 2),
                            lim_inf=round(p.lim_inf * (1 + i), 2),
                            lim_sup=round(p.lim_sup * (1 + i), 2))
            for p, i in zip(puntos, impacto)]


def _perfil(repo: Repositorio, producto_id: str, p: ParametrosEscenario,
            evento: Evento | None) -> list[float] | None:
    if evento is None:
        return [p.ajuste] * p.duracion
    return perfil_evento(repo.historial(producto_id), evento)


def _impactar(repo: Repositorio, modelo: Pronosticador, producto_id: str, meses: int,
              p: ParametrosEscenario, evento: Evento | None) -> ImpactoProducto:
    info = repo.producto(producto_id)
    pron = servicios.pronostico(repo, modelo, producto_id, meses)
    perfil = _perfil(repo, producto_id, p, evento)
    impacto = _impacto(perfil, p.desde, meses)
    mayor = max(range(meses), key=lambda j: abs(impacto[j]))
    return ImpactoProducto(
        producto=producto_id, nombre=info.nombre, unidad=info.unidad, modelo=pron.modelo,
        con_datos=perfil is not None, impacto=impacto, base=pron.pronostico,
        escenario=_aplicar(pron.pronostico, impacto),
        mes_mayor_impacto=pron.pronostico[mayor].mes if impacto[mayor] else None,
        cambio_maximo=impacto[mayor])


def _metodo(escenario: Escenario, desde_mes: str) -> str:
    if escenario.id == PERSONALIZADO:
        return (f"Se aplica el mismo ajuste a todos los precios pronosticados durante "
                f"{escenario.meses_afectados} {'mes' if escenario.meses_afectados == 1 else 'meses'} "
                f"desde {desde_mes}.")
    return (f"Para cada producto se midió cuánto se apartó su precio de lo normal para esa época "
            f"del año durante «{escenario.nombre}» y el mes siguiente, y ese mismo desvío se aplica "
            f"al pronóstico desde {desde_mes}. Muestra qué pasaría si se repitiera lo de entonces; "
            "no es una predicción de que vaya a pasar.")


def simular(repo: Repositorio, modelo: Pronosticador, s: SolicitudEscenario) -> ResultadoEscenario:
    escenario, evento = describir(repo, s)
    ids = s.productos or [p.id for p in repo.productos_activos()]
    productos = [_impactar(repo, modelo, i, s.meses, s, evento) for i in dict.fromkeys(ids)]
    desde_mes = _mes_largo(productos[0].base[s.desde - 1].mes) if productos else ""
    return ResultadoEscenario(escenario=escenario, metodo=_metodo(escenario, desde_mes),
                              productos=productos)


def costo_menu(repo: Repositorio, modelo: Pronosticador, s: SolicitudMenu) -> CostoMenu:
    """Costo del menú hoy y en cada mes pronosticado, con o sin escenario. El rango
    total suma los extremos: es el costo si todo sale al mínimo (o al máximo) a la vez."""
    escenario, evento = describir(repo, s) if s.escenario else (None, None)
    lineas, ultimos = [], []
    for item in s.items:
        pron = servicios.pronostico(repo, modelo, item.producto, s.meses)
        puntos = pron.pronostico
        if escenario:
            puntos = _aplicar(puntos, _impacto(_perfil(repo, item.producto, s, evento), s.desde, s.meses))
        info = repo.producto(item.producto)
        q = item.cantidad
        lineas.append(LineaMenu(
            producto=item.producto, nombre=info.nombre, unidad=info.unidad, cantidad=q,
            precio_actual=pron.ultimo_precio, costo_actual=round(q * pron.ultimo_precio, 2),
            costos=[CostoMes(mes=p.mes, costo=round(q * p.precio, 2), lim_inf=round(q * p.lim_inf, 2),
                             lim_sup=round(q * p.lim_sup, 2)) for p in puntos]))
        ultimos.append(pron.ultimo_dato_real)
    # Solo los meses que tienen todos los productos (si alguno tiene datos más viejos).
    comunes = sorted(set.intersection(*({c.mes for c in l.costos} for l in lineas)))
    meses = [CostoMes(mes=m,
                      **{campo: round(sum(c.model_dump()[campo] for l in lineas for c in l.costos
                                          if c.mes == m), 2)
                         for campo in ("costo", "lim_inf", "lim_sup")})
             for m in comunes]
    return CostoMenu(ultimo_dato_real=max(ultimos),
                     costo_actual=round(sum(l.costo_actual for l in lineas), 2),
                     meses=meses, lineas=lineas, escenario=escenario)
