"""El contexto verificable de cada pronóstico, para que el LLM lo explique con números reales.

Tres partes:
    variables     las que más movieron el pronóstico de LightGBM, con su importancia SHAP (TreeSHAP de LightGBM,
                  pred_contrib) agrupada en nombres que se entienden ("estacionalidad: +6 %"). La calcula el
                  modelo registrado (modelado/servir.py), con los grupos y descripciones de este módulo.
    comparación   el precio del mismo mes del año pasado y el promedio de ese mes en los últimos 3 años.
    confianza     el error promedio (MAPE) del modelo en ese producto y horizonte, en el backtesting.

Este módulo solo importa la biblioteca estándar: la API y el modelo registrado lo usan.
"""

from __future__ import annotations

import math
from datetime import date

# Cómo se nombran las variables de LightGBM al explicarlas. El orden es el de la ablación.
GRUPOS_LEGIBLES = {
    "tendencia reciente": ["cambio_1", "cambio_2", "cambio_3"],
    "cambio de los últimos 6 y 12 meses": ["cambio_6", "cambio_12"],
    "producto": ["producto_id"],
    "distancia al promedio reciente": ["dist_media_3", "dist_media_12"],
    "volatilidad del último año": ["volatilidad_12"],
    "estacionalidad": ["cambio_estacional"],
    "mes del año": ["mes_objetivo", "lluvia_objetivo"],
    "lluvia": ["lluvia_anom_lag_1", "lluvia_anom_lag_2", "lluvia_anom_lag_3"],
    "eventos": ["evento_clima", "evento_social", "evento_sanitario", "evento_economico"],
}
DESCRIPCIONES = {
    "tendencia reciente": "cómo cambió el precio en los últimos 1 a 3 meses",
    "cambio de los últimos 6 y 12 meses": "cuánto cambió el precio contra hace 6 y 12 meses",
    "producto": "el comportamiento propio de este producto",
    "distancia al promedio reciente": "qué tan lejos está el precio de su promedio de 3 y 12 meses",
    "volatilidad del último año": "cuánto ha variado el precio en el último año",
    "estacionalidad": "lo que pasó con el precio en esta misma época el año pasado",
    "mes del año": "el mes que se pronostica y si es época de lluvia",
    "lluvia": "la lluvia de los últimos 3 meses en la región productora",
    "eventos": "eventos como bloqueos o tormentas",
}
GRUPO_DE = {v: g for g, vs in GRUPOS_LEGIBLES.items() for v in vs}
TOP_VARIABLES = 4
ANIOS_PROMEDIO = 3


def efecto_pct(contribucion_log: float) -> float:
    """Una contribución al cambio logarítmico, como % del precio (0.058 → +6.0 %)."""
    return round((math.exp(contribucion_log) - 1) * 100, 1)


def agrupar(contribuciones: dict[str, float], top: int = TOP_VARIABLES) -> list[dict]:
    """contribuciones: variable → contribución SHAP (en log). Devuelve los `top` grupos de mayor efecto,
    con variable, descripcion y efecto_pct, de mayor a menor efecto absoluto."""
    grupos: dict[str, float] = {}
    for v, c in contribuciones.items():
        g = GRUPO_DE.get(v, v)
        grupos[g] = grupos.get(g, 0.0) + c
    orden = sorted(grupos.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top]
    return [{"variable": g, "descripcion": DESCRIPCIONES.get(g, g), "efecto_pct": efecto_pct(c)}
            for g, c in orden if efecto_pct(c) != 0]


def _sumar_meses(f: date, n: int) -> date:
    m = f.month - 1 + n
    return date(f.year + m // 12, m % 12 + 1, 1)


def comparacion_historica(historial: list[tuple[date, float]], mes: str, anios: int = ANIOS_PROMEDIO) -> dict:
    """Precio del mismo mes del año pasado y promedio de ese mes en los últimos `anios` años con dato.
    mes: el mes pronosticado (AAAA-MM). Los valores son None si no hay precios de esos meses."""
    objetivo = date(int(mes[:4]), int(mes[5:]), 1)
    precios = {f.replace(day=1): p for f, p in historial}
    anterior = _sumar_meses(objetivo, -12)
    mismos = [(f.year, p) for f, p in precios.items() if f.month == objetivo.month and f < objetivo]
    ultimos = sorted(mismos)[-anios:]
    return {"mes": mes,
            "mes_anio_pasado": anterior.strftime("%Y-%m"),
            "precio_mismo_mes_anio_pasado": round(precios[anterior], 2) if anterior in precios else None,
            "promedio_mismo_mes_3_anios": round(sum(p for _, p in ultimos) / len(ultimos), 2) if ultimos else None,
            "anios_promedio": [a for a, _ in ultimos]}


def confianza(error_pct: float | None, error_ingenuo_pct: float | None, horizonte: int,
              baja: bool = False) -> dict:
    """Nivel y texto de la confianza en un producto, con el error del backtesting (MAPE, %).
    baja=True cuando el modelo no le gana al ingenuo en ese producto (la API usa el ingenuo)."""
    if error_pct is None:
        return {"nivel": "baja", "horizonte": horizonte, "error_promedio_pct": None,
                "error_ingenuo_pct": error_ingenuo_pct, "texto": "No hay error histórico para este producto."}
    nivel = "baja" if baja or error_pct > 25 else ("media" if error_pct > 10 else "alta")
    meses = "1 mes" if horizonte == 1 else f"{horizonte} meses"
    cifra = f"{error_pct:.0f}" if error_pct >= 10 else f"{error_pct:.1f}"
    texto = (f"En este producto, a {meses}, el pronóstico se equivocó en promedio {cifra} % "
             "en los últimos 3 años (backtesting).")
    if baja:
        texto += " El modelo entrenado no le gana a repetir el último precio, por eso se usa el modelo simple."
    return {"nivel": nivel, "horizonte": horizonte, "error_promedio_pct": round(error_pct, 1),
            "error_ingenuo_pct": None if error_ingenuo_pct is None else round(error_ingenuo_pct, 1),
            "texto": texto}
