"""Modelos de pronóstico, un archivo por modelo, todos con la misma interfaz (ver base.py).

ORDEN es el orden en que se corren y se comparan: de lo simple a lo complejo.
"""

from __future__ import annotations

ORDEN = ["ingenuo", "ingenuo_estacional", "sarima", "prophet", "prophet_eventos", "lightgbm",
         "lightgbm_externas", "lightgbm_eventos", "lightgbm_afinado"]
LINEAS_BASE = ["ingenuo", "ingenuo_estacional"]


def crear(nombre: str):
    """Un modelo nuevo (sin entrenar) a partir de su nombre."""
    if nombre == "ingenuo":
        from modelado.modelos.ingenuo import Ingenuo
        return Ingenuo()
    if nombre == "ingenuo_estacional":
        from modelado.modelos.ingenuo_estacional import IngenuoEstacional
        return IngenuoEstacional()
    if nombre == "sarima":
        from modelado.modelos.sarima import Sarima
        return Sarima()
    if nombre in ("prophet", "prophet_eventos"):
        from modelado.modelos.prophet_producto import ProphetProducto
        return ProphetProducto(con_eventos=nombre == "prophet_eventos")
    if nombre == "lightgbm_afinado":
        # Resultado de modelado/afinar.py: los hiperparámetros base se mantienen (ninguna combinación mejoró
        # el MAPE más de 1 %); solo la calibración del intervalo apunta a 85 % para cubrir cerca de 80 %.
        from modelado.modelos.lightgbm_global import LightGBMGlobal
        return LightGBMGlobal(nivel_calibracion=0.85, nombre="lightgbm_afinado")
    if nombre.startswith("lightgbm"):
        from modelado.modelos.lightgbm_global import LightGBMGlobal
        return LightGBMGlobal(nombre.removeprefix("lightgbm").removeprefix("_") or "base")
    raise ValueError(f"modelo desconocido: {nombre}. Opciones: {ORDEN}")
