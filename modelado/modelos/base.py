"""Interfaz común de los modelos y piezas que comparten.

Cada modelo es una clase con:
    nombre                               texto corto, se usa en archivos y en MLflow
    entrenar(datos)                      datos: filas del dataset hasta el mes de origen (nunca posteriores)
    pronosticar(datos, horizonte)        DataFrame con COLUMNAS_SALIDA para el mes origen + horizonte

Opcionales: `semilla` (el backtesting la fija antes de cada entrenamiento), `parametros()` (dict que se
guarda con los resultados) y `diagnostico()` (tablas que se guardan junto a los resultados, por ejemplo
órdenes elegidos o fallos).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

NIVEL_INTERVALO = 0.80
VENTANA_INTERVALO = 120           # meses de historia para estimar los intervalos empíricos
COLUMNAS_SALIDA = ["producto_id", "fecha", "precio", "lim_inf", "lim_sup"]


class Modelo(Protocol):
    nombre: str

    def entrenar(self, datos: pd.DataFrame) -> None:
        """Ajusta el modelo con `datos`: todas las filas del dataset hasta el mes de origen."""

    def pronosticar(self, datos: pd.DataFrame, horizonte: int) -> pd.DataFrame:
        """Pronóstico para el mes origen + `horizonte` de cada producto.

        Devuelve producto_id, fecha (mes pronosticado), precio (esperado), lim_inf y lim_sup del intervalo
        al 80 %, en quetzales. `datos` son las mismas filas hasta el mes de origen.
        """


def origen(datos: pd.DataFrame) -> pd.Timestamp:
    return datos["fecha"].max()


def mes_objetivo(datos: pd.DataFrame, horizonte: int) -> pd.Timestamp:
    return origen(datos) + pd.DateOffset(months=horizonte)


def salida(productos, fecha, precio, lim_inf, lim_sup) -> pd.DataFrame:
    """La tabla que devuelve pronosticar(), con las columnas y el orden de siempre."""
    return pd.DataFrame({"producto_id": list(productos), "fecha": fecha, "precio": np.asarray(precio, float),
                         "lim_inf": np.asarray(lim_inf, float), "lim_sup": np.asarray(lim_sup, float)})


def serie_log(datos: pd.DataFrame, producto_id: str) -> pd.Series:
    """Log del precio de un producto, mes a mes hasta el origen; vacío donde el precio no se conoce."""
    g = datos[datos["producto_id"] == producto_id].set_index("fecha")["precio"].sort_index()
    meses = pd.date_range(g.index.min(), origen(datos), freq="MS")
    return np.log(g.reindex(meses))


def ultimo_conocido(datos: pd.DataFrame) -> pd.DataFrame:
    """Último precio conocido de cada producto y su mes."""
    d = datos.dropna(subset=["precio"]).sort_values("fecha")
    return d.groupby("producto_id").tail(1).set_index("producto_id")[["fecha", "precio"]]


def cuantiles_cambio(datos: pd.DataFrame, pasos: int, ventana: int = VENTANA_INTERVALO,
                     nivel: float = NIVEL_INTERVALO) -> pd.DataFrame:
    """Cuantiles del cambio logarítmico a `pasos` meses de cada producto en los últimos `ventana` meses."""
    q_inf, q_sup = (1 - nivel) / 2, 1 - (1 - nivel) / 2
    filas = {}
    for pid, g in datos.groupby("producto_id"):
        lp = np.log(g.set_index("fecha")["precio"].asfreq("MS"))
        cambio = (lp - lp.shift(pasos)).dropna().tail(ventana)
        if len(cambio) < 12:
            cambio = (lp - lp.shift(pasos)).dropna()
        filas[pid] = {"q_inf": cambio.quantile(q_inf), "q_sup": cambio.quantile(q_sup)}
    return pd.DataFrame.from_dict(filas, orient="index")
