"""Línea base: el precio de los próximos meses es el último conocido."""

from __future__ import annotations

import numpy as np
import pandas as pd

from modelado.modelos.base import cuantiles_cambio, mes_objetivo, origen, salida, ultimo_conocido


class Ingenuo:
    """El precio de los próximos meses es el último conocido.

    Intervalo al 80 %: cuantiles 10 % y 90 % del cambio de precio a h meses en los últimos 10 años de la
    historia de entrenamiento (sin suponer una distribución).
    """

    nombre = "ingenuo"

    def variables_usadas(self) -> list[str]:
        return ["precio"]

    def entrenar(self, datos: pd.DataFrame) -> None:
        self._datos, self._cuantiles = datos, {}

    def _q(self, pasos: int) -> pd.DataFrame:
        if pasos not in self._cuantiles:
            self._cuantiles[pasos] = cuantiles_cambio(self._datos, pasos)
        return self._cuantiles[pasos]

    def pronosticar(self, datos: pd.DataFrame, horizonte: int) -> pd.DataFrame:
        ultimo = ultimo_conocido(datos)
        # Si el último mes conocido es anterior al origen, el horizonte real es más largo.
        o = origen(datos)
        atraso = (o.year - ultimo["fecha"].dt.year) * 12 + o.month - ultimo["fecha"].dt.month
        q = pd.concat([self._q(horizonte + a).loc[[pid]] for pid, a in atraso.items()])
        out = ultimo[["precio"]].join(q)
        return salida(out.index, mes_objetivo(datos, horizonte), out["precio"],
                      out["precio"] * np.exp(out["q_inf"]), out["precio"] * np.exp(out["q_sup"]))
