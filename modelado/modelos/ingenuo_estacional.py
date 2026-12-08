"""Línea base: el precio de un mes es el del mismo mes del año anterior."""

from __future__ import annotations

import numpy as np
import pandas as pd

from modelado.modelos.base import cuantiles_cambio, mes_objetivo, origen, salida, ultimo_conocido


class IngenuoEstacional:
    """El precio de un mes es el del mismo mes del año anterior.

    Intervalo al 80 %: cuantiles del cambio a 12 meses en los últimos 10 años de entrenamiento.
    """

    nombre = "ingenuo_estacional"

    def variables_usadas(self) -> list[str]:
        return ["precio"]

    def entrenar(self, datos: pd.DataFrame) -> None:
        self._cuantiles = cuantiles_cambio(datos, 12)

    def pronosticar(self, datos: pd.DataFrame, horizonte: int) -> pd.DataFrame:
        mes = origen(datos) + pd.DateOffset(months=horizonte - 12)
        productos = datos["producto_id"].unique()
        base = (datos[datos["fecha"] == mes].set_index("producto_id")["precio"].reindex(productos)
                .rename_axis("producto_id").to_frame())
        # Si ese mes no tiene precio conocido, se usa el último conocido hasta ese mes.
        faltan = base["precio"].isna()
        if faltan.any():
            respaldo = ultimo_conocido(datos[datos["fecha"] <= mes])["precio"]
            base.loc[faltan, "precio"] = respaldo.reindex(base.index[faltan]).to_numpy()
        out = base.join(self._cuantiles)
        return salida(out.index, mes_objetivo(datos, horizonte), out["precio"],
                      out["precio"] * np.exp(out["q_inf"]), out["precio"] * np.exp(out["q_sup"]))
