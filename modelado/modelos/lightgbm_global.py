"""LightGBM global: un solo modelo para todos los productos, con el producto como variable categórica.

- Objetivo: el cambio logarítmico respecto al último precio conocido, log(precio t+h) − log(precio t). Así
  aprende patrones de cambio que sirven para todos los productos, sin importar la unidad ni el nivel.
- Estrategia directa: un modelo por horizonte (1, 2 y 3 meses), más dos de regresión por cuantiles (10 % y
  90 %) por horizonte para el intervalo al 80 %.
- Variables (todas con lo que se sabe en el mes t):
    base       producto, cambios contra 1, 2, 3, 6 y 12 meses antes, distancia a la media de 3 y 12 meses,
               volatilidad de 12 meses, el cambio que da el ingenuo estacional, y el mes y la época de
               lluvia del mes pronosticado
    externas   + anomalía de lluvia de la región (rezagos 1 a 3)
    eventos    + externas + eventos del mes t
- Calibración del intervalo (regresión por cuantiles conformal): los cuantiles ajustados sobre los mismos
  datos con que se entrenan salen angostos. UNA vez, en el primer entrenamiento, se entrenan con todo menos
  los últimos 24 meses y se mide en esos meses cuánto hay que ensanchar el intervalo para que cubra el 80 %.
  Ese ajuste, por horizonte, se suma en todos los orígenes. No mira el periodo de prueba.
- Hiperparámetros conservadores (pocos datos): num_leaves 15, min_data_in_leaf 20, learning_rate 0.05,
  400 iteraciones, con submuestreo de filas y columnas. El modelo central usa error absoluto (mediana).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from modelado.modelos.base import mes_objetivo, origen, salida

REZAGOS = [1, 2, 3, 6, 12]
LLUVIA = ["lluvia_anom_lag_1", "lluvia_anom_lag_2", "lluvia_anom_lag_3"]
EVENTOS = ["evento_clima", "evento_social", "evento_sanitario", "evento_economico"]
VARIABLES = ("base", "externas", "eventos")
# Grupos de variables, en el orden en que se agregan en la ablación (modelado/variables.py). "rezagos" va
# siempre. Las columnas conservan el orden de siempre, así que "base" da exactamente el mismo modelo.
GRUPOS = {
    "rezagos":     [f"cambio_{k}" for k in REZAGOS],
    "producto":    ["producto_id"],
    "medias":      ["dist_media_3", "dist_media_12"],
    "volatilidad": ["volatilidad_12"],
    "estacional":  ["cambio_estacional"],
    "calendario":  ["mes_objetivo", "lluvia_objetivo"],
    "lluvia":      LLUVIA,
    "eventos":     EVENTOS,
}
GRUPOS_BASE = ("rezagos", "producto", "medias", "volatilidad", "estacional", "calendario")
GRUPOS_POR_VARIABLES = {"base": GRUPOS_BASE, "externas": (*GRUPOS_BASE, "lluvia"),
                        "eventos": (*GRUPOS_BASE, "lluvia", "eventos")}
CUANTILES = {"lim_inf": 0.10, "lim_sup": 0.90}
PARAMETROS = {"num_leaves": 15, "min_child_samples": 20, "learning_rate": 0.05, "n_estimators": 400,
              "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0,
              "n_jobs": 1, "deterministic": True, "force_col_wise": True, "verbose": -1}
MESES_CALIBRACION = 24
NIVEL = 0.80


class LightGBMGlobal:
    def __init__(self, variables: str = "base", horizontes: tuple[int, ...] = (1, 2, 3), parametros=None,
                 usar_producto: bool = True, recalibrar: bool = False, nombre: str | None = None,
                 nivel_calibracion: float = NIVEL, grupos: tuple[str, ...] | None = None):
        """usar_producto: el producto como variable categórica. recalibrar: recalcular el ajuste del intervalo
        en cada origen con sus últimos 24 meses (se adapta a la volatilidad reciente) en vez de una sola vez.
        grupos: los grupos de GRUPOS que usa el modelo; si se dan, mandan sobre `variables`."""
        if variables not in VARIABLES:
            raise ValueError(f"variables debe ser una de {VARIABLES}")
        grupos = tuple(GRUPOS_POR_VARIABLES[variables] if grupos is None else grupos)
        if not usar_producto:
            grupos = tuple(g for g in grupos if g != "producto")
        desconocidos = set(grupos) - set(GRUPOS)
        if desconocidos or "rezagos" not in grupos:
            raise ValueError(f"grupos debe incluir 'rezagos' y solo usar {list(GRUPOS)}")
        self.grupos = tuple(g for g in GRUPOS if g in grupos)
        self.variables = variables
        self.nombre = nombre or ("lightgbm" if variables == "base" else f"lightgbm_{variables}")
        self.usar_producto = "producto" in self.grupos
        self.recalibrar = recalibrar
        # Cobertura objetivo de la calibración: más de 0.80 ensancha el intervalo cuando la historia
        # reciente es más volátil que la que se usó para calibrar.
        self.nivel_calibracion = nivel_calibracion
        self.horizontes = tuple(horizontes)
        self.params = {**PARAMETROS, **(parametros or {})}
        self.semilla = None
        self.calibracion: dict[int, float] | None = None    # cuánto ensanchar el intervalo (log) por horizonte

    # -- variables -----------------------------------------------------------------------------------

    def tabla(self, datos: pd.DataFrame) -> pd.DataFrame:
        """Una fila por producto y mes con las variables que se conocen al cierre de ese mes."""
        d = datos.sort_values(["producto_id", "fecha"]).reset_index(drop=True)
        g = d.groupby("producto_id", sort=False)
        log_real = np.log(d["precio"]).where(~(d["imputado"] | d["corregido"]))
        nivel = np.log(d["precio"]).groupby(d["producto_id"]).ffill()     # último precio conocido
        t = pd.DataFrame({"producto_id": d["producto_id"], "fecha": d["fecha"], "nivel": nivel,
                          "log_real": log_real})
        gn = nivel.groupby(d["producto_id"])
        for k in REZAGOS:
            t[f"cambio_{k}"] = nivel - gn.shift(k)
        t["dist_media_3"] = gn.transform(lambda s: s.rolling(3).mean()) - nivel
        t["dist_media_12"] = gn.transform(lambda s: s.rolling(12).mean()) - nivel
        t["volatilidad_12"] = gn.transform(lambda s: s.diff().rolling(12).std())
        t["_n"] = g.cumcount()
        if "lluvia" in self.grupos:
            t[LLUVIA] = d[LLUVIA].to_numpy()
        if "eventos" in self.grupos:
            t[EVENTOS] = d[EVENTOS].to_numpy()
        return t

    def _x(self, t: pd.DataFrame, h: int) -> pd.DataFrame:
        """Variables para el horizonte h (las que dependen del mes pronosticado)."""
        x = t.drop(columns=["fecha", "nivel", "log_real", "_n"]).copy()
        if self.usar_producto:
            x["producto_id"] = pd.Categorical(x["producto_id"], categories=self._productos)
        else:
            x = x.drop(columns="producto_id")
        mes = (t["fecha"].dt.month + h - 1) % 12 + 1
        x["mes_objetivo"] = mes
        x["lluvia_objetivo"] = mes.between(5, 10).astype(int)
        # Lo que diría el ingenuo estacional: el precio del mismo mes un año antes, contra el de hoy.
        x["cambio_estacional"] = t.groupby("producto_id")["nivel"].shift(12 - h) - t["nivel"]
        return x[[c for c in x.columns if c in self.columnas()]]

    def columnas(self) -> list[str]:
        """Las variables que entran al modelo."""
        return [c for g in self.grupos for c in GRUPOS[g]]

    def variables_usadas(self) -> list[str]:
        return self.columnas()

    # -- interfaz ------------------------------------------------------------------------------------

    def _ajustar(self, x: pd.DataFrame, y: pd.Series, cuales=("precio", "lim_inf", "lim_sup")) -> dict:
        import lightgbm as lgb

        semilla = self.semilla or 0
        m = {}
        if "precio" in cuales:
            m["precio"] = lgb.LGBMRegressor(objective="l1", random_state=semilla, **self.params).fit(x, y)
        for c, a in CUANTILES.items():
            if c in cuales:
                m[c] = lgb.LGBMRegressor(objective="quantile", alpha=a, random_state=semilla, **self.params).fit(x, y)
        return m

    def _calibrar(self, t: pd.DataFrame, datos_hasta: pd.Timestamp) -> dict[int, float]:
        corte = datos_hasta - pd.DateOffset(months=MESES_CALIBRACION)
        ajuste = {}
        for h in self.horizontes:
            objetivo = t.groupby("producto_id")["log_real"].shift(-h) - t["nivel"]
            filas = objetivo.notna() & t["cambio_1"].notna()
            mes_obj = t["fecha"] + pd.DateOffset(months=h)
            entrena = filas & (mes_obj <= corte)
            califica = filas & (t["fecha"] >= corte) & (mes_obj <= datos_hasta)
            x = self._x(t, h)
            m = self._ajustar(x[entrena], objetivo[entrena], ("lim_inf", "lim_sup"))
            y = objetivo[califica]
            inf, sup = m["lim_inf"].predict(x[califica]), m["lim_sup"].predict(x[califica])
            puntaje = np.maximum(np.minimum(inf, sup) - y, y - np.maximum(inf, sup))
            n = len(puntaje)
            ajuste[h] = float(np.quantile(puntaje, min(1.0, np.ceil((n + 1) * self.nivel_calibracion) / n)))
        return ajuste

    def entrenar(self, datos: pd.DataFrame) -> None:
        self._productos = sorted(datos["producto_id"].unique())
        t = self.tabla(datos)
        if self.calibracion is None or self.recalibrar:
            self.calibracion = self._calibrar(t, origen(datos))
        self.modelos: dict[int, dict] = {}
        for h in self.horizontes:
            objetivo = t.groupby("producto_id")["log_real"].shift(-h) - t["nivel"]
            filas = objetivo.notna() & t["cambio_1"].notna()          # solo meses con precio real a t+h
            self.modelos[h] = {**self._ajustar(self._x(t, h)[filas], objetivo[filas]), "filas": int(filas.sum())}

    def pronosticar(self, datos: pd.DataFrame, horizonte: int) -> pd.DataFrame:
        t = self.tabla(datos)
        x = self._x(t, horizonte)
        hoy = t["fecha"] == origen(datos)
        x, nivel = x[hoy], t.loc[hoy, "nivel"].to_numpy()
        m = self.modelos[horizonte]
        cambio = {c: m[c].predict(x) for c in ("precio", "lim_inf", "lim_sup")}
        ajuste = self.calibracion[horizonte]
        inf = np.minimum(cambio["lim_inf"], cambio["lim_sup"]) - ajuste   # por si los cuantiles se cruzan
        sup = np.maximum(cambio["lim_inf"], cambio["lim_sup"]) + ajuste
        # El ajuste es negativo cuando los cuantiles salen anchos; si angosta el intervalo de más, los límites
        # se cruzan: quedan los dos en el punto medio (intervalo de ancho cero, que el backtesting penaliza).
        medio = (inf + sup) / 2
        inf, sup = np.minimum(inf, medio), np.maximum(sup, medio)
        # La mediana y los cuantiles se entrenan por separado: si el precio queda fuera del intervalo (2 de
        # 2124 pronósticos en el backtesting), el límite se extiende hasta él.
        inf, sup = np.minimum(inf, cambio["precio"]), np.maximum(sup, cambio["precio"])
        return salida(t.loc[hoy, "producto_id"], mes_objetivo(datos, horizonte), np.exp(nivel + cambio["precio"]),
                      np.exp(nivel + inf), np.exp(nivel + sup))

    # -- para guardar con los resultados -------------------------------------------------------------

    def parametros(self) -> dict:
        return {"variables": self.variables, "grupos": list(self.grupos), "horizontes": list(self.horizontes),
                **self.params,
                "usar_producto": self.usar_producto, "recalibrar": self.recalibrar,
                "nivel_calibracion": self.nivel_calibracion,
                "calibracion_log": self.calibracion, "meses_calibracion": MESES_CALIBRACION}

    def diagnostico(self) -> dict[str, pd.DataFrame]:
        """Importancia (ganancia) de cada variable en el modelo central del último entrenamiento."""
        filas = []
        for h, m in self.modelos.items():
            b = m["precio"].booster_
            for v, g in zip(b.feature_name(), b.feature_importance("gain")):
                filas.append({"horizonte": h, "variable": v, "ganancia": float(g)})
        imp = pd.DataFrame(filas)
        imp["pct"] = imp["ganancia"] / imp.groupby("horizonte")["ganancia"].transform("sum") * 100
        return {"importancia": imp.sort_values(["horizonte", "pct"], ascending=[True, False])}
