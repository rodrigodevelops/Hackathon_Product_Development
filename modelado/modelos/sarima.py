"""SARIMA por producto sobre el log del precio, con estacionalidad de 12 meses.

- Los órdenes se buscan UNA vez por producto con pmdarima.auto_arima (p, q ≤ 2; P, Q ≤ 1; d, D ≤ 1), en
  el primer entrenamiento (el entrenamiento inicial del backtesting). En los orígenes siguientes solo se
  reajustan los parámetros con statsmodels, que es mucho más rápido, partiendo de los del origen anterior.
- Sin diferencias (d = D = 0) el modelo lleva constante, como en auto_arima; con diferencias no lleva deriva.
- Intervalo al 80 %: el del propio modelo, en log, pasado a quetzales con exp. El pronóstico es exp de la
  media en log: la mediana del precio.
- Si un producto falla (la búsqueda, el ajuste no converge o el pronóstico no es razonable), el fallo se
  registra y para ese producto y origen se usa el ingenuo estacional.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from modelado.modelos.base import NIVEL_INTERVALO, mes_objetivo, origen, salida, serie_log
from modelado.modelos.ingenuo_estacional import IngenuoEstacional

PASOS = 12                    # se pronostican 12 meses en cada origen; pronosticar() toma el que pide
MAX_CAMBIO = np.log(5)        # un pronóstico 5 veces mayor o menor que el último precio se toma como fallo


class Sarima:
    nombre = "sarima"

    def __init__(self, max_p: int = 2, max_q: int = 2, max_P: int = 1, max_Q: int = 1):
        self.limites = {"max_p": max_p, "max_q": max_q, "max_P": max_P, "max_Q": max_Q, "max_d": 1, "max_D": 1}
        self.ordenes: dict[str, dict] = {}       # producto -> órdenes (o None si la búsqueda falló)
        self.fallos: list[dict] = []
        self._previos: dict[str, np.ndarray] = {}   # parámetros del último ajuste, para arrancar el siguiente
        self.respaldo = IngenuoEstacional()
        self.semilla = None

    # -- búsqueda y ajuste --------------------------------------------------------------------------

    def _buscar_ordenes(self, y: pd.Series) -> dict:
        import pmdarima as pm

        y = y.interpolate(limit_area="inside").dropna()     # auto_arima no acepta meses vacíos
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = pm.auto_arima(y.to_numpy(), seasonal=True, m=12, stepwise=True, information_criterion="aic",
                              suppress_warnings=True, error_action="ignore", **self.limites)
        return {"order": tuple(m.order), "seasonal_order": tuple(m.seasonal_order)}

    def _ajustar(self, pid: str, y: pd.Series, ordenes: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        sin_diferencias = ordenes["order"][1] == 0 and ordenes["seasonal_order"][1] == 0
        modelo = SARIMAX(y.to_numpy(), trend="c" if sin_diferencias else "n", **ordenes)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # los meses vacíos los maneja el filtro de Kalman
            r = modelo.fit(disp=False, maxiter=200, start_params=self._previos.get(pid))
            if not r.mle_retvals.get("converged", True) and pid in self._previos:
                r = modelo.fit(disp=False, maxiter=200)             # segundo intento, sin arranque
        if not r.mle_retvals.get("converged", True):
            raise RuntimeError("el ajuste no convergió")
        self._previos[pid] = r.params
        f = r.get_forecast(PASOS)
        media, ic = np.asarray(f.predicted_mean), np.asarray(f.conf_int(alpha=1 - NIVEL_INTERVALO))
        ultimo = y.dropna().iloc[-1]
        if not (np.isfinite(media).all() and np.isfinite(ic).all()):
            raise RuntimeError("pronóstico no finito")
        if np.abs(media - ultimo).max() > MAX_CAMBIO:
            raise RuntimeError("pronóstico fuera de rango (más de 5 veces el último precio)")
        return np.exp(media), np.exp(ic[:, 0]), np.exp(ic[:, 1])

    def _fallo(self, pid: str, etapa: str, error: Exception) -> None:
        self.fallos.append({"producto_id": pid, "origen": self._origen, "etapa": etapa, "motivo": str(error)[:200]})

    # -- interfaz ------------------------------------------------------------------------------------

    def entrenar(self, datos: pd.DataFrame) -> None:
        self._origen = origen(datos)
        self.respaldo.entrenar(datos)
        self._pron: dict[str, tuple] = {}
        for pid in sorted(datos["producto_id"].unique()):
            y = serie_log(datos, pid)
            if pid not in self.ordenes:
                try:
                    self.ordenes[pid] = {**self._buscar_ordenes(y), "buscado_en": self._origen, "meses": y.notna().sum()}
                except Exception as e:  # noqa: BLE001 - cualquier error de la búsqueda deja al producto con respaldo
                    self.ordenes[pid] = None
                    self._fallo(pid, "búsqueda de órdenes", e)
            ordenes = self.ordenes[pid]
            if ordenes is None:
                continue
            try:
                self._pron[pid] = self._ajustar(pid, y, {k: ordenes[k] for k in ("order", "seasonal_order")})
            except Exception as e:  # noqa: BLE001
                self._fallo(pid, "ajuste", e)

    def pronosticar(self, datos: pd.DataFrame, horizonte: int) -> pd.DataFrame:
        respaldo = self.respaldo.pronosticar(datos, horizonte).set_index("producto_id")
        filas = []
        for pid in respaldo.index:
            if pid in self._pron:
                media, inf, sup = (v[horizonte - 1] for v in self._pron[pid])
            else:
                media, inf, sup = respaldo.loc[pid, ["precio", "lim_inf", "lim_sup"]]
            filas.append((pid, media, inf, sup))
        pid, media, inf, sup = zip(*filas)
        return salida(pid, mes_objetivo(datos, horizonte), media, inf, sup)

    # -- para guardar con los resultados -------------------------------------------------------------

    def variables_usadas(self) -> list[str]:
        return ["log_precio"]

    def parametros(self) -> dict:
        return {"limites": self.limites, "respaldo": self.respaldo.nombre}

    def diagnostico(self) -> dict[str, pd.DataFrame]:
        ordenes = pd.DataFrame([{"producto_id": pid, **(o or {"order": None})} for pid, o in self.ordenes.items()])
        fallos = pd.DataFrame(self.fallos, columns=["producto_id", "origen", "etapa", "motivo"])
        return {"ordenes": ordenes, "fallos": fallos}
