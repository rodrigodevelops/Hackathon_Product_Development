"""Prophet por producto sobre el log del precio, con estacionalidad anual (sin semanal ni diaria).

Dos versiones:
- ProphetProducto()                   solo historia y estacionalidad ("prophet").
- ProphetProducto(con_eventos=True)   además, las variables de eventos como regresores ("prophet_eventos").

changepoint_prior_scale: se elige por producto entre 0.01, 0.05 y 0.1 UNA vez, en el primer entrenamiento
(el entrenamiento inicial del backtesting), con un mini backtesting sobre sus últimos 12 meses: 6 orígenes,
horizontes 1 a 3, MAPE en quetzales. Así se elige sin mirar el periodo de prueba.

Eventos a futuro: valen 0. En el backtesting no se sabe si el mes siguiente habrá un evento (en el
simulador sí se encienden). Lo que gana el modelo es no confundir los picos de eventos pasados con
tendencia o estacionalidad.

Intervalo al 80 %: interval_width=0.8 del propio Prophet, pasado a quetzales con exp.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from modelado.modelos.base import NIVEL_INTERVALO, mes_objetivo, origen, salida

ESCALAS = (0.01, 0.05, 0.1)
EVENTOS = ["evento_clima", "evento_social", "evento_sanitario", "evento_economico"]
PASOS = 3
MESES_AJUSTE = 12          # el mini backtesting para elegir la escala usa los últimos 12 meses
CADA = 2                   # un origen cada 2 meses: 6 orígenes



def _silenciar() -> None:
    """Prophet y cmdstanpy configuran sus mensajes al importarse: se silencian después."""
    for nombre in ("cmdstanpy", "prophet", "prophet.models"):
        logging.getLogger(nombre).setLevel(logging.ERROR)


class ProphetProducto:
    def __init__(self, con_eventos: bool = False, escalas: tuple[float, ...] = ESCALAS):
        self.con_eventos = con_eventos
        self.nombre = "prophet_eventos" if con_eventos else "prophet"
        self.escalas = escalas
        self.escala: dict[str, float] = {}     # producto -> changepoint_prior_scale elegido
        self.ajuste: list[dict] = []           # MAPE de cada escala en el mini backtesting
        self.semilla = None

    # -- piezas ----------------------------------------------------------------------------------------

    def _historia(self, datos: pd.DataFrame, pid: str) -> pd.DataFrame:
        g = datos[datos["producto_id"] == pid].sort_values("fecha")
        h = pd.DataFrame({"ds": g["fecha"].to_numpy(), "y": np.log(g["precio"]).to_numpy(),
                          "real": (~(g["imputado"] | g["corregido"])).to_numpy()})
        if self.con_eventos:
            for e in EVENTOS:
                h[e] = g[e].to_numpy()
        return h.dropna(subset=["y"])

    def _ajustar(self, hist: pd.DataFrame, escala: float, hasta: pd.Timestamp, pasos: int) -> pd.DataFrame:
        """Ajusta con `hist` y pronostica los `pasos` meses después de `hasta`, en log."""
        from prophet import Prophet

        _silenciar()
        m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
                    changepoint_prior_scale=escala, interval_width=NIVEL_INTERVALO)
        # Solo los eventos que ocurrieron en la historia: un regresor siempre en 0 no se puede estimar.
        regresores = [e for e in EVENTOS if e in hist and hist[e].nunique() > 1]
        for e in regresores:
            m.add_regressor(e, standardize=False)
        m.fit(hist[["ds", "y", *regresores]], seed=self.semilla or 0)
        futuro = pd.DataFrame({"ds": pd.date_range(hasta + pd.DateOffset(months=1), periods=pasos, freq="MS")})
        for e in regresores:
            futuro[e] = 0
        return m.predict(futuro)[["ds", "yhat", "yhat_lower", "yhat_upper"]]

    def _elegir_escala(self, hist: pd.DataFrame, pid: str, hasta: pd.Timestamp) -> float:
        reales = hist[hist["real"]].set_index("ds")["y"]
        origenes = pd.date_range(hasta - pd.DateOffset(months=MESES_AJUSTE + PASOS - 1),
                                 hasta - pd.DateOffset(months=PASOS), freq=f"{CADA}MS")
        mejor, mejor_mape = self.escalas[0], np.inf
        for escala in self.escalas:
            errores = []
            for o in origenes:
                p = self._ajustar(hist[hist["ds"] <= o], escala, o, PASOS).set_index("ds")
                comun = p.index.intersection(reales.index)
                errores += list(np.abs(np.exp(p.loc[comun, "yhat"]) / np.exp(reales.loc[comun]) - 1) * 100)
            mape = float(np.mean(errores)) if errores else np.inf
            self.ajuste.append({"producto_id": pid, "changepoint_prior_scale": escala, "mape": mape,
                                "origenes": len(origenes)})
            if mape < mejor_mape:
                mejor, mejor_mape = escala, mape
        return mejor

    # -- interfaz ------------------------------------------------------------------------------------

    def entrenar(self, datos: pd.DataFrame) -> None:
        o = origen(datos)
        self._pron = {}
        for pid in sorted(datos["producto_id"].unique()):
            hist = self._historia(datos, pid)
            if pid not in self.escala:
                self.escala[pid] = self._elegir_escala(hist, pid, o)
            self._pron[pid] = self._ajustar(hist, self.escala[pid], o, PASOS).set_index("ds")

    def pronosticar(self, datos: pd.DataFrame, horizonte: int) -> pd.DataFrame:
        if horizonte > PASOS:
            raise ValueError(f"{self.nombre} pronostica hasta {PASOS} meses")
        mes = mes_objetivo(datos, horizonte)
        pids = sorted(self._pron)
        f = pd.DataFrame([self._pron[pid].loc[mes] for pid in pids])
        return salida(pids, mes, np.exp(f["yhat"]), np.exp(f["yhat_lower"]), np.exp(f["yhat_upper"]))

    # -- para guardar con los resultados -------------------------------------------------------------

    def variables_usadas(self) -> list[str]:
        return ["log_precio", *(EVENTOS if self.con_eventos else [])]

    def parametros(self) -> dict:
        return {"con_eventos": self.con_eventos, "escalas": list(self.escalas), "yearly_seasonality": True,
                "interval_width": NIVEL_INTERVALO}

    def diagnostico(self) -> dict[str, pd.DataFrame]:
        elegida = pd.DataFrame(sorted(self.escala.items()), columns=["producto_id", "changepoint_prior_scale"])
        return {"escala_elegida": elegida, "ajuste_escala": pd.DataFrame(self.ajuste)}
