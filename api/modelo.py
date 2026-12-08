"""Pronóstico: el modelo champion de MLflow, o el ingenuo mientras no exista.

Contrato 3 (con modelado): el modelo se registra como `precio_alerta` con el
alias `champion` y es un pyfunc.
  - Entrada de predict(): DataFrame con `producto_id` y `horizonte` (1, 2, 3...).
  - Salida: DataFrame con `producto_id`, `fecha` (día 1 del mes), `precio`,
    `lim_inf` y `lim_sup`.
Si el champion no cubre un producto (por ejemplo porque no le gana al ingenuo),
o falla, la API usa el ingenuo para ese producto y lo indica en `modelo`.
"""

from __future__ import annotations

import logging
import math
import os
import statistics
import threading
import time
from dataclasses import dataclass
from datetime import date

import pandas as pd

log = logging.getLogger(__name__)

# Por defecto el cliente de MLflow reintenta varios minutos si el servidor no
# responde, y cada pronóstico quedaría colgado. Mejor fallar rápido y usar el ingenuo.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")

NOMBRE_MODELO = "precio_alerta"
ALIAS = "champion"
# Cada cuánto se revisa si el alias champion apunta a otra versión.
REVISAR_CADA_S = float(os.getenv("MODELO_REVISAR_CADA_S", "300"))
# Intervalo del ingenuo: 90 % (z de la normal).
Z_90 = 1.645
# Años de historia para medir la volatilidad del ingenuo.
ANIOS_VOLATILIDAD = 10


@dataclass(frozen=True)
class Punto:
    fecha: date
    precio: float
    lim_inf: float
    lim_sup: float


def sumar_meses(f: date, n: int) -> date:
    m = f.month - 1 + n
    return date(f.year + m // 12, m % 12 + 1, 1)


def ingenuo(historial: list[tuple[date, float]], meses: int) -> list[Punto]:
    """El precio de los próximos meses es igual al último. El intervalo sale de
    cuánto se han movido los precios en el mismo plazo en los últimos años
    (cambios logarítmicos a h meses), así un producto volátil tiene un intervalo ancho."""
    ultima_fecha, ultimo = historial[-1]
    inicio = sumar_meses(ultima_fecha, -12 * ANIOS_VOLATILIDAD)
    precios = {f: p for f, p in historial if f >= inicio}
    puntos = []
    for h in range(1, meses + 1):
        cambios = [math.log(precios[sumar_meses(f, h)] / p)
                   for f, p in precios.items() if sumar_meses(f, h) in precios]
        sigma = statistics.stdev(cambios) if len(cambios) >= 2 else 0.0
        puntos.append(Punto(
            fecha=sumar_meses(ultima_fecha, h),
            precio=round(ultimo, 2),
            lim_inf=round(ultimo * math.exp(-Z_90 * sigma), 2),
            lim_sup=round(ultimo * math.exp(Z_90 * sigma), 2),
        ))
    return puntos


class Pronosticador:
    """Carga el champion de MLflow y lo vuelve a cargar solo si el alias cambia de versión."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._modelo = None
        self._version: str | None = None
        self._revisado_en = 0.0

    def _champion(self):
        """Devuelve (modelo, version) o (None, None) si no hay champion."""
        with self._lock:
            if time.monotonic() - self._revisado_en < REVISAR_CADA_S:
                return self._modelo, self._version
            self._revisado_en = time.monotonic()
            try:
                import mlflow
                from mlflow import MlflowClient

                version = MlflowClient().get_model_version_by_alias(NOMBRE_MODELO, ALIAS).version
                if version != self._version:
                    self._modelo = mlflow.pyfunc.load_model(f"models:/{NOMBRE_MODELO}@{ALIAS}")
                    self._version = version
                    log.info("Modelo %s v%s cargado", NOMBRE_MODELO, version)
            except Exception as e:  # no hay champion, MLflow caído, modelo roto...
                if self._modelo is not None:
                    log.warning("No se pudo revisar el champion, sigo con v%s: %s", self._version, e)
                else:
                    log.info("Sin modelo champion, se usa el ingenuo: %s", type(e).__name__)
            return self._modelo, self._version

    @property
    def nombre_champion(self) -> str | None:
        _, version = self._champion()
        return f"{NOMBRE_MODELO}-v{version}" if version else None

    def pronosticar(self, producto_id: str, historial: list[tuple[date, float]],
                    meses: int) -> tuple[str, list[Punto]]:
        """Devuelve (nombre del modelo usado, puntos del pronóstico)."""
        modelo, version = self._champion()
        if modelo is not None:
            try:
                puntos = self._predecir(modelo, producto_id, meses)
                if puntos:
                    return f"{NOMBRE_MODELO}-v{version}", puntos
                log.info("El champion no pronostica %s; se usa el ingenuo", producto_id)
            except Exception:
                log.exception("Falló el champion con %s; se usa el ingenuo", producto_id)
        return "ingenuo", ingenuo(historial, meses)

    def explicar(self, producto_id: str, horizonte: int = 1) -> dict | None:
        """Variables que más influyeron (SHAP) y error histórico, del champion (modelado/servir.py).
        None si no hay champion o si el champion no sabe explicar."""
        modelo, _ = self._champion()
        if modelo is None:
            return None
        try:
            return modelo.unwrap_python_model().explicar(producto_id, horizonte)
        except Exception as e:  # champion viejo, otro tipo de modelo...
            log.info("El champion no explica %s: %s", producto_id, type(e).__name__)
            return None

    @staticmethod
    def _predecir(modelo, producto_id: str, meses: int) -> list[Punto]:
        entrada = pd.DataFrame({"producto_id": [producto_id] * meses,
                                "horizonte": list(range(1, meses + 1))})
        salida = pd.DataFrame(modelo.predict(entrada))
        salida = salida[salida["producto_id"] == producto_id].sort_values("fecha")
        return [Punto(fecha=pd.Timestamp(f["fecha"]).date().replace(day=1),
                      precio=round(float(f["precio"]), 2),
                      lim_inf=round(float(f["lim_inf"]), 2),
                      lim_sup=round(float(f["lim_sup"]), 2))
                for _, f in salida.iterrows()]
