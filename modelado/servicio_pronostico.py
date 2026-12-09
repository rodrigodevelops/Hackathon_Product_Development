"""Servicio de pronóstico: lo único del modelado que llama la API.

La API (api/servicios.py y api/escenarios.py) no toca MLflow, los modelos ni el dataset: llama a este módulo
y convierte lo que devuelve a sus modelos de Pydantic (contracts/esquemas.py). Si cambia el modelo, cambia
este módulo, no la API.

    ServicioPronostico          carga el modelo una vez y pronostica
        .cargar()               al arrancar la API: MLflow, o la copia de respaldo, o el ingenuo
        .recargar()             vuelve a leer el alias ya (lo pide el reentrenamiento al promover)
        .pronosticar()          pronóstico de 1 a 3 meses con intervalo, desde los precios de Postgres
        .productos()            confianza de cada producto ("normal" o "baja")
        .contexto_explicacion() variables (SHAP), comparación histórica y error, para /explain y el LLM
    alertas()                   la regla calibrada (modelado/alertas.py) sobre los pronósticos
    regla_alerta()              la regla y su desempeño en el backtesting
    escenario()                 el desvío de un evento real y su revisión (modelado/escenarios.py)

El modelo (contrato 3, contracts/integracion-modelo.md) se registra en MLflow como `precio_alerta` con el
alias `champion`; MODELO_NOMBRE y MODELO_ALIAS lo cambian. Si un producto no lo sirve el modelo (no le gana
al ingenuo) o el modelo no está, se usa el ingenuo: el último precio, con confianza "baja".

Los precios más recientes llegan de Postgres (la API los lee con su repositorio) y pasan por
features.construir_dataset(), igual que al entrenar: así el pronóstico parte del último mes cargado y no del
último con que se entrenó.

Este módulo solo usa pandas, numpy, pyyaml y mlflow (los tiene la imagen de la API).
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import statistics
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from modelado import alertas as _alertas
from modelado import escenarios as _escenarios
from modelado import explicacion as _explicacion
from modelado import features

log = logging.getLogger(__name__)

# Por omisión el cliente de MLflow reintenta varios minutos si el servidor no responde, y cada pronóstico
# quedaría colgado. Mejor fallar rápido y usar el respaldo o el ingenuo.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")

NOMBRE_MODELO = os.getenv("MODELO_NOMBRE", "precio_alerta")
ALIAS = os.getenv("MODELO_ALIAS", "champion")
# Carpeta con una copia del último modelo cargado (en Docker, un volumen): si MLflow no responde al
# arrancar, se carga de aquí. Vacía = sin respaldo.
RESPALDO = os.getenv("MODELO_RESPALDO", "")
# Cada cuánto se revisa si el alias apunta a otra versión (no en cada petición).
REVISAR_CADA_S = float(os.getenv("MODELO_REVISAR_CADA_S", "300"))
# El modelo se evaluó a 1, 2 y 3 meses: más allá no hay pronóstico.
HORIZONTE_MAX = 3
# Un producto cuyo último precio es más viejo que el último de la base por más de estos meses no se pronostica.
MESES_SIN_DATO_MAX = int(os.getenv("MESES_SIN_DATO_MAX", "6"))
# Intervalo del ingenuo: 90 % (z de la normal), con la volatilidad de los últimos 10 años.
Z_90 = 1.645
ANIOS_VOLATILIDAD = 10
INGENUO = "ingenuo"


class HorizonteInvalido(ValueError):
    """Se pidió un horizonte fuera de 1 a HORIZONTE_MAX meses."""


class SinDatosRecientes(Exception):
    """El producto no tiene precios, o los que tiene son muy viejos para pronosticar."""


@dataclass(frozen=True)
class Punto:
    fecha: date
    precio: float
    lim_inf: float
    lim_sup: float


def coherente(fecha: date, precio: float, lim_inf: float, lim_sup: float) -> Punto:
    """Un punto con lim_inf <= precio <= lim_sup. La mediana y los cuantiles de LightGBM se entrenan por
    separado y, rara vez (2 de 2124 pronósticos del backtesting), el precio queda fuera del intervalo: el
    límite se extiende hasta el precio. Los modelos entrenados desde este cambio ya lo hacen solos."""
    precio, inf, sup = (round(float(v), 2) for v in (precio, lim_inf, lim_sup))
    return Punto(fecha=fecha, precio=precio, lim_inf=min(inf, sup, precio), lim_sup=max(inf, sup, precio))


def sumar_meses(f: date, n: int) -> date:
    m = f.month - 1 + n
    return date(f.year + m // 12, m % 12 + 1, 1)


def meses_entre(a: date, b: date) -> int:
    return (b.year - a.year) * 12 + b.month - a.month


def validar_horizonte(meses: int) -> None:
    if not 1 <= int(meses) <= HORIZONTE_MAX:
        raise HorizonteInvalido(f"horizonte permitido: 1 a {HORIZONTE_MAX} meses")


def revisar_recientes(producto_id: str, historial: list[tuple[date, float]], ultimo_de_la_base: date | None) -> None:
    """SinDatosRecientes si no hay precios o si el último es mucho más viejo que el último de la base."""
    if not historial:
        raise SinDatosRecientes(f"'{producto_id}' no tiene precios cargados. Corre la ingesta (POST /ingest) "
                                "y vuelve a intentarlo.")
    ultimo = historial[-1][0]
    if ultimo_de_la_base and meses_entre(ultimo, ultimo_de_la_base) > MESES_SIN_DATO_MAX:
        raise SinDatosRecientes(f"El último precio de '{producto_id}' es de {ultimo:%Y-%m} y el de la base es de "
                                f"{ultimo_de_la_base:%Y-%m}: sin datos recientes no se puede pronosticar.")


def ingenuo(historial: list[tuple[date, float]], meses: int) -> list[Punto]:
    """El precio de los próximos meses es igual al último. El intervalo sale de cuánto se han movido los
    precios en el mismo plazo en los últimos años (cambios logarítmicos a h meses)."""
    ultima_fecha, ultimo = historial[-1]
    inicio = sumar_meses(ultima_fecha, -12 * ANIOS_VOLATILIDAD)
    precios = {f: p for f, p in historial if f >= inicio}
    puntos = []
    for h in range(1, meses + 1):
        cambios = [math.log(precios[sumar_meses(f, h)] / p)
                   for f, p in precios.items() if sumar_meses(f, h) in precios]
        sigma = statistics.stdev(cambios) if len(cambios) >= 2 else 0.0
        puntos.append(Punto(fecha=sumar_meses(ultima_fecha, h), precio=round(ultimo, 2),
                            lim_inf=round(ultimo * math.exp(-Z_90 * sigma), 2),
                            lim_sup=round(ultimo * math.exp(Z_90 * sigma), 2)))
    return puntos


def dataset_desde_precios(producto_id: str, historial: list[tuple[date, float]],
                          eventos: list | None = None) -> pd.DataFrame | None:
    """Los precios de Postgres pasados por features.construir_dataset(), como al entrenar (corrección de
    picos, huecos, rezagos). eventos: objetos con tipo, inicio y fin (la tabla eventos), para no corregir
    los picos de un evento. None si la serie es muy corta para el modelo."""
    precios = pd.DataFrame({"producto_id": producto_id, "grupo": "-",
                            "fecha": pd.to_datetime([f.replace(day=1) for f, _ in historial]),
                            "precio": [float(p) for _, p in historial]})
    ev = pd.DataFrame([{"id": e.id, "nombre": e.nombre, "tipo": e.tipo,
                        "desde": pd.Timestamp(e.inicio).to_period("M").to_timestamp(),
                        "hasta": pd.Timestamp(e.fin).to_period("M").to_timestamp()} for e in (eventos or [])],
                      columns=["id", "nombre", "tipo", "desde", "hasta"])
    try:
        return features.construir_dataset(precios=precios, eventos=ev, con_lluvia=False).dataset
    except ValueError:          # la serie se descartó (menos de features.MIN_MESES meses seguidos)
        return None


class ServicioPronostico:
    """El modelo de MLflow cargado una vez, con caché de pronósticos hasta que cambien los datos o el modelo."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._modelo = None
        self._version: str | None = None
        self._origen: str | None = None           # "mlflow" o "respaldo"
        self._revisado_en = -math.inf
        self._cache: dict = {}

    # -- carga ------------------------------------------------------------------------------------------

    def cargar(self) -> str:
        """Al arrancar la API. Devuelve el nombre del modelo cargado o 'ingenuo'; los errores van al log."""
        self._revisado_en = -math.inf
        return self.nombre_champion or INGENUO

    def _champion(self):
        """(modelo, version) o (None, None) si no hay. Revisa el alias cada REVISAR_CADA_S segundos y solo
        vuelve a cargar si cambió de versión. Con un modelo ya cargado, la revisión corre en segundo plano:
        ninguna petición espera a MLflow."""
        if time.monotonic() - self._revisado_en < REVISAR_CADA_S:
            return self._modelo, self._version
        if self._modelo is not None and REVISAR_CADA_S > 0:
            if self._lock.acquire(blocking=False):
                self._revisado_en = time.monotonic()
                threading.Thread(target=self._revisar, daemon=True, name="revisar-modelo").start()
            return self._modelo, self._version
        with self._lock:
            return self._revisar(con_lock=False)

    def _revisar(self, con_lock: bool = True):
        try:
            return self._revisar_alias()
        finally:
            if con_lock:
                self._lock.release()

    def _revisar_alias(self):
        self._revisado_en = time.monotonic()
        uri = f"models:/{NOMBRE_MODELO}@{ALIAS}"
        try:
            import mlflow
            from mlflow import MlflowClient

            version = _con_reintentos(
                lambda: MlflowClient().get_model_version_by_alias(NOMBRE_MODELO, ALIAS).version)
            if version != self._version or self._origen != "mlflow":
                # Se descarga una vez a una carpeta local, se carga de ahí y esa misma carpeta queda
                # como copia de respaldo.
                tmp = Path(tempfile.mkdtemp(prefix="modelo-"))
                local = Path(_con_reintentos(lambda: mlflow.artifacts.download_artifacts(
                    artifact_uri=f"models:/{NOMBRE_MODELO}/{version}", dst_path=str(tmp))))
                modelo = mlflow.pyfunc.load_model(str(local))
                self._modelo, self._version, self._origen = modelo, version, "mlflow"
                self._cache.clear()
                log.info("Modelo %s v%s cargado de MLflow", NOMBRE_MODELO, version)
                self._guardar_respaldo(local, version)
                shutil.rmtree(tmp, ignore_errors=True)
        except Exception as e:  # MLflow caído, sin champion, modelo roto...
            if self._modelo is not None:
                log.warning("No se pudo revisar %s; sigo con v%s (%s): %s", uri, self._version, self._origen, e)
            elif not self._cargar_respaldo():
                log.error("NO SE CARGÓ EL MODELO %s (MLFLOW_TRACKING_URI=%s): %s: %s. Sin copia de respaldo: "
                          "todos los pronósticos usan el ingenuo hasta que MLflow responda.", uri,
                          os.getenv("MLFLOW_TRACKING_URI", "?"), type(e).__name__, e)
        return self._modelo, self._version

    def _guardar_respaldo(self, local: Path, version: str) -> None:
        """Copia la carpeta del modelo ya descargado a RESPALDO (en Docker, el volumen modelo-respaldo)."""
        if not RESPALDO:
            return
        destino = Path(RESPALDO)
        try:
            if (destino / "VERSION").is_file() and (destino / "VERSION").read_text().strip() == version:
                return
            destino.mkdir(parents=True, exist_ok=True)
            for hijo in destino.iterdir():        # el volumen es la carpeta: se vacía, no se borra
                shutil.rmtree(hijo) if hijo.is_dir() else hijo.unlink()
            shutil.copytree(local, destino, dirs_exist_ok=True)
            (destino / "VERSION").write_text(version)
            log.info("Copia de respaldo de v%s guardada en %s", version, destino)
        except Exception as e:
            log.warning("No se pudo guardar la copia de respaldo en %s: %s", destino, e)

    def _cargar_respaldo(self) -> bool:
        destino = Path(RESPALDO) if RESPALDO else None
        if destino is None or not (destino / "MLmodel").is_file():
            return False
        try:
            import mlflow

            self._modelo = mlflow.pyfunc.load_model(str(destino))
            self._version = (destino / "VERSION").read_text().strip()
            self._origen = "respaldo"
            self._cache.clear()
            log.error("MLflow no responde: se cargó la COPIA DE RESPALDO de %s v%s (%s). Se vuelve a intentar "
                      "MLflow en %.0f s.", NOMBRE_MODELO, self._version, destino, REVISAR_CADA_S)
            return True
        except Exception as e:
            log.error("Tampoco se pudo cargar la copia de respaldo de %s: %s", destino, e)
            return False

    def recargar(self) -> dict:
        """Vuelve a leer el alias ya (sin esperar la revisión de cada 5 minutos) y limpia la caché de
        pronósticos. Lo usa POST /model/reload, que llama el reentrenamiento al promover un modelo."""
        antes = self._version
        with self._lock:                       # espera a una revisión en segundo plano, si hay una
            self._revisar_alias()
            self._cache.clear()
        return {"modelo": self.nombre_champion or INGENUO, "version": self._version, "origen": self.origen,
                "cambio": self._version != antes}

    @property
    def nombre_champion(self) -> str | None:
        _, version = self._champion()
        return f"{NOMBRE_MODELO}-v{version}" if version else None

    @property
    def version(self) -> str | None:
        return self._version if self._modelo is not None else None

    @property
    def origen(self) -> str | None:
        return self._origen if self._modelo is not None else None

    # -- pronóstico ---------------------------------------------------------------------------------------

    def pronosticar(self, producto_id: str, historial: list[tuple[date, float]], meses: int,
                    eventos: list | None = None) -> tuple[str, list[Punto]]:
        """(nombre del modelo usado, puntos de 1 a `meses` meses después del último precio).
        HorizonteInvalido fuera de 1 a 3 meses. Guarda el resultado hasta que cambien los precios o el modelo."""
        validar_horizonte(meses)
        modelo, version = self._champion()
        clave = (producto_id, len(historial), historial[-1] if historial else None, version)
        if clave not in self._cache:
            self._cache[clave] = self._pronosticar(modelo, version, producto_id, historial, eventos)
        nombre, puntos = self._cache[clave]
        return nombre, puntos[:meses]

    def _pronosticar(self, modelo, version, producto_id, historial, eventos) -> tuple[str, list[Punto]]:
        if modelo is not None:
            try:
                puntos = self._predecir(modelo, producto_id, historial, eventos)
                if puntos:
                    return f"{NOMBRE_MODELO}-v{version}", puntos
                log.info("El modelo no pronostica %s; se usa el ingenuo", producto_id)
            except Exception:
                log.exception("Falló el modelo con %s; se usa el ingenuo", producto_id)
        return INGENUO, ingenuo(historial, HORIZONTE_MAX)

    @staticmethod
    def _predecir(modelo, producto_id, historial, eventos) -> list[Punto]:
        interno = _interno(modelo)
        if interno is not None and hasattr(interno, "pronosticar_desde"):
            if producto_id not in interno.productos:
                return []
            datos = dataset_desde_precios(producto_id, historial, eventos)
            if datos is None:
                return []
            salida = interno.pronosticar_desde(datos)
        else:   # un pyfunc que solo tiene predict(): pronostica desde los datos con que se entrenó
            entrada = pd.DataFrame({"producto_id": [producto_id] * HORIZONTE_MAX,
                                    "horizonte": list(range(1, HORIZONTE_MAX + 1))})
            salida = pd.DataFrame(modelo.predict(entrada))
        salida = salida[salida["producto_id"] == producto_id].sort_values("fecha")
        return [coherente(pd.Timestamp(f["fecha"]).date().replace(day=1), f["precio"], f["lim_inf"], f["lim_sup"])
                for _, f in salida.iterrows()]

    def productos(self, ids: list[str]) -> dict[str, dict]:
        """{producto: {"confianza": "normal" | "baja", "modelo": ...}}. Confianza baja = el modelo no sirve
        ese producto (no le gana al ingenuo en la prueba) o no hay modelo: se usa el ingenuo."""
        modelo, version = self._champion()
        interno = _interno(modelo)
        if interno is not None and hasattr(interno, "productos"):
            servidos = set(interno.productos)
        elif modelo is not None:
            try:
                entrada = pd.DataFrame({"producto_id": ids, "horizonte": 1})
                servidos = set(pd.DataFrame(modelo.predict(entrada))["producto_id"])
            except Exception:
                servidos = set()
        else:
            servidos = set()
        nombre = f"{NOMBRE_MODELO}-v{version}" if version else INGENUO
        return {i: {"confianza": "normal" if i in servidos else "baja",
                    "modelo": nombre if i in servidos else INGENUO} for i in ids}

    # -- explicación ------------------------------------------------------------------------------------

    def explicar(self, producto_id: str, horizonte: int = 1, historial: list[tuple[date, float]] | None = None,
                 eventos: list | None = None) -> dict | None:
        """Variables que más influyeron (SHAP) y error histórico (modelado/servir.py). Con `historial`, las
        variables salen de los precios de Postgres. None si no hay modelo o no sabe explicar."""
        modelo, _ = self._champion()
        interno = _interno(modelo)
        if interno is None:
            return None
        try:
            datos = dataset_desde_precios(producto_id, historial, eventos) if historial else None
            return interno.explicar(producto_id, horizonte, datos)
        except TypeError:   # un modelo sin el argumento datos
            return interno.explicar(producto_id, horizonte)
        except Exception as e:
            log.info("El modelo no explica %s: %s", producto_id, type(e).__name__)
            return None

    def contexto_explicacion(self, producto_id: str, historial: list[tuple[date, float]], mes: str,
                             modelo_usado: str, eventos: list | None = None) -> dict:
        """Lo verificable detrás del pronóstico del primer mes (`mes`, AAAA-MM): variables (SHAP), cambio
        base, comparación con el mismo mes de otros años y confianza (error del backtesting)."""
        x = self.explicar(producto_id, 1, historial, eventos)
        es_ingenuo = modelo_usado == INGENUO
        error = None if x is None else x["error_ingenuo_pct" if es_ingenuo else "error_promedio_pct"]
        return {"horizonte": 1,
                "variables": x["variables"] if x and not es_ingenuo else [],
                "cambio_base_pct": None if x is None or es_ingenuo else x["cambio_base_pct"],
                "comparacion": _explicacion.comparacion_historica(historial, mes),
                "confianza": _explicacion.confianza(error, None if x is None else x["error_ingenuo_pct"], 1,
                                                    baja=es_ingenuo)}


def _con_reintentos(cargar, intentos: int = 3, espera_s: float = 2.0):
    """La descarga del modelo son varios archivos y MLflow no reintenta (MLFLOW_HTTP_REQUEST_MAX_RETRIES=0,
    para que un pronóstico no quede colgado): un archivo lento haría caer la carga entera."""
    for i in range(intentos):
        try:
            return cargar()
        except Exception as e:
            if i == intentos - 1:
                raise
            log.warning("Falló la carga del modelo (intento %d de %d): %s", i + 1, intentos, type(e).__name__)
            time.sleep(espera_s)


def _interno(modelo):
    """El PythonModel de un pyfunc (PronosticoPrecio), o None."""
    try:
        return modelo.unwrap_python_model() if modelo is not None else None
    except Exception:
        return None


# -- alertas y escenarios: reglas sin modelo, compartidas con el backtesting -------------------------------

def confianza_de(modelo_usado: str) -> str:
    """'baja' si se usó el ingenuo (el modelo no le gana en ese producto); si no, 'normal'."""
    return "baja" if modelo_usado == INGENUO else "normal"


def regla_alerta(umbral: float | None = None) -> dict:
    """La regla calibrada (umbral, margen, nivel_alto, horizonte, descripción y desempeño). `umbral`
    reemplaza al calibrado."""
    return _alertas.resumen_regla(umbral)


def alertas(filas: list[dict], umbral: float | None = None) -> dict:
    """filas: producto, mes, precio_actual, precio, lim_inf, lim_sup, confianza (del primer mes).
    Devuelve {"regla", "alertas", "oportunidades"}; las listas van vacías si no hay."""
    regla = regla_alerta(umbral)
    return {"regla": regla, **_alertas.evaluar(filas, regla["umbral"], regla["margen"])}


ESCENARIOS = _escenarios.ESCENARIOS
CONFIANZA_ESCENARIO = _escenarios.CONFIANZA
ADVERTENCIA_ESCENARIO = _escenarios.ADVERTENCIA


def meses_afectados(inicio: date, fin: date) -> int:
    return _escenarios.meses_afectados(inicio, fin)


def escenario(historial: list[tuple[date, float]], escenario_id: str, inicio: date, fin: date) -> dict:
    """El desvío de cada mes del evento en este producto contra lo normal (`perfil`, None sin datos) y la
    revisión de dirección, señal y magnitud (`revision`). Si la revisión no lo deja mostrar, `perfil` va
    en ceros: el escenario no cambia el pronóstico."""
    perfil = _escenarios.perfil_evento(historial, inicio, fin)
    rev = _escenarios.revisar(historial, inicio, fin, ESCENARIOS[escenario_id]["direccion"], perfil)
    if perfil is not None and not rev["mostrar"]:
        perfil = [0.0] * len(perfil)
    return {"perfil": perfil, "revision": rev}


def perfil_evento(historial: list[tuple[date, float]], inicio: date, fin: date) -> list[float] | None:
    return _escenarios.perfil_evento(historial, inicio, fin)


def revision_escenario(historial: list[tuple[date, float]], escenario_id: str, inicio: date, fin: date) -> dict:
    perfil = _escenarios.perfil_evento(historial, inicio, fin)
    return _escenarios.revisar(historial, inicio, fin, ESCENARIOS[escenario_id]["direccion"], perfil)
