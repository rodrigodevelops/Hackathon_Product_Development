"""Integración API ↔ modelo: cada endpoint que usa el pronóstico responde bien, con 404 si el producto no
existe y 422 si el horizonte no es de 1 a 3 meses, y sus campos son los del contrato (contracts/esquemas.py).

Con TestClient, un repositorio falso (en vez de Postgres) y un champion falso (en vez de MLflow). Correr
dentro del contenedor: ver contracts/README.md.
"""

from datetime import date

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from api import servicios
from api.main import app
from api.tests.test_datos import SERIES, ChampionFalso, ConChampion, RepoFalso, info, serie
from contracts import esquemas as C

HORIZONTE = "horizonte permitido: 1 a 3 meses"
# Un producto sin precios recientes (el último, 18 meses antes que el de la base) y otro sin precios.
VIEJO = serie(date(2020, 1, 1), [80.0] * 61)          # hasta 2025-01


class RepoContrato(RepoFalso):
    def producto(self, producto_id):
        if producto_id == "viejo":
            return info("viejo")
        if producto_id == "vacio":
            return info("vacio")
        return super().producto(producto_id)

    def historial(self, producto_id, desde=None):
        if producto_id == "viejo":
            return VIEJO
        return super().historial(producto_id, desde)


@pytest.fixture
def cliente():
    app.dependency_overrides[servicios.repositorio] = RepoContrato
    app.dependency_overrides[servicios.pronosticador] = ConChampion
    yield TestClient(app)
    app.dependency_overrides.clear()


def campos(modelo: type[BaseModel], datos: dict, ruta: str = "") -> list[str]:
    """Diferencias entre las claves de `datos` y los campos del modelo de Pydantic, recursivo."""
    difs = []
    esperado, recibido = set(modelo.model_fields), set(datos)
    if esperado != recibido:
        difs.append(f"{ruta or modelo.__name__}: faltan {esperado - recibido}, sobran {recibido - esperado}")
    for nombre, campo in modelo.model_fields.items():
        tipo = campo.annotation
        hijos = [a for a in getattr(tipo, "__args__", ()) if isinstance(a, type) and issubclass(a, BaseModel)]
        valor = datos.get(nombre)
        if isinstance(tipo, type) and issubclass(tipo, BaseModel):
            hijos = [tipo]
        if not hijos or valor is None:
            continue
        for v in valor if isinstance(valor, list) else [valor]:
            difs += campos(hijos[0], v, f"{ruta}{nombre}.")
    return difs


# --- /forecast ------------------------------------------------------------------------------------------

def test_forecast(cliente):
    r = cliente.get("/forecast/frijol-negro", params={"meses": 3})
    assert r.status_code == 200
    d = r.json()
    assert campos(C.Pronostico, d) == []
    assert d["modelo"] == "precio_alerta-v4" and d["confianza"] == "normal"
    assert [p["mes"] for p in d["pronostico"]] == ["2026-08", "2026-09", "2026-10"]
    assert all(p["lim_inf"] <= p["precio"] <= p["lim_sup"] for p in d["pronostico"])
    assert d["unidad"] == "Quintal" and isinstance(d["ultimo_precio"], float)


def test_forecast_producto_inexistente(cliente):
    r = cliente.get("/forecast/quinoa")
    assert r.status_code == 404 and "producto no disponible" in r.json()["detail"].lower()


@pytest.mark.parametrize("meses", [0, 4, 6])
def test_forecast_horizonte_invalido(cliente, meses):
    r = cliente.get("/forecast/frijol-negro", params={"meses": meses})
    assert r.status_code == 422 and r.json()["detail"] == HORIZONTE


def test_forecast_baja_confianza_responde_normal(cliente):
    # El champion no sirve el tomate: se usa el ingenuo, con confianza "baja". No es un error.
    r = cliente.get("/forecast/tomate")
    assert r.status_code == 200 and r.json()["modelo"] == "ingenuo" and r.json()["confianza"] == "baja"


@pytest.mark.parametrize("producto", ["viejo", "vacio"])
def test_forecast_sin_datos_recientes(cliente, producto):
    r = cliente.get(f"/forecast/{producto}")
    assert r.status_code == 503 and r.json()["detail"]


# --- /alerts --------------------------------------------------------------------------------------------

def test_alerts(cliente):
    r = cliente.get("/alerts")
    assert r.status_code == 200
    d = r.json()
    assert campos(C.Alertas, d) == []
    assert [a["producto"] for a in d["alertas"]] == ["frijol-negro"]


def test_alerts_horizonte_invalido(cliente):
    r = cliente.get("/alerts", params={"meses": 4})
    assert r.status_code == 422 and r.json()["detail"] == HORIZONTE


# --- /scenario ------------------------------------------------------------------------------------------

def test_scenario(cliente):
    r = cliente.post("/scenario", json={"escenario": "personalizado", "ajuste": 0.2, "meses": 3,
                                        "productos": ["frijol-negro"]})
    assert r.status_code == 200
    d = r.json()
    assert campos(C.ResultadoEscenario, d) == []
    p = d["productos"][0]
    assert p["modelo"] == "precio_alerta-v4" and p["escenario"][0]["precio"] == pytest.approx(605.0 * 1.2)


def test_scenario_producto_inexistente(cliente):
    r = cliente.post("/scenario", json={"escenario": "personalizado", "ajuste": 0.2, "productos": ["quinoa"]})
    assert r.status_code == 404


def test_scenario_horizonte_invalido(cliente):
    r = cliente.post("/scenario", json={"escenario": "personalizado", "ajuste": 0.2, "meses": 6})
    assert r.status_code == 422 and r.json()["detail"] == HORIZONTE


# --- /explain -------------------------------------------------------------------------------------------

def test_explain(cliente):
    r = cliente.post("/explain", json={"producto": "frijol-negro", "meses": 3})
    assert r.status_code == 200
    d = r.json()
    assert campos(C.Explicacion, d) == []
    assert d["pronostico"]["pronostico"][0]["precio"] == 605.0     # los números del modelo


def test_explain_producto_inexistente(cliente):
    assert cliente.post("/explain", json={"producto": "quinoa"}).status_code == 404


def test_explain_horizonte_invalido(cliente):
    r = cliente.post("/explain", json={"producto": "frijol-negro", "meses": 4})
    assert r.status_code == 422 and r.json()["detail"] == HORIZONTE


# --- /products ------------------------------------------------------------------------------------------

def test_products_con_confianza(cliente):
    r = cliente.get("/products")
    assert r.status_code == 200
    d = {p["id"]: p for p in r.json()}
    assert all(campos(C.Producto, p) == [] for p in d.values())
    assert set(d) == set(SERIES)
    assert d["frijol-negro"]["confianza"] == "normal" and d["tomate"]["confianza"] == "baja"


def test_otros_errores_de_validacion_conservan_el_detalle(cliente):
    r = cliente.get("/alerts", params={"umbral": 5})
    assert r.status_code == 422 and isinstance(r.json()["detail"], list)


# --- /model y /model/reload (los llama el reentrenamiento) --------------------------------------------

class Recargable(ConChampion):
    """Un champion falso cuyo alias se puede mover, como hace el reentrenamiento en MLflow."""
    alias = "4"

    def _champion(self):
        if self._modelo is None:
            self._revisar_alias()
        return self._modelo, self._version

    def _revisar_alias(self):
        self._modelo, self._version, self._origen = ChampionFalso(), Recargable.alias, "mlflow"
        return self._modelo, self._version


@pytest.fixture
def recargable(monkeypatch):
    monkeypatch.setattr(Recargable, "alias", "4")
    monkeypatch.delenv("INGEST_TOKEN", raising=False)
    modelo = Recargable()
    app.dependency_overrides[servicios.repositorio] = RepoContrato
    app.dependency_overrides[servicios.pronosticador] = lambda: modelo
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_model_dice_que_modelo_esta_cargado(recargable):
    r = recargable.get("/model")
    assert r.status_code == 200 and campos(C.EstadoModelo, r.json()) == []
    assert r.json() == {"modelo": "precio_alerta-v4", "version": "4", "origen": "mlflow", "cambio": False}


def test_reload_carga_la_version_nueva_y_vacia_la_cache_de_alertas(recargable):
    assert recargable.get("/alerts").status_code == 200
    assert servicios._ALERTAS, "la respuesta de /alerts queda en caché"
    Recargable.alias = "5"                                # el reentrenamiento movió el alias
    r = recargable.post("/model/reload")
    assert r.status_code == 200
    assert r.json() == {"modelo": "precio_alerta-v5", "version": "5", "origen": "mlflow", "cambio": True}
    # La caché de /alerts se volvió a calcular con el modelo nuevo.
    assert servicios._ALERTAS["firma"][2] == "precio_alerta-v5"
    assert recargable.get("/forecast/frijol-negro").json()["modelo"] == "precio_alerta-v5"


def test_reload_pide_la_clave_si_esta_configurada(recargable, monkeypatch):
    assert recargable.get("/model").status_code == 200     # consultar no pide clave
    monkeypatch.setenv("INGEST_TOKEN", "secreta")
    assert recargable.post("/model/reload").status_code == 401
    ok = recargable.post("/model/reload", headers={"Authorization": "Bearer secreta"})
    assert ok.status_code == 200 and ok.json()["cambio"] is False
