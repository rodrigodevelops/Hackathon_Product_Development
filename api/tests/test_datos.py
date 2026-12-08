"""Pruebas de /products, /prices, /forecast y /alerts sin Postgres ni MLflow."""

from datetime import date

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import servicios
from api.db import InfoProducto
from api.main import app
from api.modelo import Pronosticador, ingenuo, sumar_meses


def serie(inicio: date, precios: list[float]) -> list[tuple[date, float]]:
    return [(sumar_meses(inicio, i), p) for i, p in enumerate(precios)]


# Frijol estable que sube al final; tomate con saltos fuertes.
SERIES = {
    "frijol-negro": serie(date(2024, 1, 1), [500.0] * 30 + [550.0]),
    "tomate": serie(date(2024, 1, 1), [100.0, 160.0, 90.0, 150.0] * 7 + [120.0, 100.0, 140.0]),
}


def info(id_, activo=True):
    return InfoProducto(id=id_, nombre=id_.title(), grupo="Prueba", mercado="La Terminal",
                        unidad="Quintal", activo=activo,
                        ultimo_dato=SERIES.get(id_, [(None, 0)])[-1][0],
                        meses_con_dato=len(SERIES.get(id_, [])))


class RepoFalso:
    def productos_activos(self):
        return [info(i) for i in SERIES]

    def producto(self, producto_id):
        if producto_id in SERIES:
            return info(producto_id)
        if producto_id == "inactivo":
            return info("inactivo", activo=False)
        return None

    def historial(self, producto_id, desde=None):
        return [(f, p) for f, p in SERIES.get(producto_id, []) if not desde or f >= desde]


class SinChampion(Pronosticador):
    def _champion(self):
        return None, None


@pytest.fixture
def cliente():
    app.dependency_overrides[servicios.repositorio] = RepoFalso
    app.dependency_overrides[servicios.pronosticador] = SinChampion
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_products(cliente):
    r = cliente.get("/products")
    assert r.status_code == 200
    assert {p["id"] for p in r.json()} == {"frijol-negro", "tomate"}
    assert r.json()[0]["ultimo_dato"] == "2026-07"


def test_prices_desde(cliente):
    r = cliente.get("/prices/frijol-negro", params={"desde": "2026-06"})
    assert r.status_code == 200
    assert r.json()["precios"] == [{"mes": "2026-06", "precio": 500.0},
                                   {"mes": "2026-07", "precio": 550.0}]


def test_prices_no_existe(cliente):
    assert cliente.get("/prices/no-existe").status_code == 404


def test_forecast_ingenuo(cliente):
    r = cliente.get("/forecast/frijol-negro", params={"meses": 2})
    assert r.status_code == 200
    d = r.json()
    assert d["modelo"] == "ingenuo"
    assert d["ultimo_dato_real"] == "2026-07"
    assert [p["mes"] for p in d["pronostico"]] == ["2026-08", "2026-09"]
    assert all(p["precio"] == 550.0 for p in d["pronostico"])


def test_forecast_inactivo_o_inexistente(cliente):
    assert cliente.get("/forecast/inactivo").status_code == 404
    assert cliente.get("/forecast/no-existe").status_code == 404


def test_forecast_meses_fuera_de_rango(cliente):
    assert cliente.get("/forecast/tomate", params={"meses": 0}).status_code == 422
    assert cliente.get("/forecast/tomate", params={"meses": 7}).status_code == 422


def test_alerts_sin_alza_con_ingenuo(cliente):
    # El ingenuo repite el último precio: nunca hay alza.
    r = cliente.get("/alerts")
    assert r.status_code == 200
    d = r.json()
    # Siempre los mismos campos, aunque no haya alertas: listas vacías, no error.
    assert d["alertas"] == [] and d["oportunidades"] == []
    assert set(d) == {"umbral", "meses", "alertas", "oportunidades", "regla"}
    assert d["regla"]["descripcion"] and d["regla"]["horizonte"] == 1


def test_ingenuo_intervalo_segun_volatilidad():
    estable = ingenuo(SERIES["frijol-negro"], 3)
    volatil = ingenuo(SERIES["tomate"], 3)
    ancho = lambda p: (p.lim_sup - p.lim_inf) / p.precio  # noqa: E731
    assert ancho(volatil[0]) > ancho(estable[0])
    assert all(p.lim_inf <= p.precio <= p.lim_sup for p in estable + volatil)


class ChampionFalso:
    """Imita el pyfunc del contrato 3: sube 10 % por mes; no conoce el tomate."""

    def predict(self, entrada):
        filas = []
        for _, f in entrada.iterrows():
            if f["producto_id"] != "frijol-negro":
                continue
            precio = 550.0 * 1.1 ** f["horizonte"]
            filas.append({"producto_id": f["producto_id"],
                          "fecha": pd.Timestamp(sumar_meses(date(2026, 7, 1), f["horizonte"])),
                          "precio": precio, "lim_inf": precio * 0.9, "lim_sup": precio * 1.1})
        return pd.DataFrame(filas, columns=["producto_id", "fecha", "precio", "lim_inf", "lim_sup"])


class ConChampion(Pronosticador):
    def _champion(self):
        return ChampionFalso(), "4"


def test_champion_y_respaldo_ingenuo():
    app.dependency_overrides[servicios.repositorio] = RepoFalso
    app.dependency_overrides[servicios.pronosticador] = ConChampion
    try:
        c = TestClient(app)
        frijol = c.get("/forecast/frijol-negro").json()
        assert frijol["modelo"] == "precio_alerta-v4"
        assert frijol["pronostico"][0] == {"mes": "2026-08", "precio": 605.0,
                                           "lim_inf": 544.5, "lim_sup": 665.5}
        assert c.get("/forecast/tomate").json()["modelo"] == "ingenuo"

        # La regla mira el primer mes: el frijol sube 10 % (605 contra 550) y el tomate usa el ingenuo.
        d = c.get("/alerts").json()
        assert [a["producto"] for a in d["alertas"]] == ["frijol-negro"]
        a = d["alertas"][0]
        assert a["mes"] == "2026-08" and a["horizonte"] == 1 and a["nivel"] == "media" and a["tipo"] == "alza"
        assert a["cambio"] == pytest.approx(0.1) and a["lim_inf"] == 544.5 and a["confianza"] == "normal"
        assert d["oportunidades"] == [] and d["regla"]["umbral"] == pytest.approx(0.10)
        assert c.get("/alerts", params={"umbral": 0.2}).json()["alertas"] == []
    finally:
        app.dependency_overrides.clear()
