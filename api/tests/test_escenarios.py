"""Pruebas de /scenarios, /scenario, /menu y de la herramienta del chat, sin Postgres ni MLflow."""

import json
from datetime import date

import pytest
from fastapi.testclient import TestClient

from api import escenarios, servicios
from api.db import Evento, InfoProducto
from api.llm.herramientas import Herramientas
from api.main import app
from api.modelo import sumar_meses
from api.tests.test_datos import SinChampion


def _papa(f: date) -> float:
    """Sube 10 % cada noviembre (temporada) y 50 % en octubre de 2023 (bloqueos)."""
    if f == date(2023, 10, 1):
        return 150.0
    return 110.0 if f.month == 11 else 100.0


SERIES = {
    "papa": [(sumar_meses(date(2018, 1, 1), i), _papa(sumar_meses(date(2018, 1, 1), i))) for i in range(96)],
    "arroz": [(sumar_meses(date(2018, 1, 1), i), 400.0) for i in range(96)],
    # Baja 30 % en los bloqueos: va contra lo esperado y no se aplica.
    "tomate": [(sumar_meses(date(2018, 1, 1), i), 70.0 if sumar_meses(date(2018, 1, 1), i) == date(2023, 10, 1)
                else 100.0) for i in range(96)],
}
EVENTOS = [
    # Los ids son de modelado.escenarios.ESCENARIOS; las fechas son de prueba (covid sin datos de la serie).
    Evento("covid-2020", "Evento antiguo", "sanitario", None, date(2010, 5, 1), date(2010, 6, 30)),
    Evento("agatha-2010", "No se ofrece", "clima", None, date(2019, 5, 1), date(2019, 6, 30)),
    Evento("bloqueos-2023", "Bloqueos", "social", "Bloqueos de carreteras",
           date(2023, 10, 2), date(2023, 10, 20)),
]


class RepoEscenarios:
    def productos_activos(self):
        return [self.producto(i) for i in SERIES]

    def producto(self, producto_id):
        if producto_id not in SERIES:
            return None
        return InfoProducto(id=producto_id, nombre=producto_id.title(), grupo="Prueba",
                            mercado="La Terminal", unidad="Quintal", activo=True,
                            ultimo_dato=SERIES[producto_id][-1][0], meses_con_dato=96)

    def historial(self, producto_id, desde=None):
        return [(f, p) for f, p in SERIES.get(producto_id, []) if not desde or f >= desde]

    def eventos(self):
        return EVENTOS


@pytest.fixture
def cliente():
    app.dependency_overrides[servicios.repositorio] = RepoEscenarios
    app.dependency_overrides[servicios.pronosticador] = SinChampion
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_perfil_descuenta_la_temporada():
    # Octubre: +50 % sobre lo normal. Noviembre: +10 %, igual que todos los años -> 0.
    assert escenarios.perfil_evento(SERIES["papa"], EVENTOS[2]) == [0.5, 0.0]
    assert escenarios.perfil_evento(SERIES["papa"], EVENTOS[0]) is None   # sin datos en 2010


def test_listar_escenarios(cliente):
    r = cliente.get("/scenarios").json()
    # Solo los escenarios revisados (agatha-2010 no se ofrece).
    assert [e["id"] for e in r] == ["covid-2020", "bloqueos-2023"]
    assert r[1]["inicio"] == "2023-10" and r[1]["meses_afectados"] == 2
    assert cliente.post("/scenario", json={"escenario": "agatha-2010"}).status_code == 404


def test_scenario_repite_el_evento(cliente):
    r = cliente.post("/scenario", json={"escenario": "bloqueos-2023", "productos": ["papa"], "meses": 3})
    assert r.status_code == 200
    p = r.json()["productos"][0]
    assert p["impacto"] == [0.5, 0.0, 0.0]
    assert p["base"][0]["precio"] == 100.0 and p["escenario"][0]["precio"] == 150.0
    assert p["escenario"][0]["lim_sup"] == pytest.approx(p["base"][0]["lim_sup"] * 1.5, abs=0.01)
    assert p["mes_mayor_impacto"] == "2026-01" and p["cambio_maximo"] == 0.5
    assert "enero de 2026" in r.json()["metodo"]
    assert r.json()["confianza"] == "baja" and "aproximación" in r.json()["advertencia"]
    assert p["revision"]["direccion_ok"] is True and p["revision"]["mostrado"] is True


def test_scenario_que_baja_contra_lo_esperado_no_se_aplica(cliente):
    p = cliente.post("/scenario", json={"escenario": "bloqueos-2023", "productos": ["tomate"],
                                        "meses": 2}).json()["productos"][0]
    assert p["revision"]["direccion_ok"] is False and p["revision"]["mostrado"] is False
    assert p["impacto"] == [0.0, 0.0] and p["escenario"] == p["base"] and p["revision"]["motivo"]


def test_scenario_sin_datos_del_evento_no_cambia(cliente):
    p = cliente.post("/scenario", json={"escenario": "covid-2020", "productos": ["papa"]}).json()["productos"][0]
    assert p["con_datos"] is False and p["impacto"] == [0.0] * 6 and p["mes_mayor_impacto"] is None


def test_scenario_personalizado_y_todos_los_productos(cliente):
    r = cliente.post("/scenario", json={"escenario": "personalizado", "ajuste": 0.2, "duracion": 1,
                                        "desde": 2, "meses": 3}).json()
    assert {p["producto"] for p in r["productos"]} == {"papa", "arroz", "tomate"}
    assert r["confianza"] is None and all(p["revision"] is None for p in r["productos"])
    assert all(p["impacto"] == [0.0, 0.2, 0.0] for p in r["productos"])
    assert r["escenario"]["nombre"] == "Precios 20 % más caros"


def test_scenario_validaciones(cliente):
    assert cliente.post("/scenario", json={"escenario": "no-existe"}).status_code == 404
    assert cliente.post("/scenario", json={"escenario": "personalizado"}).status_code == 422
    assert cliente.post("/scenario", json={"escenario": "bloqueos-2023", "meses": 2, "desde": 3}).status_code == 422
    assert cliente.post("/scenario", json={"escenario": "bloqueos-2023", "productos": ["quinoa"]}).status_code == 404


def test_menu_suma_costos(cliente):
    r = cliente.post("/menu", json={"items": [{"producto": "papa", "cantidad": 2},
                                              {"producto": "arroz", "cantidad": 0.5}], "meses": 2})
    assert r.status_code == 200
    d = r.json()
    assert d["costo_actual"] == 2 * 100 + 0.5 * 400 and d["ultimo_dato_real"] == "2025-12"
    assert [m["mes"] for m in d["meses"]] == ["2026-01", "2026-02"]
    assert d["meses"][0]["costo"] == sum(l["costos"][0]["costo"] for l in d["lineas"])
    assert d["meses"][0]["lim_inf"] <= d["meses"][0]["costo"] <= d["meses"][0]["lim_sup"]
    assert d["escenario"] is None


def test_menu_con_escenario(cliente):
    d = cliente.post("/menu", json={"items": [{"producto": "papa", "cantidad": 2}],
                                    "escenario": "bloqueos-2023", "meses": 2}).json()
    assert d["meses"][0]["costo"] == 300.0 and d["escenario"]["id"] == "bloqueos-2023"
    assert cliente.post("/menu", json={"items": []}).status_code == 422
    assert cliente.post("/menu", json={"items": [{"producto": "papa", "cantidad": 0}]}).status_code == 422
    assert cliente.post("/menu", json={"items": [{"producto": "quinoa", "cantidad": 1}]}).status_code == 404


def test_herramienta_simular_escenario():
    h = Herramientas(RepoEscenarios(), SinChampion())
    d = json.loads(h.simular_escenario("papa", "bloqueos-2023"))
    assert d["impacto_porcentaje"][0] == 50.0 and d["evento"] == "Bloqueos" and "modelo" not in d
    # Lleva los precios con el escenario, no solo el cambio.
    assert d["pronostico_con_escenario"][0]["precio"] == 150.0
    assert d["pronostico_normal"][0]["precio"] == 100.0
    assert "error" in json.loads(h.simular_escenario("papa", "no-existe"))
    assert "error" in json.loads(h.simular_escenario("papa", "personalizado"))   # falta ajuste
    assert [e["id"] for e in json.loads(h.listar_escenarios())] == ["covid-2020", "bloqueos-2023"]
    assert "aproximación" in d["advertencia"]
    assert "no_se_aplica" in json.loads(h.simular_escenario("tomate", "bloqueos-2023"))


def test_herramienta_recibe_porcentajes_y_explica_errores():
    h = Herramientas(RepoEscenarios(), SinChampion())
    # El LLM manda 20 (como lo dice el usuario), no 0.20.
    d = json.loads(h.simular_escenario("papa", "personalizado", ajuste_porcentaje=20, duracion=1))
    assert d["impacto_porcentaje"][:2] == [20.0, 0.0]
    assert d["pronostico_con_escenario"][0]["precio"] == 120.0
    d = json.loads(h.simular_escenario("papa", "personalizado", ajuste_porcentaje=500, desde=9))
    assert "ajuste_porcentaje debe estar entre -90 y 300 (recibí 500)" in d["error"]
    assert "desde debe estar entre 1 y 6" in d["error"]


def test_alertas_con_umbral_en_porcentaje():
    from api.tests.test_datos import ConChampion, RepoFalso
    h = Herramientas(RepoFalso(), ConChampion())
    d = json.loads(h.consultar_alertas(umbral_porcentaje=10, meses=2))
    # Con la fracción, un "10" se recortaba a 100 % y no salía ninguna alerta.
    assert d["umbral_porcentaje"] == 10 and d["alertas"]
    assert d["alertas"][0]["cambio_porcentaje"] >= 10 and "cambio" not in d["alertas"][0]
    assert "umbral_porcentaje debe estar entre 1 y 100" in json.loads(h.consultar_alertas(umbral_porcentaje=0.1))["error"]
