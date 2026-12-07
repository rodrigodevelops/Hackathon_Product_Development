"""Pruebas de formato y de la gráfica (sin API ni navegador)."""

import sys
from pathlib import Path

# Streamlit corre frontend/app.py con frontend/ en el path; aquí se imita.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from formato import mes_corto, mes_largo, nombre_corto, porcentaje, quetzales  # noqa: E402
from graficas import historial_y_pronostico  # noqa: E402


def test_formato():
    assert quetzales(1234.5) == "Q1,234.50"
    assert porcentaje(0.1234) == "+12.3 %"
    assert porcentaje(-0.05) == "-5.0 %"
    assert mes_largo("2026-07") == "julio 2026"
    assert mes_corto("2026-12") == "dic 2026"
    assert nombre_corto("Tomate de cocina, mediano, de primera") == "Tomate de cocina"


def test_grafica_une_pronostico_con_ultimo_dato():
    historial = {"producto": "tomate", "unidad": "Caja",
                 "precios": [{"mes": "2026-06", "precio": 82.0}, {"mes": "2026-07", "precio": 100.0}]}
    pronostico = {"producto": "tomate", "unidad": "Caja", "modelo": "ingenuo",
                  "ultimo_dato_real": "2026-07", "ultimo_precio": 100.0,
                  "pronostico": [{"mes": "2026-08", "precio": 110.0, "lim_inf": 90.0, "lim_sup": 130.0}]}
    fig = historial_y_pronostico(historial, pronostico)
    banda, real, pron, union = fig.data
    assert list(real.y) == [82.0, 100.0]
    assert list(pron.x) == ["2026-08-01"] and list(pron.y) == [110.0]
    # La banda y la unión arrancan en el último dato real: no queda un hueco.
    assert list(union.x) == ["2026-07-01", "2026-08-01"]
    assert list(banda.y) == [100.0, 130.0, 90.0, 100.0]
    assert fig.layout.yaxis.title.text == "Quetzales por caja"


def test_marcas_eje_en_espanol():
    from graficas import marcas_eje
    vals, textos = marcas_eje("2024-07", "2026-10")
    assert textos[0] == "jul 2024" and textos[-1] == "oct 2026"
    vals, textos = marcas_eje("1998-01", "2026-10")
    assert textos == ["2000", "2005", "2010", "2015", "2020", "2025"]
    # Pocos meses (costo del menú): una marca por mes.
    assert marcas_eje("2026-07", "2026-10")[1] == ["jul 2026", "ago 2026", "sep 2026", "oct 2026"]


def test_grafica_escenario_y_menu():
    from graficas import costo_menu, escenario_vs_normal
    historial = {"producto": "papa", "unidad": "Quintal", "precios": [{"mes": "2026-07", "precio": 100.0}]}
    punto = {"mes": "2026-08", "precio": 100.0, "lim_inf": 90.0, "lim_sup": 110.0}
    impacto = {"base": [punto], "escenario": [{**punto, "precio": 150.0, "lim_inf": 135.0, "lim_sup": 165.0}]}
    nombres = [t.name for t in escenario_vs_normal(historial, impacto).data if t.showlegend is not False]
    assert nombres == ["Precio real", "Rango con el escenario", "Con el escenario", "Pronóstico normal"]

    menu = {"ultimo_dato_real": "2026-07", "costo_actual": 500.0,
            "meses": [{"mes": "2026-08", "costo": 520.0, "lim_inf": 480.0, "lim_sup": 560.0}]}
    fig = costo_menu(menu)
    linea = next(t for t in fig.data if t.name == "Costo esperado")
    assert list(linea.y) == [520.0]
    assert next(t for t in fig.data if t.name == "Con los últimos precios reales").y == (500.0,)


def test_parametros_de_escenario():
    import cliente
    assert cliente._parametros(None, None, 2, 1) == {}
    assert cliente._parametros("bloqueos-2023", None, 2, 3) == {"escenario": "bloqueos-2023", "desde": 3}
    assert cliente._parametros("personalizado", 0.2, 1, 1) == {
        "escenario": "personalizado", "desde": 1, "ajuste": 0.2, "duracion": 1}


def test_estado_ingesta_codifica_la_ejecucion(monkeypatch):
    import cliente

    class R:
        status_code, ok = 200, True

        def json(self):
            return {"estado": "en_curso"}

    pedidas = []
    monkeypatch.setattr(cliente.requests, "get", lambda url, **kw: pedidas.append(url) or R())
    cliente.estado_ingesta("scheduled__2026-12-10T12:00:00+00:00")
    # ":" y "+" van codificados para que el id llegue completo a la API.
    assert pedidas[0].endswith("/ingest/scheduled__2026-12-10T12%3A00%3A00%2B00%3A00")


def test_clave_de_ingesta(monkeypatch):
    import pytest

    import cliente

    class R:
        def __init__(self, codigo):
            self.status_code, self.ok = codigo, codigo < 400

        def json(self):
            return {"detail": "Falta la clave para actualizar los datos o no es correcta"}

    enviadas = []

    def post(url, json=None, timeout=None, headers=None):
        enviadas.append(headers)
        return R(401)

    monkeypatch.setattr(cliente.requests, "post", post)
    with pytest.raises(cliente.ClaveRequerida):
        cliente.ingestar()
    with pytest.raises(cliente.ClaveRequerida):
        cliente.cancelar_ingesta("api__20261206T150000", clave="secreta")
    assert enviadas == [None, {"Authorization": "Bearer secreta"}]


def test_delta_sin_cambio_no_parece_subida():
    from formato import delta_de_precio
    assert delta_de_precio(0.0) == {"delta": "sin cambio", "delta_color": "off", "delta_arrow": "off"}
    assert delta_de_precio(0.0004)["delta"] == "sin cambio"
    assert delta_de_precio(0.158) == {"delta": "+15.8 %", "delta_color": "inverse"}
    assert delta_de_precio(-0.094) == {"delta": "-9.4 %", "delta_color": "inverse"}
