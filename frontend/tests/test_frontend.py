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
