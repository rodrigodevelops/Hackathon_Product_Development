"""Pruebas de las alertas, los escenarios y el contexto para el LLM (sin MLflow ni red)."""

import json
from datetime import date

import pandas as pd
import pytest

from modelado import alertas as A
from modelado import escenarios as ES
from modelado import explicacion as X


def fila(producto, actual, precio, inf=None, sup=None, confianza="normal"):
    return {"producto": producto, "mes": "2026-08", "precio_actual": actual, "precio": precio,
            "lim_inf": precio * 0.95 if inf is None else inf, "lim_sup": precio * 1.05 if sup is None else sup,
            "confianza": confianza}


# -- alertas -----------------------------------------------------------------------------------------------

def test_niveles_y_tipos():
    assert A.clasificar(100, 125, 110, 140, "normal", 0.10, 0.20)[:2] == ("alza", "alta")
    assert A.clasificar(100, 112, 100, 125, "normal", 0.10, 0.20)[:2] == ("alza", "media")
    assert A.clasificar(100, 105, 95, 115, "normal", 0.10, 0.20)[:2] == (None, None)
    assert A.clasificar(100, 85, 75, 95, "normal", 0.10, 0.20)[:2] == ("baja", "media")


def test_el_intervalo_que_preve_una_baja_fuerte_no_alerta():
    # Se espera +15 %, pero el límite inferior prevé una baja de 30 %.
    assert A.clasificar(100, 115, 70, 160, "normal", 0.10, 0.20)[0] is None
    assert A.clasificar(100, 115, 70, 160, "normal", 0.10, None)[0] == "alza"   # sin la condición


def test_nunca_alerta_productos_de_baja_confianza():
    filas = [fila("tomate", 100, 160, confianza="baja"), fila("papa", 100, 40, confianza="baja"),
             fila("frijol", 100, 130)]
    r = A.evaluar(filas, 0.10, 0.20)
    assert [a["producto"] for a in r["alertas"]] == ["frijol"]
    assert r["oportunidades"] == []
    assert all(a["confianza"] == "normal" for a in r["alertas"] + r["oportunidades"])


def test_ordenadas_de_mayor_a_menor_y_siempre_los_mismos_campos():
    r = A.evaluar([fila("a", 100, 112), fila("b", 100, 130), fila("c", 100, 120), fila("d", 100, 80)], 0.10, 0.20)
    assert [a["producto"] for a in r["alertas"]] == ["b", "c", "a"]
    assert [a["producto"] for a in r["oportunidades"]] == ["d"]
    assert all(list(a) == A.CAMPOS_ALERTA for a in r["alertas"] + r["oportunidades"])
    assert r["alertas"][0]["cambio_pct"] == 30.0 and r["alertas"][0]["horizonte"] == 1


def test_sin_alertas_devuelve_listas_vacias():
    assert A.evaluar([]) == {"alertas": [], "oportunidades": []}
    assert A.evaluar([fila("a", 100, 101)]) == {"alertas": [], "oportunidades": []}


def test_la_regla_calibrada_existe_y_es_coherente():
    r = A.regla()
    assert r["umbral"] in A.UMBRALES and r["horizonte"] == 1 and r["nivel_alto"] == 0.20
    cal = json.loads(A.CONFIG.read_text())["calibracion"]
    assert cal["alertas_mes_max"] <= A.MAX_ALERTAS_MES and cal["alertas_mes_promedio"] >= A.MIN_ALERTAS_MES
    assert "10 %" in A.descripcion() or "10%" in A.descripcion()


def test_medir_y_elegir_con_un_backtesting_inventado():
    d = pd.DataFrame({
        "origen": pd.to_datetime(["2024-01-01"] * 4 + ["2024-02-01"] * 4),
        "producto_id": list("abcd") * 2, "precio_actual": 100.0,
        "pronostico": [125, 112, 100, 90, 118, 100, 130, 95], "lim_inf": [110, 100, 90, 80, 100, 90, 115, 85],
        "lim_sup": 150.0, "confianza": "normal",
        "cambio_real": [0.20, 0.02, 0.0, -0.15, 0.12, 0.0, 0.30, 0.0]})
    m = A.medir(d, 0.10, 0.20)
    assert m["alertas"] == 4 and m["precision"] == pytest.approx(0.75) and m["sensibilidad"] == 1.0
    assert m["alertas_mes_promedio"] == 2 and m["alertas_mes_max"] == 2
    t = pd.DataFrame([A.medir(d, u, 0.20) for u in A.UMBRALES])
    assert t.loc[A.elegir(t), "precision"] == t["precision"].max()


# -- escenarios ----------------------------------------------------------------------------------------------

def _serie(cambio_evento: float) -> list[tuple[date, float]]:
    """Precio estable de 2015 a 2024, con un cambio en octubre de 2023 (los bloqueos)."""
    out = []
    for i in range(120):
        f = date(2015 + i // 12, i % 12 + 1, 1)
        out.append((f, 100.0 * (1 + cambio_evento) if f == date(2023, 10, 1) else 100.0 + (i % 3)))
    return out


BASE = {"precio": 200.0, "lim_inf": 180.0, "lim_sup": 230.0}
BLOQUEOS = (date(2023, 10, 2), date(2023, 10, 20))


def test_escenario_sin_cambios_da_el_pronostico_base():
    r = ES.aplicar("papa", "bloqueos-2023", 1, BASE, _serie(0.0), *BLOQUEOS, "2026-08")
    assert r["con_escenario"] == r["base"] == BASE
    assert r["diferencia_q"] == 0 and r["diferencia_pct"] == 0


def test_escenario_que_sube_se_aplica_con_confianza_baja():
    r = ES.aplicar("papa", "bloqueos-2023", 1, BASE, _serie(0.40), *BLOQUEOS, "2026-08")
    assert r["revision"]["direccion_ok"] is True and r["revision"]["mostrar"] is True
    assert r["revision"]["senal"] == "clara"
    assert r["con_escenario"]["precio"] > BASE["precio"] and r["diferencia_pct"] > 30
    assert r["diferencia_q"] == pytest.approx(r["con_escenario"]["precio"] - BASE["precio"])
    assert r["confianza"] == "baja" and r["advertencia"] == ES.ADVERTENCIA
    assert list(r) == ES.CAMPOS


def test_escenario_que_baja_contra_lo_esperado_no_se_muestra():
    r = ES.aplicar("tomate", "bloqueos-2023", 1, BASE, _serie(-0.30), *BLOQUEOS, "2026-08")
    assert r["revision"]["direccion_ok"] is False and r["revision"]["mostrar"] is False
    assert r["con_escenario"] == BASE and r["revision"]["motivo"]
    assert list(r) == ES.CAMPOS


def test_escenario_sin_direccion_si_acepta_bajas():
    r = ES.aplicar("tomate", "covid-2020", 1, BASE, _serie(-0.30), *BLOQUEOS, "2026-08")
    assert r["revision"]["direccion_ok"] is None and r["con_escenario"]["precio"] < BASE["precio"]


def test_escenario_sin_precios_antes_del_evento():
    serie = [(f, p) for f, p in _serie(0.4) if f >= date(2023, 10, 1)]
    r = ES.aplicar("papa", "bloqueos-2023", 1, BASE, serie, *BLOQUEOS, "2026-08")
    assert r["revision"]["mostrar"] is False and r["con_escenario"] == BASE


def test_los_escenarios_ofrecidos_existen_en_eventos_yml():
    assert set(ES.ESCENARIOS) <= set(ES.eventos())


# -- contexto para el LLM ------------------------------------------------------------------------------------

def test_agrupar_variables_shap():
    c = {"cambio_1": 0.02, "cambio_2": 0.01, "cambio_estacional": 0.058, "mes_objetivo": -0.03,
         "lluvia_objetivo": 0.0, "volatilidad_12": 0.001, "producto_id": 0.0}
    v = X.agrupar(c)
    assert [x["variable"] for x in v][:3] == ["estacionalidad", "tendencia reciente", "mes del año"]
    assert v[0]["efecto_pct"] == 6.0 and v[2]["efecto_pct"] == -3.0
    assert all(set(x) == {"variable", "descripcion", "efecto_pct"} for x in v)


def test_comparacion_historica():
    hist = [(date(a, 8, 1), p) for a, p in [(2022, 100.0), (2023, 120.0), (2024, 140.0), (2025, 160.0)]]
    c = X.comparacion_historica(hist, "2026-08")
    assert c["precio_mismo_mes_anio_pasado"] == 160.0 and c["mes_anio_pasado"] == "2025-08"
    assert c["promedio_mismo_mes_3_anios"] == 140.0 and c["anios_promedio"] == [2023, 2024, 2025]
    vacia = X.comparacion_historica([], "2026-08")
    assert vacia["precio_mismo_mes_anio_pasado"] is None and vacia["promedio_mismo_mes_3_anios"] is None


def test_confianza():
    assert X.confianza(9.2, 12.0, 1)["nivel"] == "alta"
    assert "9.2 %" in X.confianza(9.2, 12.0, 1)["texto"] and "29 %" in X.confianza(28.6, 31.8, 1)["texto"]
    assert X.confianza(18.0, 20.0, 1)["nivel"] == "media"
    assert X.confianza(5.0, 4.0, 1, baja=True)["nivel"] == "baja"
    assert X.confianza(None, None, 1)["nivel"] == "baja"
