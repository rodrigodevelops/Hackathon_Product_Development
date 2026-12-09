"""Pruebas del servicio que llama la API (modelado/servicio_pronostico.py), sin MLflow."""

import threading
import time
from datetime import date

import pytest

from modelado import servicio_pronostico as SP


def serie(n: int, inicio: date = date(2015, 1, 1), precio: float = 100.0):
    return [(SP.sumar_meses(inicio, i), precio + i % 3) for i in range(n)]


def test_horizonte_de_1_a_3_meses():
    for m in (1, 2, 3):
        SP.validar_horizonte(m)
    for m in (0, 4, 6):
        with pytest.raises(SP.HorizonteInvalido, match="horizonte permitido: 1 a 3 meses"):
            SP.validar_horizonte(m)


def test_sin_datos_recientes():
    with pytest.raises(SP.SinDatosRecientes, match="no tiene precios"):
        SP.revisar_recientes("papa", [], date(2026, 7, 1))
    s = serie(60)                                   # hasta 2019-12
    with pytest.raises(SP.SinDatosRecientes, match="2019-12"):
        SP.revisar_recientes("papa", s, date(2026, 7, 1))
    SP.revisar_recientes("papa", s, SP.sumar_meses(s[-1][0], SP.MESES_SIN_DATO_MAX))   # justo en el límite


def test_dataset_desde_precios_como_al_entrenar():
    d = SP.dataset_desde_precios("papa", serie(80))
    assert len(d) == 80 and {"producto_id", "fecha", "precio", "imputado", "corregido"} <= set(d.columns)
    assert SP.dataset_desde_precios("papa", serie(20)) is None      # muy corta para el modelo


def test_sin_modelo_usa_el_ingenuo_con_confianza_baja():
    sp = SP.ServicioPronostico()
    sp._champion = lambda: (None, None)
    nombre, puntos = sp.pronosticar("papa", serie(80), 2)
    assert nombre == "ingenuo" and len(puntos) == 2 and SP.confianza_de(nombre) == "baja"
    assert puntos[0].fecha == SP.sumar_meses(serie(80)[-1][0], 1)
    assert sp.productos(["papa"]) == {"papa": {"confianza": "baja", "modelo": "ingenuo"}}


def test_la_revision_del_modelo_no_bloquea_las_peticiones(monkeypatch):
    monkeypatch.setattr(SP, "REVISAR_CADA_S", 300.0)
    sp = SP.ServicioPronostico()
    sp._modelo, sp._version, sp._origen = object(), "2", "mlflow"
    sp._revisado_en = time.monotonic() - 1000       # ya toca revisar
    termino = threading.Event()

    def lenta():
        time.sleep(1.0)                              # MLflow lento
        termino.set()
        return sp._modelo, sp._version
    monkeypatch.setattr(sp, "_revisar_alias", lenta)
    t = time.monotonic()
    assert sp._champion()[1] == "2"
    assert time.monotonic() - t < 0.5                # respondió con el modelo que ya tenía
    assert sp._champion()[1] == "2"                  # no lanza otra revisión mientras corre
    assert termino.wait(3)


def test_regla_y_alertas_vacias():
    r = SP.alertas([])
    assert r["alertas"] == [] and r["oportunidades"] == [] and r["regla"]["horizonte"] == 1
