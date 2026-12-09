"""Pruebas de los modelos de modelado/modelos con datos inventados (sin red ni base de datos)."""

import numpy as np
import pandas as pd
import pytest

from modelado import evaluacion as E
from modelado import features as F
from modelado.modelos import ORDEN, crear
from modelado.modelos.base import COLUMNAS_SALIDA
from modelado.tests.conftest import con_librerias, requiere

EVENTOS_VACIO = pd.DataFrame(columns=["id", "nombre", "tipo", "desde", "hasta"])
pytestmark = pytest.mark.filterwarnings("ignore:The inplace keyword")   # aviso interno de Prophet


def dataset(n=96, productos=("a", "b")):
    """Precios con tendencia suave, estacionalidad anual y algo de ruido, para cada producto."""
    rng = np.random.default_rng(0)
    filas = []
    for i, pid in enumerate(productos):
        t = np.arange(n)
        precio = (50 + 30 * i) * np.exp(0.002 * t + 0.15 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.03, n))
        filas.append(pd.DataFrame({"producto_id": pid, "grupo": "Vegetales",
                                   "fecha": pd.date_range("2015-01-01", periods=n, freq="MS"), "precio": precio}))
    return F.construir_dataset(precios=pd.concat(filas), eventos=EVENTOS_VACIO, con_lluvia=False).dataset


@pytest.fixture(scope="module")
def datos():
    return dataset()


@pytest.mark.parametrize("nombre", con_librerias(ORDEN))
def test_todos_los_modelos_cumplen_la_interfaz(nombre, datos):
    modelo = crear(nombre)
    E.fijar_semilla(E.SEMILLA, modelo)
    modelo.entrenar(datos.copy())
    origen = datos["fecha"].max()
    for h in (1, 2, 3):
        p = modelo.pronosticar(datos.copy(), h)
        assert list(p.columns) == COLUMNAS_SALIDA
        assert sorted(p["producto_id"]) == ["a", "b"]
        assert (pd.to_datetime(p["fecha"]) == origen + pd.DateOffset(months=h)).all()
        assert np.isfinite(p[["precio", "lim_inf", "lim_sup"]]).all().all()
        assert (p["lim_inf"] <= p["lim_sup"]).all() and (p["precio"] > 0).all()
        # pronósticos razonables: cerca del nivel de la serie inventada
        ultimo = datos.groupby("producto_id")["precio"].last()
        ratio = p.set_index("producto_id")["precio"] / ultimo
        assert ratio.between(0.6, 1.6).all(), (nombre, ratio)


def test_sarima_busca_los_ordenes_una_sola_vez(datos, monkeypatch):
    requiere("sarima")
    from modelado.modelos.sarima import Sarima

    m = Sarima()
    llamadas = []
    original = m._buscar_ordenes
    monkeypatch.setattr(m, "_buscar_ordenes", lambda y: llamadas.append(1) or original(y))
    for meses in (0, 1, 2):
        m.entrenar(datos[datos["fecha"] <= datos["fecha"].max() - pd.DateOffset(months=2 - meses)].copy())
    assert len(llamadas) == 2                       # una por producto, no una por origen
    assert set(m.ordenes) == {"a", "b"}


def test_sarima_usa_el_ingenuo_estacional_si_falla_y_lo_registra(datos, monkeypatch):
    requiere("sarima")
    from modelado.modelos.ingenuo_estacional import IngenuoEstacional
    from modelado.modelos.sarima import Sarima

    m = Sarima()

    def falla(pid, y, ordenes):
        if pid == "a":
            raise RuntimeError("el ajuste no convergió")
        return original(pid, y, ordenes)

    original = m._ajustar
    monkeypatch.setattr(m, "_ajustar", falla)
    m.entrenar(datos.copy())
    p = m.pronosticar(datos.copy(), 1).set_index("producto_id")
    est = IngenuoEstacional()
    est.entrenar(datos.copy())
    e = est.pronosticar(datos.copy(), 1).set_index("producto_id")
    assert p.loc["a", "precio"] == pytest.approx(e.loc["a", "precio"])
    assert p.loc["b", "precio"] != pytest.approx(e.loc["b", "precio"])
    fallos = m.diagnostico()["fallos"]
    assert list(fallos["producto_id"]) == ["a"] and "convergió" in fallos.loc[0, "motivo"]


def test_prophet_elige_la_escala_una_vez_entre_las_permitidas(datos):
    requiere("prophet")
    from modelado.modelos.prophet_producto import ESCALAS, ProphetProducto

    m = ProphetProducto()
    m.entrenar(datos[datos["fecha"] <= datos["fecha"].max() - pd.DateOffset(months=1)].copy())
    elegida = dict(m.escala)
    m.entrenar(datos.copy())
    assert m.escala == elegida and set(elegida.values()) <= set(ESCALAS)
    ajuste = m.diagnostico()["ajuste_escala"]
    assert len(ajuste) == 2 * len(ESCALAS)          # cada escala probada una vez por producto


def test_lightgbm_las_variables_de_un_mes_no_dependen_de_meses_posteriores(datos):
    from modelado.modelos.lightgbm_global import LightGBMGlobal

    m = LightGBMGlobal("eventos")
    m._productos = ["a", "b"]
    corte = datos["fecha"].min() + pd.DateOffset(months=60)
    cambiado = datos.copy()
    despues = cambiado["fecha"] > corte
    cambiado.loc[despues, "precio"] *= 3                       # el futuro cambia mucho
    t1, t2 = m.tabla(datos), m.tabla(cambiado)
    antes = t1["fecha"] <= corte
    for h in (1, 2, 3):
        pd.testing.assert_frame_equal(m._x(t1, h)[antes], m._x(t2, h)[antes])


def test_lightgbm_objetivo_es_el_cambio_logaritmico(datos):
    from modelado.modelos.lightgbm_global import LightGBMGlobal

    m = LightGBMGlobal()
    t = m.tabla(datos)
    g = t[t["producto_id"] == "a"].reset_index(drop=True)
    objetivo = g["log_real"].shift(-2) - g["nivel"]
    precio = datos[datos["producto_id"] == "a"]["precio"].to_numpy()
    assert objetivo.iloc[10] == pytest.approx(np.log(precio[12]) - np.log(precio[10]))


def test_lightgbm_misma_semilla_mismo_resultado(datos):
    r = []
    for _ in range(2):
        m = crear("lightgbm")
        E.fijar_semilla(E.SEMILLA, m)
        m.entrenar(datos.copy())
        r.append(m.pronosticar(datos.copy(), 2))
    pd.testing.assert_frame_equal(r[0], r[1])


def test_modelo_desconocido():
    with pytest.raises(ValueError, match="desconocido"):
        crear("xgboost")


def test_criterio_de_eleccion_en_orden():
    from modelado.elegir import elegir

    t = pd.DataFrame({"mape": [23.0, 19.0, 18.8, 18.7, 18.75, 25.0],
                      "cobertura_80": [73, 76, 75, 75, 70, 57],
                      "mejora_vs_ingenuo_pct": [0, 17, 18, 19, 18.5, -5]},
                     index=["ingenuo", "sarima", "lightgbm", "lightgbm_eventos", "lightgbm_externas", "prophet"])
    g, pasos = elegir(t)
    assert g == "lightgbm"                                            # 3: empate en 1 y 2, el más simple
    assert pasos.loc["sarima", "paso"].startswith("1")                # MAPE más alto
    assert pasos.loc["lightgbm_externas", "paso"].startswith("2")     # cobertura más lejos de 80 %
    assert pasos.loc["prophet", "paso"] == "no mejora al ingenuo"
    t.loc["lightgbm_eventos", "cobertura_80"] = 79                    # ahora la cobertura decide
    assert elegir(t)[0] == "lightgbm_eventos"
    assert elegir(t.loc[["ingenuo", "prophet"]])[0] is None


def test_baja_confianza_si_ningun_modelo_le_gana_al_ingenuo():
    from modelado.elegir import confianza_por_producto

    porp = pd.DataFrame({"ingenuo": [1.0, 10.0, 10.0], "ingenuo_estacional": [0.5, 12, 12],
                         "sarima": [1.2, 8.0, 11.0], "lightgbm": [1.1, 9.0, 9.0]}, index=["arroz", "papa", "tomate"])
    c = confianza_por_producto(porp, "lightgbm")
    assert c.loc["arroz", "confianza"] == "baja"                      # el estacional no cuenta como modelo
    assert c.loc["papa", "confianza"] == "normal" and c.loc["tomate", "confianza"] == "normal"
    assert c.loc["papa", "mejor_modelo"] == "sarima"


def test_el_afinado_no_ve_la_prueba_ni_la_validacion():
    from modelado.afinar import datos_de_afinado

    d = dataset(n=200)                                   # ambas terminan el mismo mes, como en el MAGA
    d = d[(d["producto_id"] == "a") | (d["fecha"] >= d["fecha"].min() + pd.DateOffset(months=120))]
    p = E.definir_periodos(d)
    a = datos_de_afinado(d)
    assert a["fecha"].max() < p["inicio_prueba"].min()
    assert set(a["producto_id"]) == {"a"}               # "b" no tiene historia suficiente antes


def test_validacion_final_se_aplica_una_sola_vez(datos, tmp_path):
    from modelado.elegir import validar

    class Contador(E.Ingenuo):
        nombre = "contador"
        veces = 0

        def entrenar(self, d):
            Contador.veces += 1
            super().entrenar(d)

    v1 = validar(Contador(), datos, destino=tmp_path)
    v2 = validar(Contador(), datos, destino=tmp_path)
    assert Contador.veces == 1 and len(v1) == len(v2) == 6
