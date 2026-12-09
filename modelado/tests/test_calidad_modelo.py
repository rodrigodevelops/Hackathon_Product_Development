"""Las garantías del modelo en un solo lugar, con datos inventados (sin MLflow ni red):

    sin fuga            ninguna variable de un mes usa información de ese mes o posterior
    formato             los pronósticos siempre tienen los mismos campos y tipos
    coherencia          lim_inf <= precio <= lim_sup, y precios siempre positivos
    reproducibilidad    el mismo dataset y la misma semilla dan el mismo resultado
    escenarios          sin cambios, el escenario da lo mismo que el pronóstico base

Otras pruebas de lo mismo, más puntuales, están en test_features.py, test_modelos.py, test_evaluacion.py y
test_alertas_escenarios.py. Correr dentro del contenedor: ver modelado/README.md.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from modelado import escenarios as ES
from modelado import evaluacion as E
from modelado import features as F
from modelado import servicio_pronostico as SP
from modelado.modelos import ORDEN, crear
from modelado.modelos.base import COLUMNAS_SALIDA
from modelado.modelos.lightgbm_global import LightGBMGlobal
from modelado.tests.conftest import con_librerias
from modelado.tests.test_modelos import EVENTOS_VACIO, dataset

pytestmark = pytest.mark.filterwarnings("ignore:The inplace keyword")   # aviso interno de Prophet
PREDICTORES = [f"lag_{k}" for k in F.REZAGOS] + ["media_movil_3", "mes", "trimestre", "epoca_lluvia"]


@pytest.fixture(scope="module")
def datos():
    return dataset()


@pytest.fixture(scope="module")
def lgbm(datos):
    m = LightGBMGlobal(nivel_calibracion=0.85, nombre="lightgbm_afinado")
    E.fijar_semilla(E.SEMILLA, m)
    m.entrenar(datos.copy())
    return m


def precios_de(d: pd.DataFrame) -> pd.DataFrame:
    return d[["producto_id", "grupo", "fecha", "precio"]].copy()


# -- sin fuga ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("corte", [30, 61, 95])
def test_sin_fuga_las_variables_de_un_mes_no_cambian_si_cambia_ese_mes_o_despues(datos, corte):
    """Se cambian todos los precios desde el mes `corte`: las variables predictoras de ese mes (y de antes)
    deben quedar iguales, porque solo pueden usar meses anteriores."""
    p = precios_de(datos)
    fechas = sorted(p["fecha"].unique())
    otro = p.copy()
    futuro = otro["fecha"] >= fechas[corte]
    otro.loc[futuro, "precio"] *= np.linspace(3, 0.2, futuro.sum())
    d1 = F.construir_dataset(precios=p, eventos=EVENTOS_VACIO, con_lluvia=False).dataset
    d2 = F.construir_dataset(precios=otro, eventos=EVENTOS_VACIO, con_lluvia=False).dataset
    hasta = d1["fecha"] <= fechas[corte]
    pd.testing.assert_frame_equal(d1.loc[hasta, PREDICTORES].reset_index(drop=True),
                                  d2.loc[hasta, PREDICTORES].reset_index(drop=True))


def test_sin_fuga_el_modelo_pronostica_igual_sin_los_meses_futuros(datos, lgbm):
    """El pronóstico desde el origen t es el mismo con o sin los datos posteriores a t."""
    t = sorted(datos["fecha"].unique())[-10]
    hasta_t = datos[datos["fecha"] <= t]
    for h in (1, 2, 3):
        a = lgbm.pronosticar(hasta_t.copy(), h)
        tabla = lgbm.tabla(datos)
        b = tabla[tabla["fecha"] == t]
        assert len(a) == len(b) == datos["producto_id"].nunique()
        # Las variables del mes t calculadas con todo el dataset y solo hasta t son las mismas.
        x_todo = lgbm._x(tabla, h)[tabla["fecha"] == t].reset_index(drop=True)
        corta = lgbm.tabla(hasta_t)
        x_corto = lgbm._x(corta, h)[corta["fecha"] == t].reset_index(drop=True)
        pd.testing.assert_frame_equal(x_todo, x_corto)


# -- formato -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("nombre", ["ingenuo", "ingenuo_estacional", "lightgbm", "lightgbm_afinado"])
def test_formato_mismos_campos_y_tipos(nombre, datos):
    m = crear(nombre)
    E.fijar_semilla(E.SEMILLA, m)
    m.entrenar(datos.copy())
    for h in (1, 2, 3):
        p = m.pronosticar(datos.copy(), h)
        assert list(p.columns) == COLUMNAS_SALIDA
        assert p["producto_id"].map(type).eq(str).all()
        assert pd.api.types.is_datetime64_any_dtype(pd.to_datetime(p["fecha"]))
        assert (pd.to_datetime(p["fecha"]).dt.day == 1).all()
        assert all(p[c].dtype == np.float64 for c in ("precio", "lim_inf", "lim_sup"))
        assert set(p["producto_id"]) == set(datos["producto_id"])


def test_formato_del_servicio_para_la_api(datos):
    """Lo que recibe la API: puntos con fecha (día 1), y precio y límites como float con 2 decimales."""
    a = datos[datos["producto_id"] == "a"]
    hist = [(f.date(), float(p)) for f, p in zip(a["fecha"], a["precio"])]
    sp = SP.ServicioPronostico()
    sp._champion = lambda: (None, None)            # sin modelo: el ingenuo, con el mismo formato
    nombre, puntos = sp.pronosticar("a", hist, 3)
    assert nombre == SP.INGENUO and len(puntos) == 3
    for i, pt in enumerate(puntos, start=1):
        assert isinstance(pt, SP.Punto) and pt.fecha == SP.sumar_meses(hist[-1][0], i)
        assert all(isinstance(v, float) and round(v, 2) == v for v in (pt.precio, pt.lim_inf, pt.lim_sup))


# -- coherencia ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("nombre", con_librerias(ORDEN))
def test_coherencia_precios_positivos_e_intervalo_ordenado(nombre, datos):
    m = crear(nombre)
    E.fijar_semilla(E.SEMILLA, m)
    m.entrenar(datos.copy())
    for h in (1, 2, 3):
        p = m.pronosticar(datos.copy(), h)
        assert (p[["precio", "lim_inf", "lim_sup"]] > 0).all().all()
        assert np.isfinite(p[["precio", "lim_inf", "lim_sup"]].to_numpy()).all()
        assert (p["lim_inf"] <= p["lim_sup"]).all()


def test_coherencia_el_modelo_final_contiene_su_pronostico(datos, lgbm):
    """El modelo que se sirve (LightGBM) siempre da lim_inf <= precio <= lim_sup, en cada origen."""
    for t in sorted(datos["fecha"].unique())[-24:]:
        historia = datos[datos["fecha"] <= t]
        for h in (1, 2, 3):
            p = lgbm.pronosticar(historia.copy(), h)
            assert (p["lim_inf"] <= p["precio"]).all() and (p["precio"] <= p["lim_sup"]).all(), (t, h, p)


def test_coherencia_aunque_la_mediana_quede_fuera_de_los_cuantiles(datos, lgbm):
    """Si la mediana y los cuantiles se cruzan, el intervalo se extiende hasta el precio."""
    import copy

    m = copy.deepcopy(lgbm)
    m.calibracion = {h: -5.0 for h in m.horizontes}      # angosta el intervalo hasta cruzarlo
    p = m.pronosticar(datos.copy(), 1)
    assert ((p["lim_inf"] <= p["precio"]) & (p["precio"] <= p["lim_sup"])).all()
    pt = SP.coherente(date(2026, 8, 1), 100.0, 104.0, 120.0)      # el servicio también lo corrige
    assert pt.lim_inf == 100.0 <= pt.precio <= pt.lim_sup == 120.0


# -- reproducibilidad ----------------------------------------------------------------------------------

def test_reproducible_mismo_dataset_y_semilla_mismo_resultado(datos):
    periodos = E.definir_periodos(datos, meses_prueba=6, meses_prueba_corta=6, meses_validacion=0,
                                  min_entrenamiento=0)
    r1 = E.evaluar_backtesting(LightGBMGlobal(parametros={"n_estimators": 50}), datos, periodos=periodos)
    r2 = E.evaluar_backtesting(LightGBMGlobal(parametros={"n_estimators": 50}), datos, periodos=periodos)
    pd.testing.assert_frame_equal(r1.detalle, r2.detalle)
    pd.testing.assert_frame_equal(r1.resumen["global"], r2.resumen["global"])


def test_reproducible_el_dataset_es_el_mismo(datos):
    p = precios_de(datos)
    a = F.construir_dataset(precios=p, eventos=EVENTOS_VACIO, con_lluvia=False).dataset
    b = F.construir_dataset(precios=p.sample(frac=1, random_state=1), eventos=EVENTOS_VACIO,
                            con_lluvia=False).dataset
    pd.testing.assert_frame_equal(a, b)


# -- escenarios ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("escenario", list(ES.ESCENARIOS))
def test_escenario_sin_cambios_da_lo_mismo_que_el_pronostico_base(escenario):
    """Con una historia sin desvíos durante el evento, el escenario no cambia nada en ningún horizonte."""
    inicio, fin = ES.eventos()[escenario]
    plana = [(SP.sumar_meses(date(2010, 1, 1), i), 100.0) for i in range(12 * 16)]
    for h in (1, 2, 3):
        base = {"precio": 200.0 + h, "lim_inf": 180.0, "lim_sup": 230.0}
        r = ES.aplicar("papa", escenario, h, base, plana, inicio, fin, "2026-08")
        assert r["con_escenario"] == r["base"] == base
        assert r["diferencia_q"] == 0 and r["diferencia_pct"] == 0
