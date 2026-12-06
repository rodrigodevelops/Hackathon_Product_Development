"""Pruebas de modelado.features con datos inventados (sin red ni base de datos)."""

import numpy as np
import pandas as pd
import pytest

from modelado import features as F

EVENTOS_VACIO = pd.DataFrame(columns=["id", "nombre", "tipo", "desde", "hasta"])


def serie(pid, precios, desde="2010-01-01", grupo="Vegetales"):
    """Precios mensuales seguidos; None = mes sin dato (la fila no existe, como en el MAGA)."""
    fechas = pd.date_range(desde, periods=len(precios), freq="MS")
    d = pd.DataFrame({"producto_id": pid, "grupo": grupo, "fecha": fechas, "precio": precios})
    return d.dropna(subset=["precio"]).reset_index(drop=True)


def construir(precios, eventos=EVENTOS_VACIO, **kw):
    return F.construir_dataset(precios=precios, eventos=eventos, con_lluvia=False, **kw)


def test_calendario_completo_deja_los_meses_faltantes_vacios():
    df = F.calendario_completo(serie("a", [10, None, None, 13]))
    assert len(df) == 4
    assert df["precio"].isna().tolist() == [False, True, True, False]


def test_huecos_cortos_se_interpolan_y_se_marcan():
    precios = [10.0] * 30 + [None, None] + [16.0] * 40
    res = construir(serie("a", precios))
    d = res.dataset
    assert len(d) == 72
    assert d["imputado"].sum() == 2
    assert d.loc[d["imputado"], "precio"].round(2).tolist() == [12.0, 14.0]
    assert res.series.loc[0, "estado"] == "completo"


def test_hueco_largo_recorta_la_serie():
    precios = [10.0] * 20 + [None] * 3 + [11.0] * 70
    res = construir(serie("a", precios))
    d = res.dataset
    assert len(d) == 70
    assert d["fecha"].min() == pd.Timestamp("2010-01-01") + pd.DateOffset(months=23)
    assert not d["imputado"].any()
    assert res.series.loc[0, "estado"] == "recortado"


def test_serie_corta_despues_del_recorte_se_descarta():
    precios_a = [10.0] * 80 + [None] * 5 + [11.0] * 20
    precios_b = [5.0] * 80
    res = construir(pd.concat([serie("a", precios_a), serie("b", precios_b)]))
    assert set(res.dataset["producto_id"]) == {"b"}
    assert res.series.set_index("producto_id").loc["a", "estado"].startswith("descartado")


def test_pico_aislado_se_corrige_y_queda_registrado():
    precios = [64.0] * 30 + [7.0] + [68.0] * 40
    res = construir(serie("a", precios))
    c = res.correcciones
    assert len(c) == 1
    assert c.loc[0, "valor_original"] == 7.0
    assert c.loc[0, "valor_corregido"] == 66.0
    fila = res.dataset[res.dataset["fecha"] == c.loc[0, "fecha"]].iloc[0]
    assert fila["precio"] == 66.0 and fila["corregido"]


def test_pico_durante_un_evento_no_se_toca():
    precios = [64.0] * 30 + [300.0] + [68.0] * 40
    mes_pico = pd.Timestamp("2010-01-01") + pd.DateOffset(months=30)
    eventos = pd.DataFrame([{"id": "x", "nombre": "x", "tipo": "social", "desde": mes_pico, "hasta": mes_pico}])
    res = construir(serie("a", precios), eventos=eventos)
    assert res.correcciones.empty
    fila = res.dataset[res.dataset["fecha"] == mes_pico].iloc[0]
    assert fila["precio"] == 300.0 and fila["evento_social"] == 1 and fila["evento_clima"] == 0


def test_rezagos_por_producto_sin_mezclar():
    a = serie("a", list(np.arange(1, 81, dtype=float)))
    b = serie("b", list(np.arange(1001, 1081, dtype=float)))
    d = construir(pd.concat([b, a])).dataset
    for pid, g in d.groupby("producto_id"):
        g = g.reset_index(drop=True)
        assert g["lag_1"].isna().sum() == 1 and g["lag_12"].isna().sum() == 12
        assert np.allclose(g["lag_1"].iloc[1:], g["log_precio"].iloc[:-1])
        assert np.allclose(g["lag_12"].iloc[12:], g["log_precio"].iloc[:-12])
    primera_b = d[d["producto_id"] == "b"].iloc[0]
    assert pd.isna(primera_b["lag_1"])          # no toma el último mes del producto "a"


def test_media_movil_usa_solo_meses_pasados():
    d = construir(serie("a", list(np.arange(1, 81, dtype=float)))).dataset
    fila = d.iloc[10]
    esperado = np.log([8.0, 9.0, 10.0]).mean()   # meses 8, 9 y 10; la fila 10 es el mes 11
    assert fila["media_movil_3"] == pytest.approx(esperado)


def test_sin_fuga_cambiar_el_futuro_no_cambia_las_variables_del_pasado():
    base = [10.0 + i % 7 for i in range(80)]
    precios = base[:40] + [None] + base[41:]           # un mes interpolado en la posición 40
    d1 = construir(serie("a", precios)).dataset
    cambiado = list(precios)
    cambiado[41] = 99.0                                 # cambia el mes siguiente al interpolado
    d2 = construir(serie("a", cambiado)).dataset
    predictores = [f"lag_{k}" for k in F.REZAGOS] + ["media_movil_3"]
    # En el mes 41 (y antes) ninguna variable predictora puede depender del precio del mes 41.
    pd.testing.assert_frame_equal(d1.loc[:41, predictores], d2.loc[:41, predictores])


def test_epoca_lluvia_mayo_a_octubre():
    d = construir(serie("a", [10.0] * 72)).dataset
    por_mes = d.groupby("mes")["epoca_lluvia"].first()
    assert por_mes.loc[[5, 6, 7, 8, 9, 10]].eq(1).all()
    assert por_mes.loc[[11, 12, 1, 2, 3, 4]].eq(0).all()


def test_filas_para_entrenar_quita_las_primeras_sin_rellenar():
    d = construir(serie("a", [10.0] * 72)).dataset
    entrenar = F.filas_para_entrenar(d)
    assert len(entrenar) == 72 - 12
    assert entrenar["fecha"].min() == d["fecha"].min() + pd.DateOffset(months=12)


def test_anomalia_de_lluvia_usa_solo_anos_anteriores():
    fechas = pd.date_range("2000-01-01", "2003-12-01", freq="MS")
    ll = pd.DataFrame({"region": "granos", "fecha": fechas, "lluvia_mm": 100.0})
    ll.loc[ll["fecha"] == "2003-06-01", "lluvia_mm"] = 400.0   # un año muy lluvioso al final
    a = F.anomalia_lluvia(ll).set_index("fecha")["lluvia_anom_mm"]
    assert pd.isna(a.loc["2000-06-01"])         # el primer año no tiene con qué compararse
    assert a.loc["2002-06-01"] == 0             # no ve el 2003
    assert a.loc["2003-06-01"] == 300


def test_lluvia_entra_con_rezago_y_por_region():
    fechas = pd.date_range("2008-01-01", "2016-12-01", freq="MS")
    ll = pd.DataFrame({"region": "granos", "fecha": fechas, "lluvia_mm": 100.0})
    ll.loc[ll["fecha"] == "2012-06-01", "lluvia_mm"] = 300.0
    res = F.construir_dataset(precios=pd.concat([serie("a", [10.0] * 72), serie("b", [5.0] * 72)]),
                              eventos=EVENTOS_VACIO, lluvia=ll, regiones={"a": "granos"})
    d = res.dataset.set_index(["producto_id", "fecha"])
    assert d.loc[("a", pd.Timestamp("2012-07-01")), "lluvia_anom_lag_1"] == 200
    assert d.loc[("a", pd.Timestamp("2012-06-01")), "lluvia_anom_lag_1"] == 0
    assert d.loc[("a", pd.Timestamp("2012-09-01")), "lluvia_anom_lag_3"] == 200
    assert d.loc["b", "lluvia_anom_lag_1"].isna().all()   # sin región: sin lluvia


def test_diccionario_cubre_todas_las_columnas():
    assert list(F.diccionario()["nombre"]) == F.COLUMNAS
