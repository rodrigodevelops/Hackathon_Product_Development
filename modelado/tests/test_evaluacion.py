"""Pruebas de modelado.evaluacion con datos inventados (sin red ni base de datos)."""

import numpy as np
import pandas as pd
import pytest

from modelado import evaluacion as E
from modelado import features as F

EVENTOS_VACIO = pd.DataFrame(columns=["id", "nombre", "tipo", "desde", "hasta"])


def dataset(series: dict[str, list], desde="2010-01-01"):
    """Dataset del modelo a partir de precios mensuales; None = mes sin dato."""
    filas = []
    for pid, precios in series.items():
        fechas = pd.date_range(desde, periods=len(precios), freq="MS")
        filas.append(pd.DataFrame({"producto_id": pid, "grupo": "Vegetales", "fecha": fechas, "precio": precios}))
    precios = pd.concat(filas).dropna(subset=["precio"])
    return F.construir_dataset(precios=precios, eventos=EVENTOS_VACIO, con_lluvia=False).dataset


def ondulada(n, base=100.0):
    return [base + 10 * np.sin(i / 3) + i * 0.1 for i in range(n)]


class Espia(E.Ingenuo):
    """Ingenuo que guarda lo que recibe en cada entrenamiento."""
    nombre = "espia"

    def __init__(self):
        self.vistos = []

    def entrenar(self, datos):
        self.vistos.append(datos.copy())
        super().entrenar(datos)


def test_periodos_36_meses_de_prueba_y_24_si_la_serie_es_corta():
    d = dataset({"larga": ondulada(150), "corta": ondulada(80)})
    p = E.definir_periodos(d).set_index("producto_id")
    assert p.loc["larga", "meses_prueba"] == 36 and p.loc["corta", "meses_prueba"] == 24
    for pid, total in [("larga", 150), ("corta", 80)]:
        fila = p.loc[pid]
        assert fila["meses_validacion"] == 3
        assert fila["inicio_validacion"] == d[d["producto_id"] == pid]["fecha"].max() - pd.DateOffset(months=2)
        assert fila["fin_prueba"] == fila["inicio_validacion"] - pd.DateOffset(months=1)
        assert fila["meses_entrenamiento_inicial"] + fila["meses_prueba"] + 3 == total


def test_cada_entrenamiento_ve_solo_hasta_el_origen_y_nunca_la_validacion():
    d = dataset({"a": ondulada(120)})
    espia = Espia()
    res = E.evaluar_backtesting(espia, d, referencia=E.Ingenuo())
    inicio_val = res.periodos.loc[0, "inicio_validacion"]
    origenes = sorted(res.detalle["origen"].unique())
    assert len(espia.vistos) == len(origenes)
    largos = [len(v) for v in espia.vistos]
    assert largos == sorted(largos) and largos[0] < largos[-1]          # ventana expansiva
    for vistos, origen in zip(espia.vistos, origenes):
        assert vistos["fecha"].max() == origen
        assert vistos["fecha"].max() < inicio_val
        assert vistos["fecha"].min() == d["fecha"].min()                 # siempre desde el inicio


def test_todos_los_horizontes_cubren_los_mismos_meses_de_prueba():
    d = dataset({"a": ondulada(120)})
    res = E.evaluar_backtesting(E.Ingenuo(), d)
    p = res.periodos.iloc[0]
    meses = pd.date_range(p["inicio_prueba"], p["fin_prueba"], freq="MS")
    for h, g in res.detalle.groupby("horizonte"):
        assert list(g["fecha"]) == list(meses)
        assert (g["fecha"] == g["origen"] + pd.DateOffset(months=h)).all()


def test_ingenuo_repite_el_ultimo_precio_y_las_metricas_se_calculan_en_quetzales():
    precios = ondulada(120)
    d = dataset({"a": precios})
    res = E.evaluar_backtesting(E.Ingenuo(), d)
    det = res.detalle
    real = d.set_index("fecha")["precio"]
    assert np.allclose(det["pronostico"], real.loc[det["origen"]].to_numpy())
    assert np.allclose(det["real"], real.loc[det["fecha"]].to_numpy())
    h1 = det[det["horizonte"] == 1]
    esperado = (np.abs(h1["pronostico"] - h1["real"]) / h1["real"]).mean() * 100
    assert res.resumen["por_horizonte"].loc[1, "mape"] == pytest.approx(esperado)
    assert res.resumen["por_horizonte"].loc[1, "mae"] == pytest.approx(np.abs(h1["pronostico"] - h1["real"]).mean())
    assert (det["lim_inf"] <= det["pronostico"]).all() and (det["pronostico"] <= det["lim_sup"]).all()


class Perfecto:
    """Hace trampa a propósito: conoce el futuro. Sirve para probar las métricas."""
    nombre = "perfecto"

    def __init__(self, completo):
        self.completo = completo.set_index(["producto_id", "fecha"])["precio"]

    def entrenar(self, datos):
        pass

    def pronosticar(self, datos, horizonte):
        mes = datos["fecha"].max() + pd.DateOffset(months=horizonte)
        p = [self.completo.loc[(pid, mes)] for pid in datos["producto_id"].unique()]
        return pd.DataFrame({"producto_id": datos["producto_id"].unique(), "fecha": mes, "precio": p,
                             "lim_inf": np.array(p) * 0.9, "lim_sup": np.array(p) * 1.1})


def test_metricas_de_un_modelo_perfecto():
    d = dataset({"a": ondulada(120), "b": ondulada(120, base=50)})
    g = E.evaluar_backtesting(Perfecto(d), d).resumen["global"].iloc[0]
    assert g["mape"] == pytest.approx(0) and g["mae"] == pytest.approx(0)
    assert g["cobertura_80"] == 100 and g["mejora_vs_ingenuo_pct"] == pytest.approx(100)


def test_un_mes_interpolado_junto_al_origen_no_deja_ver_el_mes_siguiente():
    precios = ondulada(120)
    precios[100] = None                          # mes interpolado con el precio del mes 101
    d = dataset({"a": precios})
    origen = d["fecha"].min() + pd.DateOffset(months=100)
    hist = E.historia_hasta(d, origen)
    assert hist["fecha"].max() == origen
    assert pd.isna(hist.iloc[-1]["precio"]) and pd.isna(hist.iloc[-1]["log_precio"])
    siguiente = E.historia_hasta(d, origen + pd.DateOffset(months=1))
    assert siguiente.iloc[-2]["precio"] == pytest.approx(d.iloc[100]["precio"])   # un mes después ya se sabe


def test_los_meses_interpolados_no_se_evaluan():
    precios = ondulada(120)
    precios[110] = None
    res = E.evaluar_backtesting(E.Ingenuo(), dataset({"a": precios}))
    mes = pd.Timestamp("2010-01-01") + pd.DateOffset(months=110)
    filas = res.detalle[res.detalle["fecha"] == mes]
    assert len(filas) == 3 and not filas["evaluable"].any()
    assert res.resumen["por_horizonte"]["n"].eq(res.detalle["evaluable"].sum() / 3).all()


class Aleatorio:
    nombre = "aleatorio"
    semilla = None

    def entrenar(self, datos):
        self.rng = np.random.default_rng(self.semilla)

    def pronosticar(self, datos, horizonte):
        ult = datos.dropna(subset=["precio"]).groupby("producto_id").tail(1)
        p = ult["precio"].to_numpy() * (1 + self.rng.normal(0, 0.05, len(ult)))
        mes = datos["fecha"].max() + pd.DateOffset(months=horizonte)
        return pd.DataFrame({"producto_id": ult["producto_id"], "fecha": mes, "precio": p,
                             "lim_inf": p * 0.9, "lim_sup": p * 1.1})


def test_misma_semilla_mismo_resultado():
    d = dataset({"a": ondulada(100)})
    r1 = E.evaluar_backtesting(Aleatorio(), d).detalle
    r2 = E.evaluar_backtesting(Aleatorio(), d).detalle
    pd.testing.assert_frame_equal(r1, r2)


def test_validacion_final_solo_con_confirmacion():
    d = dataset({"a": ondulada(100)})
    with pytest.raises(RuntimeError):
        E.evaluar_validacion_final(E.Ingenuo(), d)
    v = E.evaluar_validacion_final(E.Ingenuo(), d, confirmar=True)
    assert list(v["horizonte"]) == [1, 2, 3] and v["fecha"].max() == d["fecha"].max()


def test_pronostico_invalido_se_rechaza():
    class Malo(Aleatorio):
        nombre = "malo"

        def pronosticar(self, datos, horizonte):
            p = super().pronosticar(datos, horizonte)
            p["lim_inf"], p["lim_sup"] = p["lim_sup"], p["lim_inf"]
            return p

    with pytest.raises(ValueError, match="inválidos"):
        E.evaluar_backtesting(Malo(), dataset({"a": ondulada(100)}))


def test_pronostico_sin_mes_o_con_otro_mes_se_rechaza():
    class SinMes(Aleatorio):
        nombre = "sin_mes"

        def pronosticar(self, datos, horizonte):
            return super().pronosticar(datos, horizonte).drop(columns="fecha")

    class OtroMes(Aleatorio):
        nombre = "otro_mes"

        def pronosticar(self, datos, horizonte):
            p = super().pronosticar(datos, horizonte)
            p["fecha"] = datos["fecha"].max()
            return p

    with pytest.raises(ValueError, match="no devolvió"):
        E.evaluar_backtesting(SinMes(), dataset({"a": ondulada(100)}))
    with pytest.raises(ValueError, match="mes distinto"):
        E.evaluar_backtesting(OtroMes(), dataset({"a": ondulada(100)}))


def test_guardar_resultados(tmp_path):
    res = E.evaluar_backtesting(E.Ingenuo(), dataset({"a": ondulada(100)}))
    carpeta = E.guardar_resultados(res, tmp_path)
    archivos = {p.name for p in carpeta.iterdir()}
    assert {"backtesting_detalle.csv", "metricas_global.csv", "metricas_por_horizonte.csv",
            "metricas_por_producto.csv", "periodos.csv", "config.json"} <= archivos
    leido = pd.read_csv(carpeta / "backtesting_detalle.csv")
    assert len(leido) == len(res.detalle)
    assert {"producto_id", "fecha", "horizonte", "real", "pronostico", "lim_inf", "lim_sup"} <= set(leido.columns)
