"""Pruebas del registro en MLflow, de los grupos de variables y del pyfunc de la API.

Usan un MLflow local en una carpeta temporal (SQLite), sin servidor ni red.
"""

import json

import numpy as np
import pandas as pd
import pytest

from modelado import evaluacion as E
from modelado import seguimiento
from modelado.modelos.ingenuo import Ingenuo
from modelado.modelos.lightgbm_global import GRUPOS, GRUPOS_BASE, LLUVIA, EVENTOS, LightGBMGlobal
from modelado.tests.test_modelos import dataset

mlflow = pytest.importorskip("mlflow")


@pytest.fixture(scope="module")
def datos():
    return dataset()


@pytest.fixture
def mlflow_local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                       # los artefactos quedan en tmp_path/mlruns
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    yield tmp_path
    mlflow.set_tracking_uri(None)


def test_evaluar_backtesting_registra_la_corrida(datos, mlflow_local):
    res = E.evaluar_backtesting(Ingenuo(), datos, nombre_corrida="ingenuo", experimento="pronostico-modelos",
                                etiquetas={"etapa": "línea base"})
    assert res.run_id
    run = mlflow.get_run(res.run_id)
    p, m, t = run.data.params, run.data.metrics, run.data.tags
    assert t["mlflow.runName"] == "ingenuo" and t["etapa"] == "línea base" and t["familia"] == "ingenuo"
    for k in ("modelo", "variables", "horizontes", "semilla", "entrenamiento_desde", "prueba_desde",
              "prueba_hasta", "validacion_desde", "dataset_version", "dvc_procesado_md5", "git_commit"):
        assert k in p, k
    assert p["horizontes"] == "1,2,3" and p["semilla"] == "42" and p["variables"] == "precio"
    assert m["mape"] == pytest.approx(res.resumen["global"].iloc[0]["mape"])
    for k in ("mape_h1", "mape_h3", "cobertura_80", "mejora_vs_ingenuo_pct", "producto/a/mape", "producto/b/mape"):
        assert k in m, k
    artefactos = {a.path for d in ("backtesting", "graficas") for a in mlflow.MlflowClient().list_artifacts(res.run_id, d)}
    assert {"backtesting/metricas_global.csv", "backtesting/backtesting_detalle.csv", "backtesting/config.json",
            "graficas/mape_por_producto.png"} <= artefactos
    assert run.inputs.dataset_inputs, "el dataset debe quedar como entrada de la corrida"


def test_sin_nombre_de_corrida_no_registra(datos, mlflow_local):
    res = E.evaluar_backtesting(Ingenuo(), datos)
    assert res.run_id is None
    assert not (mlflow_local / "mlflow.db").exists()


def test_registrar_tabla_guarda_la_decision(mlflow_local):
    t = pd.DataFrame({"mape": [1.0, 2.0]}, index=["x", "y"])
    run_id = seguimiento.registrar_tabla("decisión · prueba", "pronostico-ajuste", {"tabla": t},
                                         parametros_extra={"elegida": "x"}, metricas_extra={"mape_elegida": 1.0},
                                         textos={"criterio.md": "menor MAPE\n"})
    run = mlflow.get_run(run_id)
    assert run.data.params["elegida"] == "x" and run.data.tags["tipo"] == "decisión"
    nombres = {a.path for a in mlflow.MlflowClient().list_artifacts(run_id, "decision")}
    assert nombres == {"decision/tabla.csv", "decision/criterio.md"}


def test_configurar_sin_variable_da_un_error_claro(monkeypatch, tmp_path):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(seguimiento, "RAIZ", tmp_path)          # sin .env
    with pytest.raises(RuntimeError, match="MLFLOW_TRACKING_URI"):
        seguimiento.configurar()


# -- grupos de variables de LightGBM --------------------------------------------------------------------

def test_grupos_base_dan_las_mismas_columnas_de_siempre(datos):
    base = LightGBMGlobal()
    assert base.grupos == GRUPOS_BASE
    assert LightGBMGlobal(grupos=GRUPOS_BASE).columnas() == base.columnas()
    assert set(LightGBMGlobal("eventos").columnas()) - set(base.columnas()) == set(LLUVIA + EVENTOS)
    assert "producto_id" not in LightGBMGlobal(usar_producto=False).columnas()
    t = base.tabla(datos)
    base._productos = sorted(datos["producto_id"].unique())
    assert sorted(base._x(t, 1).columns) == sorted(base.columnas())


def test_grupos_invalidos():
    with pytest.raises(ValueError):
        LightGBMGlobal(grupos=("producto",))                     # falta rezagos
    with pytest.raises(ValueError):
        LightGBMGlobal(grupos=("rezagos", "clima_marciano"))


def test_ablacion_agrega_un_grupo_por_paso():
    from modelado.variables import pasos, veredicto

    p = pasos()
    assert [g for g, _ in p] == list(GRUPOS)
    assert all(len(acum) == i for i, (_, acum) in enumerate(p, start=1))
    assert veredicto(-2.0) == "aporta" and veredicto(0.5) == "empate" and veredicto(3.0) == "empeora"


# -- pyfunc para la API ----------------------------------------------------------------------------------

def test_pyfunc_cumple_el_contrato_y_da_lo_mismo(datos, tmp_path):
    from modelado.registrar import _paquete
    from modelado.servir import PronosticoPrecio, exportar

    modelo = LightGBMGlobal(nivel_calibracion=0.85, nombre="lightgbm_afinado")
    E.fijar_semilla(E.SEMILLA, modelo)
    modelo.entrenar(datos.copy())
    artefactos = exportar(modelo, datos, ["a"], tmp_path / "artefactos")
    assert json.loads((tmp_path / "artefactos" / "config.json").read_text())["productos"] == ["a"]
    ruta = tmp_path / "modelo"
    mlflow.pyfunc.save_model(str(ruta), python_model=PronosticoPrecio(), artifacts=artefactos,
                             code_paths=[str(_paquete(tmp_path / "codigo"))])
    m = mlflow.pyfunc.load_model(str(ruta))

    salida = m.predict(pd.DataFrame({"producto_id": ["a"] * 3, "horizonte": [1, 2, 3]}))
    assert list(salida.columns) == ["producto_id", "fecha", "precio", "lim_inf", "lim_sup"]
    assert len(salida) == 3 and np.isfinite(salida[["precio", "lim_inf", "lim_sup"]].to_numpy()).all()
    esperado = pd.concat([modelo.pronosticar(datos.copy(), h) for h in (1, 2, 3)])
    esperado = esperado[esperado["producto_id"] == "a"]
    assert np.allclose(salida[["precio", "lim_inf", "lim_sup"]].to_numpy(),
                       esperado[["precio", "lim_inf", "lim_sup"]].to_numpy())
    assert (salida["fecha"] == [datos["fecha"].max() + pd.DateOffset(months=h) for h in (1, 2, 3)]).all()

    # "b" no se sirve y el horizonte 4 no se evaluó: la API usará el ingenuo.
    assert m.predict(pd.DataFrame({"producto_id": ["b"] * 3, "horizonte": [1, 2, 3]})).empty
    assert m.predict(pd.DataFrame({"producto_id": ["a"] * 4, "horizonte": [1, 2, 3, 4]})).empty


def test_intervalo_no_se_cruza_con_ajuste_negativo(datos):
    modelo = LightGBMGlobal()
    E.fijar_semilla(E.SEMILLA, modelo)
    modelo.entrenar(datos.copy())
    modelo.calibracion = {h: -5.0 for h in modelo.horizontes}      # angosta muchísimo
    p = modelo.pronosticar(datos.copy(), 1)
    assert (p["lim_inf"] <= p["lim_sup"]).all()


def test_pyfunc_explica_con_shap(datos, tmp_path):
    from modelado.registrar import _paquete
    from modelado.servir import PronosticoPrecio, exportar

    modelo = LightGBMGlobal(nivel_calibracion=0.85, nombre="lightgbm_afinado")
    E.fijar_semilla(E.SEMILLA, modelo)
    modelo.entrenar(datos.copy())
    errores = {"a": {"1": {"mape": 9.2, "mape_ingenuo": 12.0}}}
    artefactos = exportar(modelo, datos, ["a"], tmp_path / "artefactos", extra={"errores": errores})
    mlflow.pyfunc.save_model(str(tmp_path / "modelo"), python_model=PronosticoPrecio(), artifacts=artefactos,
                             code_paths=[str(_paquete(tmp_path / "codigo"))])
    pm = mlflow.pyfunc.load_model(str(tmp_path / "modelo")).unwrap_python_model()
    e = pm.explicar("a", 1)
    assert e["servido"] and e["variables"] and e["error_promedio_pct"] == 9.2
    assert all(set(v) == {"variable", "descripcion", "efecto_pct"} for v in e["variables"])
    # SHAP: la base más todas las contribuciones dan el cambio pronosticado.
    c = pm.contribuciones[("a", 1)]
    t = modelo.tabla(datos)
    esperado = modelo.modelos[1]["precio"].predict(modelo._x(t, 1)[t["fecha"] == t["fecha"].max()])[0]
    assert c["base"] + sum(c["variables"].values()) == pytest.approx(esperado, abs=1e-6)
    assert pm.explicar("b", 1)["variables"] == [] and pm.explicar("a", 4)["servido"] is False


def test_pyfunc_pronostica_desde_datos_nuevos(datos, tmp_path):
    """La API manda los precios de Postgres: con los mismos datos da lo mismo que predict(); con un mes
    más, el pronóstico parte de ese mes."""
    from modelado import servicio_pronostico as SP
    from modelado.registrar import _paquete
    from modelado.servir import PronosticoPrecio, exportar

    modelo = LightGBMGlobal(nivel_calibracion=0.85, nombre="lightgbm_afinado")
    E.fijar_semilla(E.SEMILLA, modelo)
    modelo.entrenar(datos.copy())
    artefactos = exportar(modelo, datos, ["a"], tmp_path / "artefactos")
    mlflow.pyfunc.save_model(str(tmp_path / "modelo"), python_model=PronosticoPrecio(), artifacts=artefactos,
                             code_paths=[str(_paquete(tmp_path / "codigo"))])
    pyfunc = mlflow.pyfunc.load_model(str(tmp_path / "modelo"))
    pm = pyfunc.unwrap_python_model()
    viejo = pyfunc.predict(pd.DataFrame({"producto_id": ["a"] * 3, "horizonte": [1, 2, 3]}))
    nuevo = pm.pronosticar_desde(datos)
    assert set(nuevo["producto_id"]) == {"a"}                 # "b" no lo sirve el modelo
    assert nuevo["precio"].to_numpy() == pytest.approx(viejo["precio"].to_numpy())

    # El servicio: precios "de Postgres" con un mes más.
    a = datos[datos["producto_id"] == "a"]
    hist = [(f.date(), p) for f, p in zip(a["fecha"], a["precio"])]
    hist.append((SP.sumar_meses(hist[-1][0], 1), hist[-1][1] * 1.2))
    sp = SP.ServicioPronostico()
    sp._champion = lambda: (pyfunc, "7")
    nombre, puntos = sp.pronosticar("a", hist, 3)
    assert nombre.endswith("-v7") and puntos[0].fecha == SP.sumar_meses(hist[-1][0], 1)
    assert sp.pronosticar("b", hist, 2)[0] == "ingenuo"
    with pytest.raises(SP.HorizonteInvalido, match="1 a 3 meses"):
        sp.pronosticar("a", hist, 4)
    assert sp.productos(["a", "b"]) == {"a": {"confianza": "normal", "modelo": "precio_alerta-v7"},
                                        "b": {"confianza": "baja", "modelo": "ingenuo"}}
    ctx = sp.contexto_explicacion("a", hist, f"{puntos[0].fecha:%Y-%m}", nombre)
    assert ctx["variables"] and ctx["comparacion"]["mes"] == f"{puntos[0].fecha:%Y-%m}"
