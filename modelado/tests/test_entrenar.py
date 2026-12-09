"""Pruebas del reentrenamiento (modelado/entrenar.py): los casos que corre el DAG reentrenar_modelo.

Usan un MLflow local en una carpeta temporal (SQLite), sin servidor ni red, y precios inventados de dos
productos. Simulan los meses que llegan uno por uno:
    - sin modelo en producción → se entrena el primero y se promueve;
    - mes nuevo con un modelo que mejora → se promueve;
    - mes nuevo con un modelo que empeora → no se promueve, el alias se queda y el motivo queda en MLflow;
    - sin datos nuevos → termina sin hacer nada (y lo registra);
    - datos inválidos (precio en cero, producto sin el mes, mes saltado) → no se entrena.
"""

import numpy as np
import pandas as pd
import pytest

from modelado import entrenar as T
from modelado.modelos.lightgbm_global import LightGBMGlobal

mlflow = pytest.importorskip("mlflow")

PRODUCTOS = ["a", "b"]
EVENTOS_VACIO = pd.DataFrame(columns=["id", "nombre", "tipo", "desde", "hasta"])
# Una receta que aprende la estacionalidad y otra casi sin árboles (pronostica casi sin cambio).
RAPIDO = {"n_estimators": 60}


def buena():
    return LightGBMGlobal(parametros=RAPIDO, nivel_calibracion=0.85, nombre="lightgbm_afinado")


def mala():
    return LightGBMGlobal(grupos=("rezagos",), parametros={"n_estimators": 2, "learning_rate": 0.01},
                          nombre="lightgbm_afinado")


def precios(hasta: str, n_inicio: str = "2015-01-01") -> pd.DataFrame:
    """Precios con tendencia, estacionalidad anual y ruido, de enero de 2015 hasta `hasta` (AAAA-MM)."""
    fechas = pd.date_range(n_inicio, f"{hasta}-01", freq="MS")
    rng = np.random.default_rng(0)
    filas = []
    for i, pid in enumerate(PRODUCTOS):
        t = np.arange(len(fechas))
        p = (50 + 30 * i) * np.exp(0.002 * t + 0.25 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.03, len(t)))
        filas.append(pd.DataFrame({"producto_id": pid, "grupo": "Vegetales", "fecha": fechas, "precio": p}))
    return pd.concat(filas, ignore_index=True)


@pytest.fixture(scope="module")
def mlflow_local(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mlflow")
    mp = pytest.MonkeyPatch()
    mp.chdir(tmp)
    mp.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp / 'mlflow.db'}")
    mp.setattr(T, "precios_seleccionados", lambda fuente="auto": (_ for _ in ()).throw(AssertionError(
        "las pruebas pasan los precios")))
    yield tmp
    mp.undo()
    mlflow.set_tracking_uri(None)


def correr(hasta: str, candidato, tmp, tabla: pd.DataFrame | None = None, **kw) -> T.Resultado:
    return T.reentrenar(precios=precios(hasta) if tabla is None else tabla, eventos=EVENTOS_VACIO,
                        esperados=PRODUCTOS, candidato=candidato, con_lluvia=False, carpeta=tmp / hasta,
                        refrescar=False, meses=6, **kw)


def alias(cliente) -> str:
    return str(cliente.get_model_version_by_alias(T.NOMBRE_MODELO, T.ALIAS).version)


def test_reentrenamiento_mes_a_mes(mlflow_local):
    from mlflow import MlflowClient

    tmp = mlflow_local
    # 1. Sin modelo en producción: se entrena el primero (con la receta mala) y se promueve.
    r = correr("2022-10", mala(), tmp)
    assert r.estado == T.PROMOVIDO and r.version_candidata == "1" and r.mape_actual is None
    cliente = MlflowClient()
    assert alias(cliente) == "1"
    assert cliente.get_model_version(T.NOMBRE_MODELO, "1").tags["entrenado_hasta"] == "2022-10"

    # 2. Llega noviembre con la receta buena: mejora contra la de producción en los mismos meses → se promueve.
    r = correr("2022-11", buena(), tmp)
    assert r.estado == T.PROMOVIDO, r.motivo
    assert r.mape_nuevo < r.mape_actual and r.version_candidata == "2" and alias(cliente) == "2"
    v2 = cliente.get_model_version(T.NOMBRE_MODELO, "2").tags
    assert v2["estado"] == "produccion" and v2["version_anterior"] == "1"
    assert cliente.get_model_version(T.NOMBRE_MODELO, "1").tags["estado"] == "anterior"

    # 3. Llega diciembre con la receta mala: empeora más que el margen → no se promueve.
    r = correr("2022-12", mala(), tmp)
    assert r.estado == T.RECHAZADO and r.mape_nuevo > r.mape_actual + r.margen
    assert alias(cliente) == "2", "el alias se queda en el modelo actual"
    v3 = cliente.get_model_version(T.NOMBRE_MODELO, "3").tags
    assert v3["estado"] == "rechazado" and "Rechazado" in v3["motivo"]
    decision = mlflow.get_run(r.corridas["decision"])
    assert decision.data.tags["resultado"] == T.RECHAZADO and decision.data.metrics["promovido"] == 0.0
    assert "Rechazado" in decision.data.tags["mlflow.note.content"]
    # Ninguna versión se borra: se puede regresar a cualquiera moviendo el alias.
    assert {str(v.version) for v in cliente.search_model_versions(f"name = '{T.NOMBRE_MODELO}'")} == {"1", "2", "3"}

    # 4. La misma corrida otra vez: diciembre ya se evaluó → no hace nada.
    r = correr("2022-12", buena(), tmp)
    assert r.estado == T.SIN_DATOS and "ya se evaluó en v3" in r.motivo
    # 5. Sin mes nuevo respecto a producción (v2, hasta noviembre) → no hace nada, y queda registrado.
    r = correr("2022-11", buena(), tmp)
    assert r.estado == T.SIN_DATOS and "Sin datos nuevos" in r.motivo
    assert mlflow.get_run(r.corridas["verificacion"]).data.tags["resultado"] == T.SIN_DATOS
    assert len(cliente.search_model_versions(f"name = '{T.NOMBRE_MODELO}'")) == 3

    # 6. Enero con un precio en cero: datos inválidos, no se entrena. (Enero sí es el mes siguiente: se mide
    #    contra el último evaluado, diciembre, aunque se rechazó.)
    tabla = precios("2023-01")
    tabla.loc[tabla.index[-1], "precio"] = 0.0
    r = correr("2023-01", buena(), tmp, tabla=tabla)
    assert r.estado == T.DATOS_INVALIDOS and "cero" in r.motivo and "no es el siguiente" not in r.motivo
    assert alias(cliente) == "2" and len(cliente.search_model_versions(f"name = '{T.NOMBRE_MODELO}'")) == 3


# -- piezas sueltas -------------------------------------------------------------------------------------

def test_decidir_con_margen_de_un_punto():
    assert T.decidir(10.5, 10.0, margen=1.0)["aprobado"]
    assert T.decidir(11.0, 10.0, margen=1.0)["aprobado"]          # justo en el margen
    no = T.decidir(11.2, 10.0, margen=1.0)
    assert not no["aprobado"] and "Rechazado" in no["motivo"] and no["diferencia"] == pytest.approx(1.2)
    assert T.decidir(8.0, 10.0)["aprobado"]
    assert T.decidir(50.0, None)["aprobado"]                       # sin modelo en producción


def _dataset(tabla):
    from modelado import features as F

    return F.construir_dataset(precios=tabla, eventos=EVENTOS_VACIO, con_lluvia=False).dataset


def test_validar_detecta_cada_problema():
    tabla = precios("2022-12")
    assert T.validar(_dataset(tabla), tabla, "2022-12", "2022-11", PRODUCTOS) == []

    # Falta un producto entero.
    assert any("Faltan 1" in p for p in T.validar(_dataset(tabla), tabla, "2022-12", "2022-11", [*PRODUCTOS, "c"]))
    # Un producto sin el mes nuevo.
    sin_b = tabla[~((tabla["producto_id"] == "b") & (tabla["fecha"] == "2022-12-01"))]
    assert any("Sin precio en 2022-12: b" in p for p in T.validar(_dataset(sin_b), sin_b, "2022-12", "2022-11", PRODUCTOS))
    # Un precio negativo en los datos crudos.
    mal = tabla.copy()
    mal.loc[5, "precio"] = -3.0
    assert any("cero o negativos" in p for p in T.validar(_dataset(tabla), mal, "2022-12", "2022-11", PRODUCTOS))
    # Se saltó un mes: el modelo llegaba a octubre y el nuevo es diciembre.
    salto = T.validar(_dataset(tabla), tabla, "2022-12", "2022-10", PRODUCTOS)
    assert any("no es el siguiente" in p for p in salto)
    assert T.validar(_dataset(tabla), tabla, "2022-12", "2022-10", PRODUCTOS, permitir_salto=True) == []


def test_periodo_de_evaluacion_son_los_ultimos_meses():
    p = T.periodos_evaluacion(_dataset(precios("2022-12")), meses=12)
    assert (p["inicio_prueba"] == pd.Timestamp("2022-01-01")).all()
    assert (p["fin_prueba"] == pd.Timestamp("2022-12-01")).all()


def test_receta_igual_a_la_de_produccion_no_se_evalua_dos_veces():
    from modelado import servir

    m = buena()
    receta_config = {"nombre": m.nombre, "grupos": list(m.grupos), "horizontes": list(m.horizontes),
                     "parametros": m.params, "nivel_calibracion": m.nivel_calibracion}
    assert T._iguales(T._receta(receta_config), T.receta_de(m))
    assert not T._iguales(T._receta(receta_config), T.receta_de(mala()))
    # La receta reconstruida da el mismo modelo (mismas columnas y parámetros).
    otro = T.modelo_de_receta(receta_config)
    assert otro.columnas() == m.columnas() and otro.params == m.params and servir is not None


def test_desde_el_dag_de_ingesta_no_hace_nada(monkeypatch, capsys):
    monkeypatch.setenv("AIRFLOW_CTX_DAG_ID", "actualizar_datos")
    monkeypatch.setattr(T, "reentrenar", lambda **kw: pytest.fail("no debe reentrenar"))
    assert T.main([]) == 0
    assert "reentrenar_modelo" in capsys.readouterr().out


def test_refrescar_api_sin_api_no_falla():
    r = T.refrescar_api("http://127.0.0.1:9", timeout=1)
    assert r["refrescado"] is False and r["motivo"]
