"""Registra el modelo ganador en el Model Registry de MLflow para que la API lo cargue.

Pasos:
    1. Entrena el ganador (data/modelo/evaluacion/eleccion.json) con TODOS los datos, hasta el último mes.
    2. Lo guarda como pyfunc (modelado/servir.py) en la corrida "modelo final · <ganador>" del experimento
       "pronostico-modelos", con las métricas de su backtesting y de la validación final, y lo registra
       como `precio_alerta`.
    3. Lo carga desde el registro como lo hará la API y revisa que predict() cumpla el contrato 3 y dé lo
       mismo que el modelo en memoria.
    4. Le pone el alias `champion` si no hay uno, o si su MAPE en la prueba es menor o igual que el del
       champion actual (contrato de modelado). Con --sin-champion solo lo registra.

Uso (desde la raíz del repositorio, con MLflow corriendo):
    python -m modelado.registrar
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from modelado import evaluacion as E
from modelado import seguimiento
from modelado.elegir import CONFIANZA, resumen_validacion
from modelado.modelos import crear

NOMBRE_MODELO = "precio_alerta"
ALIAS = "champion"
RAIZ = Path(__file__).resolve().parent
# Lo mínimo del paquete modelado que necesita el pyfunc para cargarse (ver servir.py).
CODIGO = ["__init__.py", "servir.py", "explicacion.py", "modelos/__init__.py", "modelos/base.py",
          "modelos/lightgbm_global.py"]
PIP = ["mlflow==3.17.2", "lightgbm==4.7.0", "pandas>=2.2", "numpy"]


def productos_servidos(ganador: str) -> list[str]:
    """Los productos en que el ganador le gana al ingenuo en la prueba."""
    conf = pd.read_csv(CONFIANZA, index_col="producto_id")
    return sorted(conf.index[conf["ganador_mejora_pct"] > 0])


def _paquete(destino: Path) -> Path:
    """Copia a `destino`/modelado solo los archivos de CODIGO."""
    for archivo in CODIGO:
        (destino / "modelado" / archivo).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(RAIZ / archivo, destino / "modelado" / archivo)
    return destino / "modelado"


def errores_por_producto(ganador: str) -> dict:
    """MAPE del ganador y del ingenuo en el backtesting, por producto y horizonte (para la confianza)."""
    t = pd.read_csv(E.DESTINO / ganador / "metricas_por_producto_horizonte.csv")
    return {pid: {str(int(f["horizonte"])): {"mape": round(float(f["mape"]), 2),
                                             "mape_ingenuo": round(float(f["mape_ingenuo"]), 2)}
                  for _, f in g.iterrows()}
            for pid, g in t.groupby("producto_id")}


def corrida_backtesting(ganador: str) -> str | None:
    """La corrida más reciente del ganador en pronostico-modelos (su evidencia en la prueba)."""
    import mlflow

    runs = mlflow.search_runs(experiment_names=[seguimiento.EXPERIMENTOS["modelos"]],
                              filter_string=f"tags.mlflow.runName = '{ganador}'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    return None if runs.empty else runs.iloc[0]["run_id"]


def entrenar_final(ganador: str, dataset: pd.DataFrame):
    modelo = crear(ganador)
    E.fijar_semilla(E.SEMILLA, modelo)
    modelo.entrenar(dataset.copy())
    return modelo


def probar_carga(uri: str, esperado: pd.DataFrame, productos: list[str]) -> pd.DataFrame:
    """Carga `uri` como la API y revisa el contrato: columnas, fechas, valores finitos y lo mismo que en memoria."""
    import mlflow

    m = mlflow.pyfunc.load_model(uri)
    pid = "tomate" if "tomate" in productos else productos[0]
    salida = pd.DataFrame(m.predict(pd.DataFrame({"producto_id": [pid] * 3, "horizonte": [1, 2, 3]})))
    assert list(salida.columns) == ["producto_id", "fecha", "precio", "lim_inf", "lim_sup"], salida.columns
    assert len(salida) == 3 and (salida["producto_id"] == pid).all(), salida
    assert np.isfinite(salida[["precio", "lim_inf", "lim_sup"]].to_numpy()).all()
    assert (pd.to_datetime(salida["fecha"]).dt.day == 1).all()
    e = esperado[esperado["producto_id"] == pid].sort_values("fecha")
    assert np.allclose(salida.sort_values("fecha")[["precio", "lim_inf", "lim_sup"]].to_numpy(),
                       e[["precio", "lim_inf", "lim_sup"]].to_numpy(), rtol=1e-6), "no coincide con el modelo en memoria"
    # Un producto que no se sirve, y un horizonte que el modelo no evaluó, no se devuelven.
    fuera = pd.DataFrame({"producto_id": [pid] * 4, "horizonte": [1, 2, 3, 4]})
    assert m.predict(fuera).empty, "con horizonte 4 no debe devolver nada"
    return salida


def mover_champion(cliente, version: str, mape: float, forzar: bool = False) -> str:
    """Pone el alias champion en `version` si no hay uno o si no es peor que el actual."""
    try:
        actual = cliente.get_model_version_by_alias(NOMBRE_MODELO, ALIAS)
    except Exception:
        actual = None
    if actual is not None and not forzar:
        previo = cliente.get_run(actual.run_id).data.metrics.get("mape_prueba") if actual.run_id else None
        if previo is not None and mape > previo:
            return f"se queda en v{actual.version}: su MAPE en la prueba ({previo:.2f} %) es menor que {mape:.2f} %"
    cliente.set_registered_model_alias(NOMBRE_MODELO, ALIAS, version)
    return f"champion → v{version}" + (f" (antes v{actual.version})" if actual is not None else "")


def registrar(dataset: pd.DataFrame, con_champion: bool = True, forzar: bool = False) -> dict:
    import mlflow
    from mlflow import MlflowClient
    from mlflow.models import infer_signature

    from modelado.servir import PronosticoPrecio, exportar

    seguimiento.configurar()
    ganador = json.loads((E.DESTINO / "eleccion.json").read_text(encoding="utf-8"))["ganador"]
    productos = productos_servidos(ganador)
    comparacion = pd.read_csv(E.DESTINO / "comparacion.csv", index_col="modelo").loc[ganador]
    validacion = pd.read_csv(E.DESTINO / "validacion_final" / f"{ganador}.csv", parse_dates=["origen", "fecha"])
    val = resumen_validacion(validacion, dataset).loc["global"]

    modelo = entrenar_final(ganador, dataset)
    esperado = pd.concat([modelo.pronosticar(dataset.copy(), h) for h in modelo.horizontes])
    esperado["fecha"] = pd.to_datetime(esperado["fecha"])

    mlflow.set_experiment(seguimiento.EXPERIMENTOS["modelos"])
    run_bt = corrida_backtesting(ganador)
    with tempfile.TemporaryDirectory() as tmp, mlflow.start_run(run_name=f"modelo final · {ganador}") as run:
        tmp = Path(tmp)
        artefactos = exportar(modelo, dataset, productos, tmp / "artefactos",
                              extra={"ganador": ganador, "run_backtesting": run_bt or "",
                                     "errores": errores_por_producto(ganador)})
        ejemplo = pd.DataFrame({"producto_id": [productos[0]] * 3, "horizonte": [1, 2, 3]})
        salida_ej = esperado[esperado["producto_id"] == productos[0]][
            ["producto_id", "fecha", "precio", "lim_inf", "lim_sup"]].reset_index(drop=True)
        mlflow.log_params({k: seguimiento._texto(v) for k, v in {
            "modelo": ganador, "familia": seguimiento.familia(ganador), "semilla": E.SEMILLA,
            "variables": ",".join(modelo.variables_usadas()), "horizontes": ",".join(map(str, modelo.horizontes)),
            "entrenamiento_desde": f"{dataset['fecha'].min():%Y-%m}",
            "entrenamiento_hasta": f"{dataset['fecha'].max():%Y-%m}",
            "productos_servidos": ",".join(productos), "n_productos_servidos": len(productos),
            "productos_al_ingenuo": ",".join(sorted(set(dataset["producto_id"]) - set(productos))),
            **{f"p_{k}": v for k, v in modelo.parametros().items()},
            **seguimiento.versiones()}.items()})
        mlflow.log_metrics({"mape_prueba": comparacion["mape"], "cobertura_80_prueba": comparacion["cobertura_80"],
                            "mejora_vs_ingenuo_prueba_pct": comparacion["mejora_vs_ingenuo_pct"],
                            **{f"mape_prueba_h{h}": comparacion[f"mape_h{h}"] for h in modelo.horizontes},
                            "mape_validacion": val["mape"], "cobertura_80_validacion": val["cobertura_80"],
                            "mejora_vs_ingenuo_validacion_pct": val["mejora_vs_ingenuo_pct"]})
        mlflow.set_tags({"etapa": "modelo final", "modelo": ganador, "familia": seguimiento.familia(ganador),
                         "run_backtesting": run_bt or ""})
        mlflow.log_input(mlflow.data.from_pandas(dataset, name="dataset_modelo",
                                                 source="data/modelo/dataset_modelo.parquet"), context="entrenamiento")
        info = mlflow.pyfunc.log_model(
            name="modelo", python_model=PronosticoPrecio(), artifacts=artefactos,
            code_paths=[str(_paquete(tmp / "codigo"))], pip_requirements=PIP,
            signature=infer_signature(ejemplo, salida_ej), input_example=ejemplo,
            registered_model_name=NOMBRE_MODELO)
    version = str(info.registered_model_version)
    cliente = MlflowClient()
    cliente.update_model_version(NOMBRE_MODELO, version, description=(
        f"{ganador} entrenado hasta {dataset['fecha'].max():%Y-%m}. MAPE en la prueba {comparacion['mape']:.1f} %, "
        f"en la validación final {val['mape']:.1f} %. Sirve {len(productos)} productos y horizontes "
        f"{', '.join(map(str, modelo.horizontes))}; los demás usan el ingenuo de la API."))
    for k, v in {"modelo": ganador, "mape_prueba": f"{comparacion['mape']:.3f}",
                 "mape_validacion": f"{val['mape']:.3f}", "run_backtesting": run_bt or "",
                 "dataset_version": seguimiento.versiones()["dataset_version"]}.items():
        cliente.set_model_version_tag(NOMBRE_MODELO, version, k, v)

    prueba = probar_carga(f"models:/{NOMBRE_MODELO}/{version}", esperado, productos)
    champion = mover_champion(cliente, version, comparacion["mape"], forzar) if con_champion else "sin cambios"
    return {"run_id": run.info.run_id, "version": version, "productos": productos, "champion": champion,
            "prueba": prueba}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sin-champion", action="store_true", help="registrar sin mover el alias champion")
    ap.add_argument("--forzar-champion", action="store_true", help="mover champion aunque el actual sea mejor")
    args = ap.parse_args(argv)
    r = registrar(E.cargar_dataset(), con_champion=not args.sin_champion, forzar=args.forzar_champion)
    print(f"Registrado {NOMBRE_MODELO} v{r['version']} (corrida {r['run_id']})")
    print(f"Productos que sirve ({len(r['productos'])}): {', '.join(r['productos'])}")
    print("Carga desde el registro, como la API:")
    print(r["prueba"].round(2).to_string(index=False))
    print(f"Alias: {r['champion']}")


if __name__ == "__main__":
    main()
