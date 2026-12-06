"""Corre los modelos en orden, de lo simple a lo complejo, con el mismo backtesting, y los compara.

Uso (desde la raíz del repositorio):
    python -m modelado.comparar                          # todos los modelos de modelado.modelos.ORDEN
    python -m modelado.comparar --modelos sarima lightgbm

Para cada modelo guarda sus resultados en data/modelo/evaluacion/<modelo>/ y, si existe la variable
MLFLOW_TRACKING_URI, los registra en MLflow (experimento "precio_alerta_backtesting", un run por modelo).
Al final escribe data/modelo/evaluacion/comparacion.csv y comparacion_por_producto.csv.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

from modelado import evaluacion as E
from modelado import features
from modelado.modelos import LINEAS_BASE, ORDEN, crear

EXPERIMENTO = "precio_alerta_backtesting"


def version_datos() -> str:
    """La versión de data/procesado (contrato de MLflow) o, si se usó el MAGA directo, la fuente."""
    try:
        from ingest.exportar import version_datos as v
        return v()
    except (FileNotFoundError, KeyError):
        m = json.loads((features.DESTINO / "manifiesto.json").read_text(encoding="utf-8"))
        return f"sin data/procesado: {m['fuente_precios']}"


def fila_comparacion(res: E.ResultadoEvaluacion, segundos: float) -> dict:
    g, h = res.resumen["global"].iloc[0], res.resumen["por_horizonte"]
    return {"modelo": res.modelo, "mape": g["mape"],
            **{f"mape_h{k}": h.loc[k, "mape"] for k in h.index},
            "mae": g["mae"], "cobertura_80": g["cobertura_80"], "ancho_intervalo_pct": g["ancho_intervalo_pct"],
            "sesgo_pct": g["sesgo_pct"], "mejora_vs_ingenuo_pct": g["mejora_vs_ingenuo_pct"],
            **{f"mejora_h{k}": h.loc[k, "mejora_vs_ingenuo_pct"] for k in h.index},
            "minutos": segundos / 60}


def _mlflow(res: E.ResultadoEvaluacion, carpeta: Path) -> None:
    import mlflow

    mlflow.set_experiment(EXPERIMENTO)
    with mlflow.start_run(run_name=res.modelo):
        mlflow.log_param("datos_version", version_datos())
        config = json.loads((carpeta / "config.json").read_text(encoding="utf-8"))
        mlflow.log_param("dataset_version", config.get("dataset_version", ""))
        mlflow.log_param("modelo", res.modelo)
        for k, v in (res.config.get("parametros") or {}).items():
            mlflow.log_param(f"p_{k}", str(v)[:500])
        E.registrar_en_mlflow(res, carpeta)


def comparar(modelos: list[str], dataset: pd.DataFrame, destino: Path = E.DESTINO,
             con_mlflow: bool | None = None) -> pd.DataFrame:
    con_mlflow = bool(os.environ.get("MLFLOW_TRACKING_URI")) if con_mlflow is None else con_mlflow
    filas, por_producto = [], {}
    for nombre in modelos:
        inicio = time.perf_counter()
        res = E.evaluar_backtesting(crear(nombre), dataset)
        segundos = time.perf_counter() - inicio
        res.config["minutos"] = round(segundos / 60, 2)
        carpeta = E.guardar_resultados(res, destino)
        if con_mlflow:
            _mlflow(res, carpeta)
        filas.append(fila_comparacion(res, segundos))
        por_producto[nombre] = res.resumen["por_producto"]["mape"]
        f = filas[-1]
        print(f"{nombre:<20} MAPE {f['mape']:5.1f} %  cobertura {f['cobertura_80']:4.0f} %  "
              f"mejora vs ingenuo {f['mejora_vs_ingenuo_pct']:6.1f} %  ({f['minutos']:.1f} min)", flush=True)
    tabla = pd.DataFrame(filas).set_index("modelo")
    destino.mkdir(parents=True, exist_ok=True)
    tabla.round(3).to_csv(destino / "comparacion.csv", lineterminator="\n")
    pd.DataFrame(por_producto).round(3).to_csv(destino / "comparacion_por_producto.csv", lineterminator="\n")
    return tabla


def ganador(tabla: pd.DataFrame, tolerancia: float = 0.01) -> str | None:
    """Entre los que no son línea base y mejoran al ingenuo, el de menor MAPE. Si otros quedan a menos de
    `tolerancia` (1 %) de ese MAPE, es un empate práctico y gana el más simple: el primero en ORDEN."""
    candidatos = tabla[~tabla.index.isin(LINEAS_BASE) & (tabla["mejora_vs_ingenuo_pct"] > 0)]
    if candidatos.empty:
        return None
    empatados = candidatos[candidatos["mape"] <= candidatos["mape"].min() * (1 + tolerancia)].index
    return min(empatados, key=lambda m: ORDEN.index(m) if m in ORDEN else len(ORDEN))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelos", nargs="+", default=ORDEN, choices=ORDEN)
    ap.add_argument("--sin-mlflow", action="store_true", help="no registrar en MLflow aunque exista la variable")
    args = ap.parse_args(argv)
    tabla = comparar(args.modelos, E.cargar_dataset(), con_mlflow=False if args.sin_mlflow else None)
    print()
    print(tabla[["mape", "mape_h1", "mape_h2", "mape_h3", "cobertura_80", "mejora_vs_ingenuo_pct"]].round(1))
    print("\nGanador en el backtesting:", ganador(tabla) or "ninguno le gana al ingenuo")


if __name__ == "__main__":
    main()
