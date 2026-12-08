"""Tablas para la defensa, sacadas de MLflow con mlflow.search_runs().

Lee los tres experimentos y escribe en modelado/defensa/:
    comparacion_modelos.csv     un renglón por modelo (pronostico-modelos), métricas globales y por horizonte
    mape_por_producto.csv       MAPE de cada modelo en cada producto, con el ingenuo como referencia
    ablacion_variables.csv      cada paso de la ablación (pronostico-variables) y cuánto aporta
    ajuste_hiperparametros.csv  cada combinación del ajuste (pronostico-ajuste)
    modelo_final.csv            la versión registrada de precio_alerta, sus métricas y su alias
    README.md                   las mismas tablas, listas para pegar en la presentación

Cada fila trae el run_id: cualquier cifra se puede rastrear hasta su corrida en la interfaz de MLflow.
Si un nombre de corrida se repite (se volvió a correr), se usa la más reciente.

Uso (desde la raíz del repositorio, con MLflow corriendo):
    python -m modelado.defensa
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from modelado import seguimiento

DESTINO = Path(__file__).resolve().parent / "defensa"
GLOBALES = ["mape", "mape_h1", "mape_h2", "mape_h3", "mae", "cobertura_80", "ancho_intervalo_pct", "sesgo_pct",
            "mejora_vs_ingenuo_pct", "minutos"]


def corridas(experimento: str, filtro: str = "") -> pd.DataFrame:
    """Las corridas terminadas de `experimento`, la más reciente de cada nombre, con columnas sin prefijos."""
    import mlflow

    runs = mlflow.search_runs(experiment_names=[experimento], filter_string=filtro,
                              order_by=["attributes.start_time DESC"])
    if runs.empty:
        return runs
    runs = runs[runs["status"] == "FINISHED"].drop_duplicates("tags.mlflow.runName")
    runs = runs.rename(columns=lambda c: c.split(".", 1)[1] if c.startswith(("metrics.", "params.", "tags."))
                       else c).rename(columns={"mlflow.runName": "corrida"})
    return runs.loc[:, ~runs.columns.duplicated()]


def _columnas(df: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    return df[[c for c in columnas if c in df.columns]]


def comparacion_modelos() -> tuple[pd.DataFrame, pd.DataFrame]:
    from modelado.modelos import ORDEN

    r = corridas(seguimiento.EXPERIMENTOS["modelos"])       # MLflow no acepta IN en las etiquetas
    if r.empty or "etapa" not in r.columns:
        return pd.DataFrame(), pd.DataFrame()
    r = r[r["etapa"].isin(["línea base", "candidato"])]
    r = r.set_index("corrida")
    r = r.loc[[m for m in ORDEN if m in r.index] + [m for m in r.index if m not in ORDEN]]
    tabla = _columnas(r, ["familia", "etapa", *GLOBALES, "n_variables", "prueba_desde", "prueba_hasta",
                          "datos_version", "dataset_version", "git_commit", "run_id"])
    prod = {c.split("/")[1]: c for c in r.columns if c.startswith("producto/") and c.endswith("/mape")}
    porp = pd.DataFrame({m: {p: r.loc[m, c] for p, c in prod.items()} for m in r.index}).sort_index()
    return tabla.rename_axis("modelo"), porp.rename_axis("producto_id")


def ablacion() -> pd.DataFrame:
    r = corridas(seguimiento.EXPERIMENTOS["variables"])
    if r.empty:
        return r
    r = r[~r["corrida"].str.startswith("decisión")].copy()
    r["paso"] = r["paso"].astype(int)
    r = r.sort_values("paso").set_index("paso")
    r["cambio_mape_pct"] = r["mape"].pct_change() * 100
    from modelado.variables import veredicto
    r["veredicto"] = r["cambio_mape_pct"].map(veredicto)
    return _columnas(r, ["corrida", "grupo_agregado", "n_variables", "mape", "mape_h1", "mape_h2", "mape_h3",
                         "cambio_mape_pct", "veredicto", "cobertura_80", "prueba_desde", "prueba_hasta", "run_id"])


def ajuste() -> pd.DataFrame:
    r = corridas(seguimiento.EXPERIMENTOS["ajuste"])
    if r.empty:
        return r
    decision = r[r["corrida"] == "decisión · ajuste"]
    r = r[r["corrida"].str.startswith("lightgbm · ")].set_index("combinacion")
    tabla = _columnas(r, ["corrida", "cambios", "mape", "mape_h1", "mape_h2", "mape_h3", "cobertura_80",
                          "ancho_intervalo_pct", "mejora_vs_ingenuo_pct", "prueba_desde", "prueba_hasta", "run_id"])
    tabla = tabla.sort_values("mape")
    if not decision.empty:
        tabla.insert(1, "elegida", tabla.index == decision.iloc[0]["elegida"])
    return tabla


def modelo_final() -> pd.DataFrame:
    from mlflow import MlflowClient

    from modelado.registrar import ALIAS, NOMBRE_MODELO

    cliente = MlflowClient()
    try:
        versiones = cliente.search_model_versions(f"name = '{NOMBRE_MODELO}'")
    except Exception:
        return pd.DataFrame()
    filas = []
    for v in versiones:
        v = cliente.get_model_version(NOMBRE_MODELO, v.version)     # search no trae los alias
        run = cliente.get_run(v.run_id) if v.run_id else None
        m = run.data.metrics if run else {}
        p = run.data.params if run else {}
        filas.append({"version": int(v.version), "alias": ",".join(v.aliases), "modelo": v.tags.get("modelo", ""),
                      "entrenamiento_hasta": p.get("entrenamiento_hasta", ""),
                      "mape_prueba": m.get("mape_prueba"), "cobertura_80_prueba": m.get("cobertura_80_prueba"),
                      "mape_validacion": m.get("mape_validacion"),
                      "cobertura_80_validacion": m.get("cobertura_80_validacion"),
                      "mejora_vs_ingenuo_validacion_pct": m.get("mejora_vs_ingenuo_validacion_pct"),
                      "productos_servidos": p.get("n_productos_servidos", ""),
                      "dataset_version": p.get("dataset_version", ""), "run_id": v.run_id,
                      "uri": f"models:/{NOMBRE_MODELO}/{v.version}"})
    t = pd.DataFrame(filas).sort_values("version", ascending=False).set_index("version")
    t.attrs["alias"] = ALIAS
    return t


def _markdown(df: pd.DataFrame, decimales: int = 2) -> str:
    """Tabla en markdown sin depender de tabulate."""
    if df.empty:
        return "_Sin corridas._\n"
    d = df.reset_index()
    d = d.drop(columns=[c for c in ("run_id", "datos_version", "dataset_version", "git_commit", "uri",
                                    "prueba_desde", "prueba_hasta") if c in d.columns])

    def celda(v):
        if isinstance(v, float):
            return "" if pd.isna(v) else f"{v:.{decimales}f}"
        return str(v)
    filas = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    filas += ["| " + " | ".join(celda(v) for v in fila) + " |" for fila in d.itertuples(index=False)]
    return "\n".join(filas) + "\n"


def exportar(destino: Path = DESTINO) -> dict[str, pd.DataFrame]:
    seguimiento.configurar()
    modelos, porp = comparacion_modelos()
    tablas = {"comparacion_modelos": modelos, "mape_por_producto": porp, "ablacion_variables": ablacion(),
              "ajuste_hiperparametros": ajuste(), "modelo_final": modelo_final()}
    destino.mkdir(parents=True, exist_ok=True)
    for nombre, t in tablas.items():
        if not t.empty:
            t.round(3).to_csv(destino / f"{nombre}.csv", lineterminator="\n")
    titulos = {"comparacion_modelos": "Comparación de modelos (pronostico-modelos, periodo de prueba)",
               "mape_por_producto": "MAPE por producto en la prueba (%)",
               "ablacion_variables": "Ablación de variables (pronostico-variables, periodo de afinado)",
               "ajuste_hiperparametros": "Ajuste de hiperparámetros (pronostico-ajuste, periodo de afinado)",
               "modelo_final": "Modelo registrado (precio_alerta)"}
    texto = ["# Tablas para la defensa", "",
             "Generadas con `python -m modelado.defensa` a partir de MLflow (`mlflow.search_runs()`). "
             "Los CSV de esta carpeta traen además el `run_id` de cada fila.", ""]
    for nombre, t in tablas.items():
        texto += [f"## {titulos[nombre]}", "", _markdown(t, 1 if nombre == "mape_por_producto" else 2)]
    (destino / "README.md").write_text("\n".join(texto), encoding="utf-8")
    return tablas


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--destino", type=Path, default=DESTINO)
    args = ap.parse_args(argv)
    tablas = exportar(args.destino)
    for nombre, t in tablas.items():
        print(f"{nombre:<24} {len(t):>3} filas")
    print(f"→ {args.destino}")


if __name__ == "__main__":
    main()
