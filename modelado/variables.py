"""Ablación de variables: los grupos de variables se agregan uno a uno al mejor modelo (LightGBM global).

Se empieza solo con los rezagos (los cambios contra 1, 2, 3, 6 y 12 meses antes) y en cada paso se suma el
siguiente grupo de modelado.modelos.lightgbm_global.GRUPOS: producto, medias, volatilidad, estacional,
calendario, lluvia y eventos. Cada paso se mide contra el anterior. Así se ve cuánto aporta cada grupo.

Se usa el periodo de afinado (el mismo de modelado/afinar.py, antes de la prueba), para que elegir variables
no sobreajuste el periodo de prueba. Un grupo "aporta" si baja el MAPE más de 1 % (relativo) respecto al
paso anterior; si lo cambia menos, es un empate: no aporta precisión.

Con MLFLOW_TRACKING_URI, cada paso queda como una corrida del experimento "pronostico-variables"
("01 · rezagos", "02 · + producto"...), y el resumen como "decisión · variables".

Uso (desde la raíz del repositorio):
    python -m modelado.variables
    python -m modelado.variables --sin-mlflow
"""

from __future__ import annotations

import argparse

import pandas as pd

from modelado import evaluacion as E
from modelado import seguimiento
from modelado.afinar import datos_de_afinado
from modelado.modelos.lightgbm_global import GRUPOS, GRUPOS_BASE, LightGBMGlobal

EXPERIMENTO = seguimiento.EXPERIMENTOS["variables"]
DESTINO = E.DESTINO / "variables"
TOLERANCIA = 0.01      # 1 % del MAPE: lo mismo que se usa para declarar empate al elegir el modelo


def pasos() -> list[tuple[str, tuple[str, ...]]]:
    """(grupo agregado, grupos acumulados) de cada paso."""
    orden = list(GRUPOS)
    return [(g, tuple(orden[: i + 1])) for i, g in enumerate(orden)]


def nombre_corrida(i: int, grupo: str) -> str:
    return f"{i:02d} · {grupo if i == 1 else '+ ' + grupo}"


def veredicto(cambio_pct: float, tolerancia: float = TOLERANCIA) -> str:
    """cambio_pct: cambio relativo del MAPE contra el paso anterior, en %."""
    if pd.isna(cambio_pct):
        return "punto de partida"
    if cambio_pct < -tolerancia * 100:
        return "aporta"
    if cambio_pct > tolerancia * 100:
        return "empeora"
    return "empate"


def ablacion(dataset: pd.DataFrame, destino=DESTINO, con_mlflow: bool | None = None) -> pd.DataFrame:
    con_mlflow = seguimiento.hay_servidor() if con_mlflow is None else con_mlflow
    datos = datos_de_afinado(dataset)
    filas = []
    for i, (grupo, grupos) in enumerate(pasos(), start=1):
        modelo = LightGBMGlobal(grupos=grupos, nombre=f"lightgbm_v{i:02d}_{grupo}")
        res = E.evaluar_backtesting(modelo, datos,
                                    nombre_corrida=nombre_corrida(i, grupo) if con_mlflow else None,
                                    experimento=EXPERIMENTO,
                                    etiquetas={"etapa": "variables", "periodo": "afinado (antes de la prueba)",
                                               "paso": str(i), "grupo_agregado": grupo,
                                               "grupos": ",".join(grupos)})
        E.guardar_resultados(res, destino)
        g, h = res.resumen["global"].iloc[0], res.resumen["por_horizonte"]
        filas.append({"paso": i, "grupo_agregado": grupo, "variables_nuevas": ",".join(GRUPOS[grupo]),
                      "n_variables": len(modelo.columnas()), "mape": g["mape"],
                      **{f"mape_h{k}": h.loc[k, "mape"] for k in h.index}, "cobertura_80": g["cobertura_80"],
                      "mejora_vs_ingenuo_pct": g["mejora_vs_ingenuo_pct"], "run_id": res.run_id or ""})
        f = filas[-1]
        print(f"{nombre_corrida(i, grupo):<18} MAPE {f['mape']:5.2f} %  cobertura {f['cobertura_80']:4.1f} %",
              flush=True)
    tabla = pd.DataFrame(filas).set_index("paso")
    tabla["cambio_mape_pct"] = tabla["mape"].pct_change() * 100
    tabla["veredicto"] = tabla["cambio_mape_pct"].map(veredicto)
    tabla["en_modelo_elegido"] = tabla["grupo_agregado"].isin(GRUPOS_BASE)
    periodos = E.definir_periodos(datos)
    tabla.attrs["periodo"] = f"{periodos['inicio_prueba'].min():%Y-%m} a {periodos['fin_prueba'].max():%Y-%m}"
    destino.mkdir(parents=True, exist_ok=True)
    tabla.round(3).to_csv(destino / "ablacion.csv", lineterminator="\n")
    if con_mlflow:
        registrar_decision(tabla)
    return tabla


def registrar_decision(tabla: pd.DataFrame) -> str:
    aportan = tabla.loc[tabla["veredicto"] == "aporta", "grupo_agregado"].tolist()
    texto = (f"Ablación de variables de LightGBM global, periodo de afinado {tabla.attrs.get('periodo', '')}.\n"
             f"Un grupo aporta si baja el MAPE más de {TOLERANCIA:.0%} contra el paso anterior.\n\n"
             f"Aportan: {', '.join(aportan) or 'ninguno'}.\n"
             f"Grupos del modelo elegido (lightgbm_afinado): {', '.join(GRUPOS_BASE)}.\n")
    return seguimiento.registrar_tabla(
        "decisión · variables", EXPERIMENTO, {"ablacion": tabla.drop(columns="run_id")},
        parametros_extra={"periodo": tabla.attrs.get("periodo", ""), "grupos_que_aportan": ",".join(aportan),
                          "grupos_modelo_elegido": ",".join(GRUPOS_BASE), "tolerancia": TOLERANCIA},
        metricas_extra={f"mape_paso_{i:02d}": v for i, v in tabla["mape"].items()},
        etiquetas={"etapa": "variables"}, textos={"conclusion.md": texto})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sin-mlflow", action="store_true", help="no registrar en MLflow aunque exista la variable")
    args = ap.parse_args(argv)
    tabla = ablacion(E.cargar_dataset(), con_mlflow=False if args.sin_mlflow else None)
    print(f"\nPeriodo: {tabla.attrs['periodo']}")
    print(tabla[["grupo_agregado", "n_variables", "mape", "cambio_mape_pct", "cobertura_80", "veredicto"]].round(2))


if __name__ == "__main__":
    main()
