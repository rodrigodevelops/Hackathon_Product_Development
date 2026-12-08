"""Comparar, elegir el modelo ganador, marcar la confianza por producto y aplicar la validación final.

Criterio de elección, en orden:
    1. Menor MAPE global en la prueba. Los que quedan a menos de 1 % de ese MAPE se consideran empatados.
    2. Entre los empatados, la cobertura del intervalo más cercana a 80 % (1 punto de diferencia = empate).
    3. Si sigue el empate, el más simple (el primero en modelado.modelos.ORDEN).
Solo compiten los modelos que mejoran al ingenuo.

Confianza por producto (decisión de producto): si en un producto NINGÚN modelo le gana al ingenuo en la
prueba, el producto queda como "baja confianza" (la interfaz debe decirlo o sacarlo de las alertas).

Validación final: se aplica UNA vez, al ganador. El resultado queda en
data/modelo/evaluacion/validacion_final/; si ya existe, no se vuelve a correr (salvo --forzar, que debe
justificarse).

Con MLFLOW_TRACKING_URI, la elección queda como la corrida "decisión · ganador" del experimento
"pronostico-modelos": la tabla con el paso del criterio de cada modelo, la confianza por producto y, con
--validar, las métricas de la validación final.

Uso:
    python -m modelado.elegir                  # elige con data/modelo/evaluacion/comparacion.csv
    python -m modelado.elegir --validar        # además, aplica la validación final al ganador
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from modelado import evaluacion as E
from modelado import seguimiento
from modelado.modelos import LINEAS_BASE, ORDEN

CRITERIO = ("1. Menor MAPE global en la prueba; a menos de 1 % de ese MAPE se consideran empatados. "
            "2. Entre los empatados, la cobertura del intervalo más cercana a 80 % (1 punto = empate). "
            "3. Si sigue el empate, el más simple. Solo compiten los modelos que mejoran al ingenuo.")

CONFIANZA = Path(__file__).resolve().parent / "confianza_productos.csv"
VALIDACION = E.DESTINO / "validacion_final"


def _orden(m: str) -> int:
    base = m if m in ORDEN else m.split("_afinado")[0]
    return ORDEN.index(base) if base in ORDEN else len(ORDEN)


def elegir(tabla: pd.DataFrame, tolerancia_mape: float = 0.01, tolerancia_cobertura: float = 1.0) -> tuple[str | None, pd.DataFrame]:
    """El ganador y una tabla con el paso del criterio en que quedó cada modelo."""
    t = tabla.copy()
    t["compite"] = ~t.index.isin(LINEAS_BASE) & (t["mejora_vs_ingenuo_pct"] > 0)
    t["paso"] = np.where(t.index.isin(LINEAS_BASE), "línea base",
                         np.where(t["compite"], "", "no mejora al ingenuo"))
    c = t[t["compite"]]
    if c.empty:
        return None, t
    empatados = c[c["mape"] <= c["mape"].min() * (1 + tolerancia_mape)]
    t.loc[c.index.difference(empatados.index), "paso"] = "1: MAPE más alto"
    distancia = (empatados["cobertura_80"] - 80).abs()
    cobertura = distancia[distancia <= distancia.min() + tolerancia_cobertura].index
    t.loc[empatados.index.difference(cobertura), "paso"] = "2: cobertura más lejos de 80 %"
    ganador = min(cobertura, key=_orden)
    t.loc[[m for m in cobertura if m != ganador], "paso"] = "3: empate, menos simple"
    t.loc[ganador, "paso"] = "GANADOR"
    return ganador, t


def confianza_por_producto(por_producto: pd.DataFrame, ganador: str) -> pd.DataFrame:
    """por_producto: MAPE de cada modelo (columnas) en cada producto (filas), en la prueba."""
    modelos = [m for m in por_producto.columns if m not in LINEAS_BASE]
    mejor = por_producto[modelos].idxmin(axis=1)
    t = pd.DataFrame({
        "mape_ingenuo": por_producto["ingenuo"],
        "mape_ganador": por_producto[ganador],
        "mejor_modelo": mejor,
        "mape_mejor": por_producto[modelos].min(axis=1),
    })
    t["ganador_mejora_pct"] = (1 - t["mape_ganador"] / t["mape_ingenuo"]) * 100
    alguno = t["mape_mejor"] < t["mape_ingenuo"]
    t["confianza"] = np.where(alguno, "normal", "baja")
    t["motivo"] = np.select(
        [~alguno, t["mape_ganador"] >= t["mape_ingenuo"]],
        ["ningún modelo le gana al ingenuo", f"{ganador} no le gana al ingenuo, pero otro modelo sí"],
        default="")
    return t.rename_axis("producto_id").sort_values(["confianza", "ganador_mejora_pct"])


def validar(modelo, dataset: pd.DataFrame, forzar: bool = False, destino: Path = VALIDACION) -> pd.DataFrame:
    """Aplica la validación final al ganador, una sola vez."""
    archivo = destino / f"{modelo.nombre}.csv"
    if archivo.exists() and not forzar:
        print(f"La validación final ya se aplicó ({archivo.name}); se lee el resultado, no se vuelve a correr.")
        return pd.read_csv(archivo, parse_dates=["origen", "fecha"])
    v = E.evaluar_validacion_final(modelo, dataset, confirmar=True)
    destino.mkdir(parents=True, exist_ok=True)
    v.to_csv(archivo, index=False, lineterminator="\n", date_format="%Y-%m-%d", float_format="%.4f")
    return v


def resumen_validacion(v: pd.DataFrame, dataset: pd.DataFrame) -> pd.DataFrame:
    """MAPE y cobertura de la validación, con el ingenuo en los mismos meses como referencia."""
    origen = v["origen"].iloc[0]
    ultimo = E.historia_hasta(dataset, origen).dropna(subset=["precio"]).groupby("producto_id")["precio"].last()
    v = v.assign(error_pct_ingenuo=(v["producto_id"].map(ultimo) - v["real"]).abs() / v["real"] * 100)
    filas = {}
    for h, g in [*v.groupby("horizonte"), ("global", v)]:
        filas[h] = {"n": len(g), "mape": g["error_pct"].mean(), "mape_ingenuo": g["error_pct_ingenuo"].mean(),
                    "cobertura_80": g["dentro_intervalo"].mean() * 100}
    r = pd.DataFrame(filas).T
    r["mejora_vs_ingenuo_pct"] = (1 - r["mape"] / r["mape_ingenuo"]) * 100
    return r


def registrar_decision(ganador: str, pasos: pd.DataFrame, conf: pd.DataFrame,
                       validacion: pd.DataFrame | None = None) -> str:
    """La corrida "decisión · ganador" en pronostico-modelos."""
    tablas = {"eleccion": pasos, "confianza_productos": conf}
    metricas = {"mape_prueba": pasos.loc[ganador, "mape"], "cobertura_80_prueba": pasos.loc[ganador, "cobertura_80"],
                "mejora_vs_ingenuo_prueba_pct": pasos.loc[ganador, "mejora_vs_ingenuo_pct"],
                "productos_baja_confianza": int((conf["confianza"] == "baja").sum())}
    if validacion is not None:
        tablas["validacion_final"] = validacion
        g = validacion.loc["global"]
        metricas.update({"mape_validacion": g["mape"], "mape_ingenuo_validacion": g["mape_ingenuo"],
                         "cobertura_80_validacion": g["cobertura_80"],
                         "mejora_vs_ingenuo_validacion_pct": g["mejora_vs_ingenuo_pct"]})
    return seguimiento.registrar_tabla(
        "decisión · ganador", seguimiento.EXPERIMENTOS["modelos"], tablas,
        parametros_extra={"ganador": ganador, "criterio": CRITERIO,
                          "baja_confianza": ",".join(conf.index[conf["confianza"] == "baja"]),
                          "ganador_no_mejora_ingenuo": ",".join(conf.index[conf["ganador_mejora_pct"] < 0])},
        metricas_extra=metricas, etiquetas={"etapa": "elección", "ganador": ganador},
        textos={"criterio.md": CRITERIO.replace(" 2.", "\n2.").replace(" 3.", "\n3.") + "\n"})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validar", action="store_true", help="aplicar la validación final al ganador")
    ap.add_argument("--forzar", action="store_true", help="repetir la validación final (no debería hacerse)")
    ap.add_argument("--sin-mlflow", action="store_true", help="no registrar en MLflow aunque exista la variable")
    args = ap.parse_args(argv)
    tabla = pd.read_csv(E.DESTINO / "comparacion.csv", index_col="modelo")
    ganador, pasos = elegir(tabla)
    print(pasos[["mape", "cobertura_80", "paso"]].round(1))
    porp = pd.read_csv(E.DESTINO / "comparacion_por_producto.csv", index_col=0)
    conf = confianza_por_producto(porp, ganador)
    conf.round(3).to_csv(CONFIANZA, lineterminator="\n")
    print(f"\nGanador: {ganador} · baja confianza: {list(conf.index[conf['confianza'] == 'baja'])}")
    resumen = None
    if args.validar:
        from modelado.modelos import crear
        dataset = E.cargar_dataset()
        v = validar(crear(ganador), dataset, forzar=args.forzar)
        resumen = resumen_validacion(v, dataset)
        print(resumen.round(1))
        (E.DESTINO / "eleccion.json").write_text(json.dumps({"ganador": ganador}, indent=2) + "\n", encoding="utf-8")
    if not args.sin_mlflow and seguimiento.hay_servidor():
        run_id = registrar_decision(ganador, pasos, conf, resumen)
        print(f"Registrado en MLflow: decisión · ganador ({run_id})")


if __name__ == "__main__":
    main()
