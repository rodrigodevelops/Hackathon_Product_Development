"""Afinado de hiperparámetros del mejor modelo (LightGBM global), con pocas combinaciones.

Para no sobreajustar a la prueba, el afinado usa OTRO periodo: el mismo esquema de backtesting aplicado a
los datos anteriores a la prueba (se cortan en el mes previo a la prueba, así que sus 36 meses de "prueba de
afinado" son 2020-02 a 2023-01). Ni el periodo de prueba ni la validación final intervienen. La combinación
elegida se confirma después en la prueba, una sola vez.

Con MLFLOW_TRACKING_URI, cada combinación queda como una corrida del experimento "pronostico-ajuste"
("lightgbm · <combinación>"), y la elección como la corrida "decisión · ajuste", con la tabla y el criterio.

Uso (desde la raíz del repositorio):
    python -m modelado.afinar
    python -m modelado.afinar --sin-mlflow
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from modelado import evaluacion as E
from modelado import seguimiento
from modelado.modelos.lightgbm_global import PARAMETROS, LightGBMGlobal

EXPERIMENTO = seguimiento.EXPERIMENTOS["ajuste"]

# Pocas combinaciones: la actual, árboles más grandes, hojas con más datos, menos/más iteraciones, y dos
# preguntas: ¿hace falta el producto como variable? ¿conviene recalibrar el intervalo en cada origen?
COMBINACIONES = {
    "actual":            {},
    "hojas_31":          {"parametros": {"num_leaves": 31}},
    "min_hoja_50":       {"parametros": {"min_child_samples": 50}},
    "iter_250":          {"parametros": {"n_estimators": 250}},
    "iter_600_lr_003":   {"parametros": {"n_estimators": 600, "learning_rate": 0.03}},
    "sin_producto":      {"usar_producto": False},
    "recalibrar":        {"recalibrar": True},
    # Intervalo: el nivel objetivo de la calibración (la cobertura de "actual" queda bajo 80 %).
    "calibrar_85":       {"nivel_calibracion": 0.85},
    "calibrar_90":       {"nivel_calibracion": 0.90},
}


def datos_de_afinado(dataset: pd.DataFrame) -> pd.DataFrame:
    """El dataset hasta el mes anterior a la prueba: ni la prueba ni la validación final entran. Solo los
    productos con al menos 60 meses de entrenamiento antes de su prueba de afinado (cebolla con tallo empieza
    en 2020-07 y queda fuera)."""
    inicio_prueba = E.definir_periodos(dataset)["inicio_prueba"].min()
    datos = dataset[dataset["fecha"] < inicio_prueba]
    p = E.definir_periodos(datos)
    largos = p.loc[p["meses_entrenamiento_inicial"] >= E.MIN_MESES_ENTRENAMIENTO, "producto_id"]
    return datos[datos["producto_id"].isin(largos)].reset_index(drop=True)


def crear(nombre: str) -> LightGBMGlobal:
    return LightGBMGlobal(nombre=f"lightgbm_{nombre}", **COMBINACIONES[nombre])


def afinar(dataset: pd.DataFrame, combinaciones=tuple(COMBINACIONES), destino=E.DESTINO / "afinado",
           con_mlflow: bool | None = None) -> pd.DataFrame:
    con_mlflow = seguimiento.hay_servidor() if con_mlflow is None else con_mlflow
    datos = datos_de_afinado(dataset)
    filas = []
    for nombre in combinaciones:
        inicio = time.perf_counter()
        cambios = COMBINACIONES[nombre]
        res = E.evaluar_backtesting(crear(nombre), datos,
                                    nombre_corrida=f"lightgbm · {nombre}" if con_mlflow else None,
                                    experimento=EXPERIMENTO,
                                    etiquetas={"etapa": "ajuste", "periodo": "afinado (antes de la prueba)",
                                               "combinacion": nombre, "cambios": str(cambios or "ninguno")})
        E.guardar_resultados(res, destino)
        g, h = res.resumen["global"].iloc[0], res.resumen["por_horizonte"]
        filas.append({"combinacion": nombre, "mape": g["mape"], **{f"mape_h{k}": h.loc[k, "mape"] for k in h.index},
                      "cobertura_80": g["cobertura_80"], "ancho_intervalo_pct": g["ancho_intervalo_pct"],
                      "mejora_vs_ingenuo_pct": g["mejora_vs_ingenuo_pct"],
                      "minutos": (time.perf_counter() - inicio) / 60})
        f = filas[-1]
        print(f"{nombre:<18} MAPE {f['mape']:5.2f} %  cobertura {f['cobertura_80']:4.1f} %  "
              f"ancho {f['ancho_intervalo_pct']:4.1f} %", flush=True)
    tabla = pd.DataFrame(filas).set_index("combinacion")
    periodos = E.definir_periodos(datos)
    tabla.attrs["periodo"] = f"{periodos['inicio_prueba'].min():%Y-%m} a {periodos['fin_prueba'].max():%Y-%m}"
    destino.mkdir(parents=True, exist_ok=True)
    tabla.round(3).to_csv(destino / "afinado.csv", lineterminator="\n")
    if con_mlflow:
        registrar_eleccion(tabla)
    return tabla


def registrar_eleccion(tabla: pd.DataFrame) -> str:
    """La corrida "decisión · ajuste": la tabla, la combinación elegida y el criterio."""
    elegida = elegir(tabla)
    criterio = ("Menor MAPE; entre las combinaciones a menos de 1 % de ese MAPE, la cobertura más cercana a 80 % "
                "(1 punto = empate); si sigue el empate, la actual. Periodo de afinado: "
                f"{tabla.attrs.get('periodo', '')} (antes de la prueba, para no sobreajustarla).\n")
    return seguimiento.registrar_tabla(
        "decisión · ajuste", EXPERIMENTO, {"afinado": tabla},
        parametros_extra={"elegida": elegida, "cambios_elegidos": str(COMBINACIONES[elegida] or "ninguno"),
                          "periodo": tabla.attrs.get("periodo", ""), "criterio": criterio.strip()},
        metricas_extra={"mape_elegida": tabla.loc[elegida, "mape"],
                        "cobertura_80_elegida": tabla.loc[elegida, "cobertura_80"],
                        "mape_actual": tabla.loc["actual", "mape"] if "actual" in tabla.index else float("nan")},
        etiquetas={"etapa": "ajuste", "elegida": elegida}, textos={"criterio.md": criterio})


def elegir(tabla: pd.DataFrame, tolerancia: float = 0.01) -> str:
    """Mismo criterio que la elección final: menor MAPE; entre las que quedan a menos de 1 % de ese MAPE,
    la de cobertura más cercana a 80 %; si sigue el empate, la actual (la más simple de cambiar)."""
    cerca = tabla[tabla["mape"] <= tabla["mape"].min() * (1 + tolerancia)]
    distancia = (cerca["cobertura_80"] - 80).abs()
    mejores = distancia[distancia <= distancia.min() + 1].index        # 1 punto de cobertura = empate
    return "actual" if "actual" in mejores else mejores[0]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sin-mlflow", action="store_true", help="no registrar en MLflow aunque exista la variable")
    args = ap.parse_args(argv)
    tabla = afinar(E.cargar_dataset(), con_mlflow=False if args.sin_mlflow else None)
    print(f"\nPeriodo de afinado: {tabla.attrs['periodo']} · elegida: {elegir(tabla)}")
    print("Parámetros base:", PARAMETROS)


if __name__ == "__main__":
    main()
