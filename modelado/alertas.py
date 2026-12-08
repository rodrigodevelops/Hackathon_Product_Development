"""Alertas de alza (y de baja): la regla, su calibración con el backtesting y generar_alertas().

Regla (a 1 mes, el horizonte en que el modelo es más preciso):
    alerta de alza si se cumplen las tres condiciones:
        1. el alza esperada (precio esperado contra el último precio real) es de `umbral` o más;
        2. el intervalo no prevé una baja fuerte: lim_inf >= precio actual × (1 − margen);
        3. el producto no es de baja confianza (el modelo no le gana al ingenuo en ese producto).
    nivel: "alta" si el alza esperada es de 20 % o más; "media" si está entre el umbral y 20 %.
    alerta de baja (oportunidad de compra): la regla espejo (baja de `umbral` o más y
    lim_sup <= precio actual × (1 + margen)).

Por qué la condición 2 tiene margen: "lim_inf por encima del precio actual" nunca se cumple en el backtesting
(36 meses, 0 alertas): el intervalo al 80 % es ancho (el límite inferior queda en promedio 20 % debajo del
precio actual). El margen se calibra junto con el umbral.

Calibración (calibrar()): aplica cada combinación de umbral (5, 10, 15, 20 %) y margen (sin condición, 10, 15,
20 %) a los pronósticos a 1 mes del backtesting del ganador y lo compara con lo que pasó:
    precisión      de las alertas emitidas, cuántas fueron alzas reales (subió 10 % o más)
    sensibilidad   de las alzas reales de 10 % o más, cuántas se alertaron
    alertas/mes    promedio y máximo de productos alertados en un mismo mes
Criterio: entre las reglas con al menos 0.5 alertas por mes en promedio (si no, casi nunca avisa) y como
máximo 5 en un mes (25 % de los productos), la de mayor precisión; a menos de 0.03 de precisión es un empate
y gana la de mayor sensibilidad. La regla elegida se guarda en modelado/alertas.json, que es lo que usa la API.

Este módulo solo importa la biblioteca estándar al cargarse: la API lo copia a su imagen.

Uso (desde la raíz del repositorio):
    python -m modelado.alertas --calibrar          # calibra, registra en MLflow (pronostico-alertas) y guarda
    python -m modelado.alertas                     # alertas del último mes con el modelo champion
    python -m modelado.alertas --mes 2025-06       # alertas que se habrían emitido en un mes del backtesting
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
CONFIG = RAIZ / "alertas.json"
EXPERIMENTO = "pronostico-alertas"
NIVEL_ALTO = 0.20
HORIZONTE = 1
ALZA_REAL = 0.10                 # qué cuenta como "alza real" al medir la precisión
UMBRALES = (0.05, 0.10, 0.15, 0.20)
MARGENES = (None, 0.10, 0.15, 0.20)
MIN_ALERTAS_MES, MAX_ALERTAS_MES, EMPATE_PRECISION = 0.5, 5, 0.03
CAMPOS_ALERTA = ["producto", "tipo", "nivel", "horizonte", "mes", "precio_actual", "precio_esperado",
                 "cambio_pct", "lim_inf", "lim_sup", "confianza"]
# Si todavía no se calibra: la regla de la propuesta, con el margen más prudente.
REGLA_INICIAL = {"umbral": 0.10, "margen": 0.15, "nivel_alto": NIVEL_ALTO, "horizonte": HORIZONTE}


def regla() -> dict:
    """La regla calibrada (modelado/alertas.json) o, si no existe, REGLA_INICIAL."""
    if CONFIG.exists():
        return {**REGLA_INICIAL, **json.loads(CONFIG.read_text(encoding="utf-8"))["regla"]}
    return dict(REGLA_INICIAL)


# ---------------------------------------------------------------------------
# La regla
# ---------------------------------------------------------------------------

def clasificar(precio_actual: float, precio: float, lim_inf: float, lim_sup: float, confianza: str,
               umbral: float | None = None, margen: float | None = -1.0,
               nivel_alto: float = NIVEL_ALTO) -> tuple[str | None, str | None, float]:
    """(tipo, nivel, cambio) de un pronóstico. tipo: "alza", "baja" o None; nivel: "alta", "media" o None.
    cambio: precio esperado contra el actual (0.12 = 12 % más caro). margen=None quita la condición 2;
    si no se da, se usan los valores de regla()."""
    r = regla()
    umbral = r["umbral"] if umbral is None else umbral
    margen = r["margen"] if margen == -1.0 else margen
    cambio = precio / precio_actual - 1
    if confianza == "baja" or precio_actual <= 0:
        return None, None, cambio
    if cambio >= umbral and (margen is None or lim_inf >= precio_actual * (1 - margen)):
        return "alza", "alta" if cambio >= nivel_alto else "media", cambio
    if -cambio >= umbral and (margen is None or lim_sup <= precio_actual * (1 + margen)):
        return "baja", "alta" if -cambio >= nivel_alto else "media", cambio
    return None, None, cambio


def evaluar(filas: list[dict], umbral: float | None = None, margen: float | None = -1.0) -> dict[str, list[dict]]:
    """filas: dicts con producto, mes, precio_actual, precio (esperado), lim_inf, lim_sup y confianza
    ("normal" o "baja"), a 1 mes. Devuelve {"alertas": alzas, "oportunidades": bajas}, cada una ordenada
    de mayor a menor cambio absoluto, con los campos de CAMPOS_ALERTA. Listas vacías si no hay."""
    alzas, bajas = [], []
    for f in filas:
        tipo, nivel, cambio = clasificar(f["precio_actual"], f["precio"], f["lim_inf"], f["lim_sup"],
                                         f.get("confianza", "normal"), umbral, margen)
        if tipo is None:
            continue
        a = {"producto": f["producto"], "tipo": tipo, "nivel": nivel, "horizonte": int(f.get("horizonte", HORIZONTE)),
             "mes": f["mes"], "precio_actual": round(float(f["precio_actual"]), 2),
             "precio_esperado": round(float(f["precio"]), 2), "cambio_pct": round(float(cambio) * 100, 1),
             "lim_inf": round(float(f["lim_inf"]), 2), "lim_sup": round(float(f["lim_sup"]), 2),
             "confianza": f.get("confianza", "normal")}
        (alzas if tipo == "alza" else bajas).append(a)
    alzas.sort(key=lambda a: a["cambio_pct"], reverse=True)
    bajas.sort(key=lambda a: a["cambio_pct"])
    return {"alertas": alzas, "oportunidades": bajas}


def descripcion(r: dict | None = None) -> str:
    r = r or regla()
    texto = (f"Alerta de alza si el precio esperado a {r['horizonte']} mes sube {r['umbral']:.0%} o más")
    if r.get("margen") is not None:
        texto += f", el intervalo no prevé una baja de más de {r['margen']:.0%}"
    return texto + (f" y el producto no es de baja confianza. Nivel alta desde {r['nivel_alto']:.0%}. "
                    "La alerta de baja (oportunidad de compra) es la regla espejo.")


def resumen_regla(umbral: float | None = None) -> dict:
    """La regla vigente con su descripción y, si el umbral es el calibrado, cómo le fue en el backtesting."""
    r = regla()
    calibrada = umbral is None or abs(umbral - r["umbral"]) < 1e-9
    r["umbral"] = r["umbral"] if umbral is None else umbral
    cal = json.loads(CONFIG.read_text(encoding="utf-8"))["calibracion"] if CONFIG.exists() and calibrada else {}
    return {**r, "descripcion": descripcion(r), "precision": cal.get("precision"),
            "sensibilidad": cal.get("sensibilidad"), "alertas_mes_promedio": cal.get("alertas_mes_promedio")}


# ---------------------------------------------------------------------------
# Calibración con el backtesting
# ---------------------------------------------------------------------------

def _backtesting(ganador: str | None = None):
    """Pronósticos a 1 mes del backtesting del ganador, con el precio actual y la confianza por producto."""
    import pandas as pd

    from modelado import evaluacion as E
    from modelado.elegir import CONFIANZA

    ganador = ganador or json.loads((E.DESTINO / "eleccion.json").read_text(encoding="utf-8"))["ganador"]
    d = pd.read_csv(E.DESTINO / ganador / "backtesting_detalle.csv", parse_dates=["origen", "fecha"])
    d = d[d["evaluable"] & (d["horizonte"] == HORIZONTE)].copy()
    d["precio_actual"] = d["pronostico_ref"]              # el ingenuo: el último precio conocido en el origen
    d["cambio_real"] = d["real"] / d["precio_actual"] - 1
    conf = pd.read_csv(CONFIANZA, index_col="producto_id")
    baja = set(conf.index[conf["ganador_mejora_pct"] < 0])
    d["confianza"] = d["producto_id"].map(lambda p: "baja" if p in baja else "normal")
    return d, ganador


def medir(d, umbral: float, margen: float | None) -> dict:
    """Precisión, sensibilidad y alertas por mes de una regla sobre el backtesting `d`."""
    import pandas as pd

    tipo = [clasificar(a, p, i, s, c, umbral, margen)[0] for a, p, i, s, c in
            zip(d["precio_actual"], d["pronostico"], d["lim_inf"], d["lim_sup"], d["confianza"])]
    tipo = pd.Series(tipo, index=d.index)
    alza, baja = tipo == "alza", tipo == "baja"
    real_alza, real_baja = d["cambio_real"] >= ALZA_REAL, d["cambio_real"] <= -ALZA_REAL
    por_mes = alza.groupby(d["origen"]).sum()
    return {"umbral": umbral, "margen": "sin condición" if margen is None else margen,
            "alertas": int(alza.sum()),
            "precision": (alza & real_alza).sum() / alza.sum() if alza.sum() else float("nan"),
            "subio": (alza & (d["cambio_real"] > 0)).sum() / alza.sum() if alza.sum() else float("nan"),
            "sensibilidad": (alza & real_alza).sum() / real_alza.sum(),
            "alertas_mes_promedio": por_mes.mean(), "alertas_mes_max": int(por_mes.max()),
            "meses_con_alerta_pct": (por_mes > 0).mean() * 100,
            "oportunidades": int(baja.sum()),
            "precision_baja": (baja & real_baja).sum() / baja.sum() if baja.sum() else float("nan")}


def elegir(tabla) -> int:
    """Índice de la regla elegida con el criterio del docstring."""
    ok = tabla[(tabla["alertas_mes_promedio"] >= MIN_ALERTAS_MES) & (tabla["alertas_mes_max"] <= MAX_ALERTAS_MES)]
    if ok.empty:
        ok = tabla
    mejores = ok[ok["precision"] >= ok["precision"].max() - EMPATE_PRECISION]
    return mejores.sort_values(["sensibilidad", "precision"], ascending=False).index[0]


def calibrar(con_mlflow: bool | None = None, guardar: bool = True):
    import pandas as pd

    from modelado import seguimiento

    d, ganador = _backtesting()
    con_mlflow = seguimiento.hay_servidor() if con_mlflow is None else con_mlflow
    tabla = pd.DataFrame([medir(d, u, m) for m in MARGENES for u in UMBRALES])
    i = elegir(tabla)
    tabla["elegida"] = tabla.index == i
    e = tabla.loc[i]
    margen = None if e["margen"] == "sin condición" else float(e["margen"])
    periodo = f"{d['origen'].min():%Y-%m} a {d['origen'].max():%Y-%m}"
    config = {"regla": {"umbral": float(e["umbral"]), "margen": margen, "nivel_alto": NIVEL_ALTO,
                        "horizonte": HORIZONTE},
              "calibracion": {"modelo": ganador, "origenes": periodo, "pronosticos": int(len(d)),
                              "productos": int(d["producto_id"].nunique()), "alza_real": ALZA_REAL,
                              **{k: round(float(v), 4) for k, v in e.drop(["umbral", "margen", "elegida"]).items()}}}
    if guardar:
        CONFIG.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if con_mlflow:
        _registrar(tabla, d, ganador, periodo, config)
    return tabla, config


def _registrar(tabla, d, ganador, periodo, config) -> None:
    import mlflow

    from modelado import seguimiento

    seguimiento.configurar()
    mlflow.set_experiment(EXPERIMENTO)
    comun = {"modelo": ganador, "horizonte": HORIZONTE, "alza_real": ALZA_REAL, "origenes": periodo,
             "pronosticos": len(d), **seguimiento.versiones()}
    for _, f in tabla.iterrows():
        margen = f["margen"] if f["margen"] == "sin condición" else f"{f['margen']:.0%}"
        with mlflow.start_run(run_name=f"umbral {f['umbral']:.0%} · margen {margen}"):
            mlflow.log_params({**comun, "umbral": f["umbral"], "margen": margen, "nivel_alto": NIVEL_ALTO})
            mlflow.log_metrics({k: float(f[k]) for k in ("alertas", "precision", "subio", "sensibilidad",
                                                         "alertas_mes_promedio", "alertas_mes_max",
                                                         "meses_con_alerta_pct", "oportunidades",
                                                         "precision_baja") if f[k] == f[k]})
            mlflow.set_tags({"etapa": "alertas", "elegida": str(bool(f["elegida"]))})
    criterio = (f"Entre las reglas con al menos {MIN_ALERTAS_MES} alertas por mes en promedio y como máximo "
                f"{MAX_ALERTAS_MES} en un mes, la de mayor precisión; a menos de {EMPATE_PRECISION} de precisión "
                "gana la de mayor sensibilidad. Precisión: alertas que subieron 10 % o más.\n")
    seguimiento.registrar_tabla("decisión · regla de alertas", EXPERIMENTO, {"calibracion": tabla.set_index(
        ["umbral", "margen"])}, parametros_extra={**{k: str(v) for k, v in config["regla"].items()},
                                                  "criterio": criterio.strip(), "modelo": ganador},
        metricas_extra={k: v for k, v in config["calibracion"].items() if isinstance(v, (int, float))},
        etiquetas={"etapa": "alertas"}, textos={"criterio.md": criterio, "alertas.json": json.dumps(config, indent=2)})


# ---------------------------------------------------------------------------
# generar_alertas()
# ---------------------------------------------------------------------------

def _filas_backtesting(mes_referencia: str) -> list[dict]:
    """Los pronósticos a 1 mes hechos con lo que se sabía al cierre de `mes_referencia` (backtesting)."""
    import pandas as pd

    d, _ = _backtesting()
    d = d[d["origen"] == pd.Timestamp(f"{mes_referencia}-01")]
    if d.empty:
        raise ValueError(f"{mes_referencia} no es un mes de origen del backtesting")
    return [{"producto": f.producto_id, "mes": f"{f.fecha:%Y-%m}", "precio_actual": f.precio_actual,
             "precio": f.pronostico, "lim_inf": f.lim_inf, "lim_sup": f.lim_sup, "confianza": f.confianza}
            for f in d.itertuples()]


def _filas_champion() -> tuple[str, list[dict]]:
    """Los pronósticos a 1 mes del modelo champion de MLflow, desde el último mes con datos."""
    import mlflow
    import pandas as pd

    from modelado import evaluacion as E
    from modelado import seguimiento
    from modelado.registrar import ALIAS, NOMBRE_MODELO

    seguimiento.configurar()
    m = mlflow.pyfunc.load_model(f"models:/{NOMBRE_MODELO}@{ALIAS}")
    dataset = E.cargar_dataset()
    ultimo = dataset.dropna(subset=["precio"]).sort_values("fecha").groupby("producto_id").tail(1)
    p = pd.DataFrame(m.predict(pd.DataFrame({"producto_id": ultimo["producto_id"], "horizonte": HORIZONTE})))
    servidos = set(p["producto_id"])
    filas = []
    for f in ultimo.itertuples():
        if f.producto_id in servidos:
            x = p[p["producto_id"] == f.producto_id].iloc[0]
            filas.append({"producto": f.producto_id, "mes": f"{pd.Timestamp(x['fecha']):%Y-%m}",
                          "precio_actual": f.precio, "precio": x["precio"], "lim_inf": x["lim_inf"],
                          "lim_sup": x["lim_sup"], "confianza": "normal"})
        else:   # el champion no lo sirve: la API usa el ingenuo, sin alerta posible
            filas.append({"producto": f.producto_id, "mes": f"{f.fecha + pd.DateOffset(months=1):%Y-%m}",
                          "precio_actual": f.precio, "precio": f.precio, "lim_inf": f.precio,
                          "lim_sup": f.precio, "confianza": "baja"})
    return f"{dataset['fecha'].max():%Y-%m}", filas


def generar_alertas(mes_referencia: str | None = None) -> dict:
    """Alertas emitidas con lo que se sabía al cierre de `mes_referencia` (AAAA-MM).

    Sin mes, o con el último mes con datos: el pronóstico del modelo champion de MLflow. Con un mes del
    backtesting: los pronósticos que el ganador hizo entonces (para revisar la regla con la historia).
    Devuelve siempre las mismas llaves: mes_referencia, horizonte, regla, alertas y oportunidades (listas,
    vacías si no hay), cada alerta con los campos de CAMPOS_ALERTA, ordenadas de mayor a menor alza."""
    if mes_referencia is None:
        mes_referencia, filas = _filas_champion()
    else:
        try:
            filas = _filas_backtesting(mes_referencia)
        except ValueError:
            ultimo, filas = _filas_champion()
            if ultimo != mes_referencia:
                raise
    return {"mes_referencia": mes_referencia, "horizonte": HORIZONTE, "regla": regla(), **evaluar(filas)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrar", action="store_true")
    ap.add_argument("--mes", help="mes de referencia AAAA-MM")
    ap.add_argument("--sin-mlflow", action="store_true")
    args = ap.parse_args(argv)
    if args.calibrar:
        tabla, config = calibrar(con_mlflow=False if args.sin_mlflow else None)
        print(tabla.round(3).to_string(index=False))
        print("\nRegla elegida:", config["regla"])
        return
    print(json.dumps(generar_alertas(args.mes), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
