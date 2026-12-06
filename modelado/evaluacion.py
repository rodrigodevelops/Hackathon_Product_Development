"""Esquema de evaluación común: backtesting con origen móvil y las mismas métricas para todos los modelos.

Uso (desde la raíz del repositorio):
    python -m modelado.evaluacion            # evalúa las líneas base y guarda los resultados

Interfaz que debe cumplir cualquier modelo (ver Modelo):
    modelo.nombre                            texto corto, se usa en los archivos
    modelo.entrenar(datos)                   datos: filas del dataset hasta el mes de origen
    modelo.pronosticar(datos, horizonte)     DataFrame con producto_id, precio, lim_inf, lim_sup (GTQ),
                                             para el mes origen + horizonte de cada producto

Periodos de cada producto (definir_periodos):
    entrenamiento inicial | prueba (36 meses, o 24 si la serie es corta) | validación final (3 meses)

Backtesting (evaluar_backtesting): para cada mes de origen t del periodo de prueba se entrena con los datos
hasta t (ventana expansiva), se pronostica t+1, t+2 y t+3 y se avanza un mes. La validación final no se usa
aquí: evaluar_validacion_final() solo corre con confirmar=True, una vez elegido el modelo ganador.

Métricas, en quetzales: MAPE, MAE, cobertura del intervalo al 80 %, ancho del intervalo y mejora sobre el
ingenuo. Por horizonte, por producto, por producto y horizonte, y global.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from modelado import features

DESTINO = features.DESTINO / "evaluacion"
SEMILLA = 42
HORIZONTES = [1, 2, 3]
MESES_PRUEBA = 36
MESES_PRUEBA_CORTA = 24
MESES_VALIDACION = 3
MIN_MESES_ENTRENAMIENTO = 60      # si con 36 meses de prueba quedan menos, la prueba es de 24
NIVEL_INTERVALO = 0.80
VENTANA_INTERVALO = 120           # meses de historia para estimar el intervalo de las líneas base


# ---------------------------------------------------------------------------
# Interfaz de los modelos
# ---------------------------------------------------------------------------

class Modelo(Protocol):
    nombre: str

    def entrenar(self, datos: pd.DataFrame) -> None:
        """Ajusta el modelo con `datos`: todas las filas del dataset hasta el mes de origen."""

    def pronosticar(self, datos: pd.DataFrame, horizonte: int) -> pd.DataFrame:
        """Pronóstico para el mes origen + `horizonte` de cada producto.

        Debe devolver producto_id, precio (esperado), lim_inf y lim_sup del intervalo al 80 %, en quetzales.
        `datos` son las mismas filas hasta el mes de origen: nunca trae meses posteriores.
        """


def _ultimo_conocido(datos: pd.DataFrame) -> pd.DataFrame:
    """Último precio conocido de cada producto y su mes."""
    d = datos.dropna(subset=["precio"]).sort_values("fecha")
    return d.groupby("producto_id").tail(1).set_index("producto_id")[["fecha", "precio"]]


def _cuantiles_cambio(datos: pd.DataFrame, pasos: int, ventana: int = VENTANA_INTERVALO,
                      nivel: float = NIVEL_INTERVALO) -> pd.DataFrame:
    """Cuantiles del cambio logarítmico a `pasos` meses de cada producto en los últimos `ventana` meses."""
    q_inf, q_sup = (1 - nivel) / 2, 1 - (1 - nivel) / 2
    filas = {}
    for pid, g in datos.groupby("producto_id"):
        lp = np.log(g.set_index("fecha")["precio"].asfreq("MS"))
        cambio = (lp - lp.shift(pasos)).dropna().tail(ventana)
        if len(cambio) < 12:
            cambio = (lp - lp.shift(pasos)).dropna()
        filas[pid] = {"q_inf": cambio.quantile(q_inf), "q_sup": cambio.quantile(q_sup)}
    return pd.DataFrame.from_dict(filas, orient="index")


class Ingenuo:
    """El precio de los próximos meses es el último conocido.

    Intervalo al 80 %: cuantiles 10 % y 90 % del cambio de precio a h meses en los últimos 10 años de la
    historia de entrenamiento (sin suponer una distribución).
    """

    nombre = "ingenuo"

    def entrenar(self, datos: pd.DataFrame) -> None:
        self._datos, self._cuantiles = datos, {}

    def _q(self, pasos: int) -> pd.DataFrame:
        if pasos not in self._cuantiles:
            self._cuantiles[pasos] = _cuantiles_cambio(self._datos, pasos)
        return self._cuantiles[pasos]

    def pronosticar(self, datos: pd.DataFrame, horizonte: int) -> pd.DataFrame:
        ultimo = _ultimo_conocido(datos)
        # Si el último mes conocido es anterior al origen, el horizonte real es más largo.
        origen = datos["fecha"].max()
        atraso = ((origen.year - ultimo["fecha"].dt.year) * 12 + origen.month - ultimo["fecha"].dt.month)
        q = pd.concat([self._q(horizonte + a).loc[[pid]] for pid, a in atraso.items()])
        out = ultimo[["precio"]].join(q)
        out["lim_inf"] = out["precio"] * np.exp(out["q_inf"])
        out["lim_sup"] = out["precio"] * np.exp(out["q_sup"])
        return out.reset_index()[["producto_id", "precio", "lim_inf", "lim_sup"]]


class IngenuoEstacional:
    """El precio de un mes es el del mismo mes del año anterior.

    Intervalo al 80 %: cuantiles del cambio a 12 meses en los últimos 10 años de entrenamiento.
    """

    nombre = "ingenuo_estacional"

    def entrenar(self, datos: pd.DataFrame) -> None:
        self._cuantiles = _cuantiles_cambio(datos, 12)

    def pronosticar(self, datos: pd.DataFrame, horizonte: int) -> pd.DataFrame:
        origen = datos["fecha"].max()
        mes = origen + pd.DateOffset(months=horizonte - 12)
        productos = datos["producto_id"].unique()
        base = (datos[datos["fecha"] == mes].set_index("producto_id")["precio"].reindex(productos)
                .rename_axis("producto_id").to_frame())
        # Si ese mes no tiene precio conocido, se usa el último conocido hasta ese mes.
        faltan = base["precio"].isna()
        if faltan.any():
            respaldo = _ultimo_conocido(datos[datos["fecha"] <= mes])["precio"]
            base.loc[faltan, "precio"] = respaldo.reindex(base.index[faltan]).to_numpy()
        out = base.join(self._cuantiles)
        out["lim_inf"] = out["precio"] * np.exp(out["q_inf"])
        out["lim_sup"] = out["precio"] * np.exp(out["q_sup"])
        return out.reset_index()[["producto_id", "precio", "lim_inf", "lim_sup"]]


# ---------------------------------------------------------------------------
# Periodos
# ---------------------------------------------------------------------------

def _mas_meses(fecha: pd.Timestamp, n: int) -> pd.Timestamp:
    return fecha + pd.DateOffset(months=n)


def definir_periodos(dataset: pd.DataFrame, meses_prueba: int = MESES_PRUEBA,
                     meses_prueba_corta: int = MESES_PRUEBA_CORTA, meses_validacion: int = MESES_VALIDACION,
                     min_entrenamiento: int = MIN_MESES_ENTRENAMIENTO) -> pd.DataFrame:
    """Entrenamiento inicial, prueba y validación final de cada producto.

    La validación son los últimos `meses_validacion` meses. La prueba, los `meses_prueba` anteriores; si con
    eso el entrenamiento inicial queda con menos de `min_entrenamiento` meses, la prueba es de
    `meses_prueba_corta`.
    """
    filas = []
    for pid, g in dataset.groupby("producto_id"):
        inicio, fin = g["fecha"].min(), g["fecha"].max()
        total = len(g)
        prueba = meses_prueba if total - meses_validacion - meses_prueba >= min_entrenamiento else meses_prueba_corta
        inicio_val = _mas_meses(fin, -(meses_validacion - 1))
        inicio_prueba = _mas_meses(inicio_val, -prueba)
        filas.append({
            "producto_id": pid, "inicio_serie": inicio,
            "fin_entrenamiento_inicial": _mas_meses(inicio_prueba, -1),
            "meses_entrenamiento_inicial": total - meses_validacion - prueba,
            "inicio_prueba": inicio_prueba, "fin_prueba": _mas_meses(inicio_val, -1), "meses_prueba": prueba,
            "inicio_validacion": inicio_val, "fin_validacion": fin, "meses_validacion": meses_validacion,
        })
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Fuga de información
# ---------------------------------------------------------------------------

def mes_de_informacion(dataset: pd.DataFrame) -> pd.Series:
    """Último mes cuya información usa el precio de cada fila.

    Un precio real usa su propio mes. Uno interpolado usa el siguiente mes real (hasta 2 meses después).
    Uno corregido usa el promedio con el mes siguiente.
    """
    d = dataset.sort_values(["producto_id", "fecha"])
    real = ~(d["imputado"] | d["corregido"])
    siguiente_real = d["fecha"].where(real).groupby(d["producto_id"]).bfill()
    usa = d["fecha"].copy()
    usa[d["imputado"]] = siguiente_real[d["imputado"]]
    usa[d["corregido"]] = d.loc[d["corregido"], "fecha"] + pd.DateOffset(months=1)
    return usa.reindex(dataset.index)


def historia_hasta(dataset: pd.DataFrame, origen: pd.Timestamp, info: pd.Series | None = None) -> pd.DataFrame:
    """Lo que se sabía al cierre del mes `origen`: filas hasta ese mes, y sin los precios que dependen de un
    mes posterior (un mes interpolado o corregido cerca del origen queda vacío)."""
    info = mes_de_informacion(dataset) if info is None else info
    d = dataset[dataset["fecha"] <= origen].copy()
    futuro = info.reindex(d.index) > origen
    d.loc[futuro, ["precio", "log_precio", "cambio_pct"]] = np.nan
    return d


# ---------------------------------------------------------------------------
# Backtesting
# ---------------------------------------------------------------------------

def fijar_semilla(semilla: int = SEMILLA, modelo=None) -> None:
    """Semilla fija para random, numpy y el modelo (si tiene atributo `semilla`). Se llama antes de cada
    entrenamiento, así el resultado de un origen no depende de los anteriores."""
    random.seed(semilla)
    np.random.seed(semilla)
    if modelo is not None and hasattr(modelo, "semilla"):
        modelo.semilla = semilla


def _revisar_pronostico(p: pd.DataFrame, nombre: str) -> pd.DataFrame:
    faltan = {"producto_id", "precio", "lim_inf", "lim_sup"} - set(p.columns)
    if faltan:
        raise ValueError(f"{nombre}.pronosticar() no devolvió {sorted(faltan)}")
    p = p[["producto_id", "precio", "lim_inf", "lim_sup"]].copy()
    if p["producto_id"].duplicated().any():
        raise ValueError(f"{nombre}.pronosticar() devolvió productos repetidos")
    # El intervalo no tiene que contener al pronóstico (un ingenuo estacional con tendencia fuerte no lo
    # contiene), pero sí estar ordenado y ser positivo.
    malos = p[~np.isfinite(p[["precio", "lim_inf", "lim_sup"]]).all(axis=1)
              | (p["lim_inf"] > p["lim_sup"]) | (p[["precio", "lim_inf"]] <= 0).any(axis=1)]
    if not malos.empty:
        raise ValueError(f"{nombre}.pronosticar() devolvió valores inválidos:\n{malos}")
    return p


def _pronosticos(modelo, dataset: pd.DataFrame, origenes: list[pd.Timestamp], horizontes: list[int],
                 semilla: int, info: pd.Series) -> pd.DataFrame:
    filas = []
    for origen in origenes:
        historia = historia_hasta(dataset, origen, info)
        fijar_semilla(semilla, modelo)
        modelo.entrenar(historia.copy())
        for h in horizontes:
            p = _revisar_pronostico(modelo.pronosticar(historia.copy(), h), modelo.nombre)
            p["origen"], p["horizonte"], p["fecha"] = origen, h, _mas_meses(origen, h)
            filas.append(p)
    return pd.concat(filas, ignore_index=True)


@dataclass
class ResultadoEvaluacion:
    modelo: str
    detalle: pd.DataFrame
    resumen: dict[str, pd.DataFrame]
    periodos: pd.DataFrame
    config: dict = field(default_factory=dict)


def evaluar_backtesting(modelo, dataset: pd.DataFrame, horizontes: list[int] = HORIZONTES,
                        referencia=None, semilla: int = SEMILLA,
                        periodos: pd.DataFrame | None = None) -> ResultadoEvaluacion:
    """Backtesting con origen móvil y ventana expansiva sobre el periodo de prueba.

    Para cada mes de origen t: entrena con todo lo que se sabía hasta t, pronostica t+h para cada horizonte
    y guarda los pronósticos que caen en el periodo de prueba del producto. Los orígenes empiezan
    max(horizontes) meses antes de la prueba, para que todos los horizontes cubran los mismos meses. La
    validación final nunca se toca.

    `referencia` es el modelo contra el que se mide la mejora (por omisión, Ingenuo()), evaluado en los
    mismos meses.
    """
    referencia = Ingenuo() if referencia is None else referencia
    periodos = definir_periodos(dataset) if periodos is None else periodos
    p = periodos.set_index("producto_id")

    # Sin la validación final: esas filas no existen para el backtesting. El mes de información se calcula
    # antes de quitarlas: un mes interpolado justo antes de la validación usa un precio de la validación.
    dataset = dataset.reset_index(drop=True)
    info = mes_de_informacion(dataset)
    corte = dataset["producto_id"].map(p["inicio_validacion"])
    sin_validacion = dataset[dataset["fecha"] < corte]

    primero = _mas_meses(periodos["inicio_prueba"].min(), -max(horizontes))
    ultimo = _mas_meses(periodos["fin_prueba"].max(), -1)
    origenes = list(pd.date_range(primero, ultimo, freq="MS"))

    pron = _pronosticos(modelo, sin_validacion, origenes, horizontes, semilla, info)
    ref = _pronosticos(referencia, sin_validacion, origenes, horizontes, semilla, info)
    ref = ref.rename(columns={"precio": "pronostico_ref", "lim_inf": "lim_inf_ref", "lim_sup": "lim_sup_ref"})

    # Solo los meses del periodo de prueba de cada producto.
    en_prueba = (pron["fecha"] >= pron["producto_id"].map(p["inicio_prueba"])) & \
                (pron["fecha"] <= pron["producto_id"].map(p["fin_prueba"]))
    det = pron[en_prueba].rename(columns={"precio": "pronostico"})
    det = det.merge(ref[["producto_id", "origen", "horizonte", "pronostico_ref"]],
                    on=["producto_id", "origen", "horizonte"], how="left")
    reales = sin_validacion[["producto_id", "fecha", "precio", "imputado", "corregido"]].rename(
        columns={"precio": "real"})
    det = det.merge(reales, on=["producto_id", "fecha"], how="left")
    det["modelo"] = modelo.nombre
    det["evaluable"] = det["real"].notna() & ~det["imputado"] & ~det["corregido"]   # solo precios reales
    det["error"] = det["pronostico"] - det["real"]
    det["error_abs"] = det["error"].abs()
    det["error_pct"] = det["error_abs"] / det["real"] * 100
    det["error_abs_ref"] = (det["pronostico_ref"] - det["real"]).abs()
    det["error_pct_ref"] = det["error_abs_ref"] / det["real"] * 100
    det["dentro_intervalo"] = (det["real"] >= det["lim_inf"]) & (det["real"] <= det["lim_sup"])
    det["ancho_intervalo_pct"] = (det["lim_sup"] - det["lim_inf"]) / det["pronostico"] * 100
    columnas = ["modelo", "producto_id", "origen", "fecha", "horizonte", "real", "pronostico", "lim_inf",
                "lim_sup", "error", "error_abs", "error_pct", "dentro_intervalo", "ancho_intervalo_pct",
                "pronostico_ref", "error_abs_ref", "error_pct_ref", "imputado", "corregido", "evaluable"]
    det = det[columnas].sort_values(["producto_id", "horizonte", "fecha"]).reset_index(drop=True)

    config = {"modelo": modelo.nombre, "referencia": referencia.nombre, "horizontes": list(horizontes),
              "semilla": semilla, "nivel_intervalo": NIVEL_INTERVALO, "ventana": "expansiva",
              "origenes": [f"{origenes[0]:%Y-%m}", f"{origenes[-1]:%Y-%m}"], "n_origenes": len(origenes),
              "meses_prueba": MESES_PRUEBA, "meses_prueba_corta": MESES_PRUEBA_CORTA,
              "meses_validacion": MESES_VALIDACION}
    return ResultadoEvaluacion(modelo.nombre, det, resumir(det), periodos, config)


def evaluar_validacion_final(modelo, dataset: pd.DataFrame, *, confirmar: bool = False,
                             semilla: int = SEMILLA, periodos: pd.DataFrame | None = None) -> pd.DataFrame:
    """Pronostica los 3 meses de validación final entrenando con todo hasta el fin de la prueba.

    Úsese UNA vez, con el modelo ganador ya elegido: si se usa para elegir, deja de servir para confirmar
    que no hubo sobreajuste a la prueba.
    """
    if not confirmar:
        raise RuntimeError("La validación final se usa una sola vez, con el modelo ganador ya elegido. "
                           "Llama con confirmar=True.")
    periodos = definir_periodos(dataset) if periodos is None else periodos
    origen = periodos["fin_prueba"].max()
    dataset = dataset.reset_index(drop=True)
    pron = _pronosticos(modelo, dataset, [origen], list(range(1, MESES_VALIDACION + 1)), semilla,
                        mes_de_informacion(dataset))
    reales = dataset[["producto_id", "fecha", "precio"]].rename(columns={"precio": "real"})
    out = pron.rename(columns={"precio": "pronostico"}).merge(reales, on=["producto_id", "fecha"], how="left")
    out["error_pct"] = (out["pronostico"] - out["real"]).abs() / out["real"] * 100
    out["dentro_intervalo"] = (out["real"] >= out["lim_inf"]) & (out["real"] <= out["lim_sup"])
    return out


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------

def _metricas(g: pd.DataFrame) -> pd.Series:
    g = g[g["evaluable"]]
    mape, mape_ref = g["error_pct"].mean(), g["error_pct_ref"].mean()
    return pd.Series({
        "n": len(g),
        "mape": mape,
        "mae": g["error_abs"].mean(),
        "cobertura_80": g["dentro_intervalo"].mean() * 100,
        "ancho_intervalo_pct": g["ancho_intervalo_pct"].mean(),
        "sesgo_pct": (g["error"] / g["real"]).mean() * 100,
        "mape_ingenuo": mape_ref,
        "mejora_vs_ingenuo_pct": (1 - mape / mape_ref) * 100 if mape_ref else np.nan,
    })


def resumir(detalle: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Métricas global, por horizonte, por producto y por producto y horizonte."""
    return {
        "global": _metricas(detalle).to_frame().T,
        "por_horizonte": detalle.groupby("horizonte").apply(_metricas, include_groups=False),
        "por_producto": detalle.groupby("producto_id").apply(_metricas, include_groups=False),
        "por_producto_horizonte": detalle.groupby(["producto_id", "horizonte"]).apply(_metricas,
                                                                                      include_groups=False),
    }


# ---------------------------------------------------------------------------
# Guardar
# ---------------------------------------------------------------------------

def guardar_resultados(res: ResultadoEvaluacion, destino: Path = DESTINO) -> Path:
    """Escribe en data/modelo/evaluacion/<modelo>/ la tabla detallada, los resúmenes, los periodos y la
    configuración. Son los archivos que se suben a MLflow con cada modelo."""
    carpeta = destino / res.modelo
    carpeta.mkdir(parents=True, exist_ok=True)
    res.detalle.to_csv(carpeta / "backtesting_detalle.csv", index=False, lineterminator="\n",
                       date_format="%Y-%m-%d", float_format="%.4f")
    for nombre, tabla in res.resumen.items():
        tabla.round(4).to_csv(carpeta / f"metricas_{nombre}.csv", lineterminator="\n")
    res.periodos.to_csv(carpeta / "periodos.csv", index=False, lineterminator="\n", date_format="%Y-%m")
    manifiesto = features.DESTINO / "manifiesto.json"
    config = dict(res.config)
    if manifiesto.exists():
        config["dataset_version"] = json.loads(manifiesto.read_text(encoding="utf-8"))["version"]
    config["global"] = {k: round(float(v), 4) for k, v in res.resumen["global"].iloc[0].items()}
    (carpeta / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    return carpeta


def registrar_en_mlflow(res: ResultadoEvaluacion, carpeta: Path) -> None:
    """Dentro de un run de MLflow activo: métricas globales y por horizonte, y los archivos de `carpeta`."""
    import mlflow

    g = res.resumen["global"].iloc[0]
    metricas = {f"bt_{k}": float(g[k]) for k in ["mape", "mae", "cobertura_80", "mejora_vs_ingenuo_pct"]}
    for h, fila in res.resumen["por_horizonte"].iterrows():
        metricas[f"bt_mape_h{h}"] = float(fila["mape"])
        metricas[f"bt_cobertura_80_h{h}"] = float(fila["cobertura_80"])
    mlflow.log_metrics(metricas)
    mlflow.log_params({"bt_semilla": res.config["semilla"], "bt_horizontes": res.config["horizontes"],
                       "bt_origenes": "/".join(res.config["origenes"])})
    mlflow.log_artifacts(str(carpeta), artifact_path="backtesting")


def cargar_dataset() -> pd.DataFrame:
    """data/modelo/dataset_modelo.parquet si existe; si no, lo construye con modelado.features."""
    ruta = features.DESTINO / "dataset_modelo.parquet"
    if ruta.exists():
        return pd.read_parquet(ruta)
    res = features.construir_dataset()
    features.guardar(res)
    return res.dataset


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    dataset = cargar_dataset()
    for modelo in [Ingenuo(), IngenuoEstacional()]:
        res = evaluar_backtesting(modelo, dataset)
        carpeta = guardar_resultados(res)
        g = res.resumen["global"].iloc[0]
        print(f"{modelo.nombre:<20} MAPE {g['mape']:.1f} %  cobertura 80 % = {g['cobertura_80']:.0f} %  "
              f"mejora vs ingenuo {g['mejora_vs_ingenuo_pct']:.1f} %  → {carpeta.relative_to(features.RAIZ)}")


if __name__ == "__main__":
    main()
