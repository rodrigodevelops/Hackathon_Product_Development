"""Preparación de la serie para el modelo: una tabla por producto y mes, sin huecos ni fuga de información.

Uso (desde la raíz del repositorio):
    python -m modelado.features                     # los 20 primeros de modelado/seleccion_productos.csv
    python -m modelado.features --max-prioridad 43  # todos los productos con prioridad

Escribe en data/modelo/:
    dataset_modelo.parquet   la tabla para entrenar (una fila por producto y mes)
    correcciones.csv         cada valor atípico corregido: producto, mes, valor original y corregido
    series.csv               qué pasó con cada producto: meses, interpolados, recorte o descarte
    manifiesto.json          filas, rango de fechas, fuente y versión del dataset

Pasos de construir_dataset():
    1. Calendario completo de meses por producto: los meses sin dato quedan vacíos.
    2. Errores de captura: un precio 3 veces mayor o menor que el mes anterior y el siguiente se
       reemplaza por el promedio de los dos, salvo durante un evento de ingest/eventos.yml.
    3. Huecos: de 1 o 2 meses se interpolan; si hay uno más largo, la serie empieza después del último.
       Si lo que queda es muy corto, el producto se descarta.
    4. log_precio y cambio porcentual mensual.
    5. Calendario: mes, trimestre y época de lluvia.
    6. Rezagos del log del precio (1, 2, 3, 6 y 12 meses) y promedio móvil de 3 meses, por producto.
    7. Lluvia de la región productora (anomalía, con rezago).
    8. Eventos de ingest/eventos.yml como variables 0/1.

Fuga de información: los rezagos se calculan con el último precio REAL conocido. Un mes interpolado o
corregido usa el mes siguiente, así que no se usa como rezago (se repite el último valor real anterior).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parent.parent
PROCESADO = RAIZ / "data" / "procesado"
DESTINO = RAIZ / "data" / "modelo"
CACHE = RAIZ / "data" / "cache"           # descargas (fuera de git y de DVC)
SELECCION = RAIZ / "modelado" / "seleccion_productos.csv"
EVENTOS_YML = RAIZ / "ingest" / "eventos.yml"
ZONAS_YML = RAIZ / "ingest" / "zonas.yml"
REGIONES_YML = RAIZ / "modelado" / "regiones_productos.yml"

MAX_HUECO_INTERPOLAR = 2      # meses seguidos sin dato que se rellenan
MIN_MESES = 60                # largo mínimo de la serie después de recortar
FACTOR_PICO = 3               # un pico es 3 veces mayor o menor que sus dos vecinos
REZAGOS = [1, 2, 3, 6, 12]
REZAGOS_LLUVIA = [1, 2, 3]
TIPOS_EVENTO = ["clima", "social", "sanitario", "economico"]   # los de db/init/02_externas.sql
MESES_LLUVIA = range(5, 11)   # mayo a octubre


# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------

def cargar_precios(fuente: str = "auto") -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Precios limpios y catálogo de series.

    fuente="procesado" lee data/procesado/ (lo que versiona DVC y lo que usa Airflow).
    fuente="maga" descarga el archivo vigente del MAGA y lo limpia con ingest.maga.
    fuente="auto" usa data/procesado/ si existe y, si no, el MAGA.
    """
    if fuente in ("auto", "procesado") and (PROCESADO / "precios.csv").exists():
        precios = pd.read_csv(PROCESADO / "precios.csv", parse_dates=["fecha"])
        productos = pd.read_csv(PROCESADO / "productos.csv")
        return precios, productos, "data/procesado"
    if fuente == "procesado":
        raise FileNotFoundError("No existe data/procesado/precios.csv: corre `dvc pull` o el DAG.")

    from ingest import maga
    from ingest.descargar import descargar

    archivo = descargar(CACHE)
    limpio, _ = maga.limpiar(maga.leer_archivo(archivo))
    productos = maga.catalogo(limpio, maga.leer_config(RAIZ / "ingest" / "productos.yml"))
    precios = (limpio.merge(productos[["id", *maga.LLAVE]], on=maga.LLAVE)
                     .rename(columns={"id": "producto_id"})[["producto_id", "fecha", "precio"]])
    return precios, productos, f"MAGA ({archivo.name})"


def cargar_seleccion(max_prioridad: int | None = 20, ruta: Path = SELECCION) -> pd.DataFrame:
    """Productos de modelado/seleccion_productos.csv con prioridad <= max_prioridad (None: todos)."""
    sel = pd.read_csv(ruta)
    if max_prioridad is not None:
        sel = sel[sel["prioridad"] <= max_prioridad]
    return sel[["prioridad", "id", "grupo", "mercado", "producto", "medida"]].reset_index(drop=True)


def series_seleccionadas(precios: pd.DataFrame, productos: pd.DataFrame,
                         seleccion: pd.DataFrame) -> pd.DataFrame:
    """Precios de las series elegidas, con el id corto de la selección como producto_id."""
    llave = ["mercado", "producto", "medida"]
    mapa = seleccion.merge(productos[["id", *llave]].rename(columns={"id": "serie_id"}), on=llave, how="left")
    faltan = mapa[mapa["serie_id"].isna()]
    if not faltan.empty:
        raise ValueError(f"Estas series de la selección no están en los datos:\n{faltan[['id', *llave]]}")
    out = precios.merge(mapa[["serie_id", "id", "grupo"]], left_on="producto_id", right_on="serie_id")
    out = out.drop(columns=["producto_id", "serie_id"]).rename(columns={"id": "producto_id"})
    out["fecha"] = pd.to_datetime(out["fecha"])
    return out[["producto_id", "grupo", "fecha", "precio"]].sort_values(["producto_id", "fecha"])


def cargar_eventos(ruta: Path = EVENTOS_YML) -> pd.DataFrame:
    """Eventos de ingest/eventos.yml con su primer y último mes (día 1)."""
    with open(ruta, encoding="utf-8") as f:
        ev = pd.DataFrame(yaml.safe_load(f)["eventos"])
    ev["desde"] = pd.to_datetime(ev["inicio"]).dt.to_period("M").dt.to_timestamp()
    ev["hasta"] = pd.to_datetime(ev["fin"]).dt.to_period("M").dt.to_timestamp()
    return ev[["id", "nombre", "tipo", "desde", "hasta"]]


def cargar_regiones(ruta: Path = REGIONES_YML) -> dict[str, str]:
    """producto_id -> región productora (los productos sin región no aparecen)."""
    with open(ruta, encoding="utf-8") as f:
        datos = yaml.safe_load(f)
    return {p: region for region, prods in datos["regiones"].items() for p in prods}


def cargar_lluvia(fuente: str = "auto") -> pd.DataFrame:
    """Lluvia mensual promedio por región (region, fecha, lluvia_mm).

    Con data/procesado/clima_region.csv usa ese archivo (vista v_clima_region). Si no existe, descarga
    la lluvia de cada zona de ingest/zonas.yml desde Open-Meteo con ingest.clima y promedia por región,
    igual que la vista. La descarga queda en data/cache/clima_zona.csv.
    """
    archivo = PROCESADO / "clima_region.csv"
    if fuente in ("auto", "procesado") and archivo.exists():
        lluvia = pd.read_csv(archivo, parse_dates=["fecha"])
        return lluvia[["region", "fecha", "lluvia_mm"]]
    if fuente == "procesado":
        raise FileNotFoundError("No existe data/procesado/clima_region.csv: corre `dvc pull` o el DAG.")

    cache = CACHE / "clima_zona.csv"
    if cache.exists():
        por_zona = pd.read_csv(cache, parse_dates=["fecha"])
    else:
        import requests

        from ingest import clima

        config, zonas = clima.leer_zonas(ZONAS_YML)
        fin = clima.ultimo_mes_completo()
        desde = date.fromisoformat(str(config["desde"]))
        sesion = requests.Session()
        partes = []
        for z in zonas.itertuples(index=False):
            m = clima.mensual(clima.pedir(z.lat, z.lon, desde, fin, config["modelo"], sesion))
            partes.append(m.assign(zona_id=z.id, region=z.region))
        por_zona = pd.concat(partes, ignore_index=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        por_zona.to_csv(cache, index=False)
    lluvia = por_zona.groupby(["region", "fecha"], as_index=False)["lluvia_mm"].mean()
    lluvia["lluvia_mm"] = lluvia["lluvia_mm"].round(1)
    return lluvia


# ---------------------------------------------------------------------------
# Pasos
# ---------------------------------------------------------------------------

def calendario_completo(serie: pd.DataFrame) -> pd.DataFrame:
    """Paso 1: un mes por fila desde el primero hasta el último de cada producto; sin dato = vacío."""
    partes = []
    for (pid, grupo), g in serie.groupby(["producto_id", "grupo"], sort=True):
        s = g.set_index("fecha")["precio"].sort_index()
        meses = pd.date_range(s.index.min(), s.index.max(), freq="MS")
        partes.append(pd.DataFrame({"producto_id": pid, "grupo": grupo, "fecha": meses,
                                    "precio": s.reindex(meses).to_numpy()}))
    return pd.concat(partes, ignore_index=True)


def meses_con_evento(eventos: pd.DataFrame, meses_despues: int = 1) -> set:
    """Meses de cada evento más los `meses_despues` siguientes (ahí un pico puede ser real)."""
    meses = set()
    for e in eventos.itertuples(index=False):
        meses.update(pd.date_range(e.desde, e.hasta + pd.DateOffset(months=meses_despues), freq="MS"))
    return meses


def corregir_picos(df: pd.DataFrame, protegidos: set, factor: float = FACTOR_PICO
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paso 2: corrige los errores evidentes de captura.

    Un pico es un precio `factor` veces mayor (o menor) que el mes anterior Y que el siguiente, con los
    dos vecinos presentes. Se reemplaza por el promedio de los vecinos, salvo en un mes protegido
    (evento o mes siguiente), porque esos picos los explican las variables de eventos.
    """
    df = df.copy()
    df["corregido"] = False
    g = df.groupby("producto_id")["precio"]
    ant, sig = g.shift(1), g.shift(-1)
    r_ant, r_sig = df["precio"] / ant, df["precio"] / sig
    pico = (((r_ant >= factor) & (r_sig >= factor)) | ((r_ant <= 1 / factor) & (r_sig <= 1 / factor)))
    pico &= ~df["fecha"].isin(protegidos)

    correcciones = df.loc[pico, ["producto_id", "fecha", "precio"]].rename(columns={"precio": "valor_original"})
    correcciones["valor_corregido"] = ((ant + sig) / 2)[pico].round(2)
    correcciones["anterior"], correcciones["siguiente"] = ant[pico], sig[pico]
    correcciones["motivo"] = f"pico aislado: ×{factor} o más contra el mes anterior y el siguiente"
    df.loc[pico, "precio"] = correcciones["valor_corregido"]
    df.loc[pico, "corregido"] = True
    return df, correcciones.reset_index(drop=True)


def _tramos_vacios(vacio: pd.Series) -> list[tuple[int, int]]:
    """(inicio, largo) de cada tramo de valores True seguidos, en posiciones."""
    tramos, inicio = [], None
    for i, v in enumerate(vacio.to_numpy()):
        if v and inicio is None:
            inicio = i
        elif not v and inicio is not None:
            tramos.append((inicio, i - inicio))
            inicio = None
    if inicio is not None:
        tramos.append((inicio, len(vacio) - inicio))
    return tramos


def tratar_huecos(df: pd.DataFrame, max_hueco: int = MAX_HUECO_INTERPOLAR, min_meses: int = MIN_MESES
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paso 3: interpola los huecos cortos, recorta después del último hueco largo y descarta las
    series que quedan muy cortas. Devuelve el dataset y un reporte por producto."""
    partes, reporte = [], []
    for pid, g in df.groupby("producto_id", sort=True):
        g = g.sort_values("fecha").reset_index(drop=True)
        vacio = g["precio"].isna()
        largos = [(i, n) for i, n in _tramos_vacios(vacio) if n > max_hueco]
        info = {"producto_id": pid, "desde_original": g["fecha"].min(), "hasta": g["fecha"].max(),
                "meses_sin_dato": int(vacio.sum()), "hueco_mas_largo": max([n for _, n in _tramos_vacios(vacio)] or [0]),
                "recortada_desde": pd.NaT}
        if largos:
            i, n = largos[-1]
            g = g.iloc[i + n:].reset_index(drop=True)
            info["recortada_desde"] = g["fecha"].min()
        if len(g) < min_meses:
            reporte.append({**info, "meses": len(g), "interpolados": 0,
                            "estado": f"descartado: {len(g)} meses después del recorte (mínimo {min_meses})"})
            continue
        g["imputado"] = g["precio"].isna()
        g["precio"] = g["precio"].interpolate(method="linear", limit_area="inside").round(2)
        estado = "recortado" if largos else "completo"
        reporte.append({**info, "meses": len(g), "interpolados": int(g["imputado"].sum()), "estado": estado})
        partes.append(g)
    return pd.concat(partes, ignore_index=True), pd.DataFrame(reporte)


def agregar_transformaciones(df: pd.DataFrame) -> pd.DataFrame:
    """Paso 4: log del precio y cambio porcentual contra el mes anterior."""
    df = df.copy()
    df["log_precio"] = np.log(df["precio"])
    df["cambio_pct"] = (df.groupby("producto_id")["precio"].pct_change() * 100).round(3)
    return df


def agregar_calendario(df: pd.DataFrame) -> pd.DataFrame:
    """Paso 5: mes, trimestre y época de lluvia (1 de mayo a octubre)."""
    df = df.copy()
    df["mes"] = df["fecha"].dt.month
    df["trimestre"] = df["fecha"].dt.quarter
    df["epoca_lluvia"] = df["mes"].isin(MESES_LLUVIA).astype(int)
    return df


def agregar_rezagos(df: pd.DataFrame) -> pd.DataFrame:
    """Paso 6: rezagos del log del precio y promedio móvil de 3 meses, siempre por producto.

    Se calculan con log_conocido: el último log del precio REAL hasta ese mes. Un mes interpolado o
    corregido depende del mes siguiente; si se usara como rezago, la fila de ese mes siguiente
    contendría su propio precio.
    """
    df = df.sort_values(["producto_id", "fecha"]).copy()
    real = df["log_precio"].where(~(df["imputado"] | df["corregido"]))
    df["log_conocido"] = real.groupby(df["producto_id"]).ffill()
    g = df.groupby("producto_id")["log_conocido"]
    for k in REZAGOS:
        df[f"lag_{k}"] = g.shift(k)
    df["media_movil_3"] = df.groupby("producto_id")["lag_1"].transform(lambda s: s.rolling(3).mean())
    return df.drop(columns="log_conocido")


def anomalia_lluvia(lluvia: pd.DataFrame) -> pd.DataFrame:
    """Lluvia del mes menos el promedio de ese mismo mes en los años ANTERIORES (mm).

    Con el promedio de los años anteriores (y no de toda la serie) la anomalía de un mes no usa
    información de años futuros. El primer año de cada región queda vacío.
    """
    ll = lluvia.sort_values(["region", "fecha"]).copy()
    ll["mes"] = ll["fecha"].dt.month
    previo = ll.groupby(["region", "mes"])["lluvia_mm"].transform(lambda s: s.shift(1).expanding().mean())
    ll["lluvia_anom_mm"] = (ll["lluvia_mm"] - previo).round(1)
    return ll[["region", "fecha", "lluvia_mm", "lluvia_anom_mm"]]


def agregar_lluvia(df: pd.DataFrame, lluvia: pd.DataFrame, regiones: dict[str, str]) -> pd.DataFrame:
    """Paso 7: anomalía de lluvia de la región productora con rezago de 1, 2 y 3 meses."""
    df = df.copy()
    df["region_clima"] = df["producto_id"].map(regiones)
    anom = anomalia_lluvia(lluvia)
    for k in REZAGOS_LLUVIA:
        a = anom[["region", "fecha", "lluvia_anom_mm"]].copy()
        a["fecha"] = a["fecha"] + pd.DateOffset(months=k)   # el dato del mes t-k se usa en el mes t
        a = a.rename(columns={"region": "region_clima", "lluvia_anom_mm": f"lluvia_anom_lag_{k}"})
        df = df.merge(a, on=["region_clima", "fecha"], how="left")
    return df


def agregar_eventos(df: pd.DataFrame, eventos: pd.DataFrame) -> pd.DataFrame:
    """Paso 8: una variable 0/1 por tipo de evento (1 en los meses que toca el evento)."""
    df = df.copy()
    for tipo in TIPOS_EVENTO:
        meses = meses_con_evento(eventos[eventos["tipo"] == tipo], meses_despues=0)
        df[f"evento_{tipo}"] = df["fecha"].isin(meses).astype(int)
    return df


# ---------------------------------------------------------------------------
# Todo junto
# ---------------------------------------------------------------------------

@dataclass
class Resultado:
    dataset: pd.DataFrame
    correcciones: pd.DataFrame
    series: pd.DataFrame
    fuente: str = ""
    externas: dict = field(default_factory=dict)


COLUMNAS = ["producto_id", "grupo", "fecha", "precio", "imputado", "corregido", "log_precio", "cambio_pct",
            "mes", "trimestre", "epoca_lluvia", *[f"lag_{k}" for k in REZAGOS], "media_movil_3",
            "region_clima", *[f"lluvia_anom_lag_{k}" for k in REZAGOS_LLUVIA],
            *[f"evento_{t}" for t in TIPOS_EVENTO]]


def construir_dataset(max_prioridad: int | None = 20, fuente: str = "auto", con_lluvia: bool = True,
                      precios: pd.DataFrame | None = None, seleccion: pd.DataFrame | None = None,
                      eventos: pd.DataFrame | None = None, lluvia: pd.DataFrame | None = None,
                      regiones: dict | None = None) -> Resultado:
    """Construye la tabla para el modelo: una fila por producto y mes.

    Sin argumentos carga todo solo (data/procesado o el MAGA, la selección, los eventos y la lluvia).
    Para pruebas, o para la API y Airflow, se pueden pasar las tablas ya cargadas:
        precios:   producto_id, grupo, fecha, precio (producto_id = id corto de la selección)
        eventos:   como cargar_eventos();  lluvia: como cargar_lluvia();  regiones: como cargar_regiones()
    """
    origen = "datos recibidos"
    if precios is None:
        crudos, productos, origen = cargar_precios(fuente)
        seleccion = cargar_seleccion(max_prioridad) if seleccion is None else seleccion
        precios = series_seleccionadas(crudos, productos, seleccion)
    eventos = cargar_eventos() if eventos is None else eventos

    df = calendario_completo(precios)
    df, correcciones = corregir_picos(df, meses_con_evento(eventos))
    df, series = tratar_huecos(df)
    df = agregar_transformaciones(df)
    df = agregar_calendario(df)
    df = agregar_rezagos(df)

    externas = {"lluvia": "no incluida"}
    if con_lluvia:
        lluvia = cargar_lluvia(fuente) if lluvia is None else lluvia
        regiones = cargar_regiones() if regiones is None else regiones
        df = agregar_lluvia(df, lluvia, regiones)
        externas["lluvia"] = f"hasta {lluvia['fecha'].max():%Y-%m}"
    else:
        df["region_clima"] = None
        for k in REZAGOS_LLUVIA:
            df[f"lluvia_anom_lag_{k}"] = np.nan
    for nombre in ["roni", "tipo_cambio", "petroleo"]:
        externas[nombre] = "no existe en el repositorio"

    df = agregar_eventos(df, eventos)
    df = df[COLUMNAS].sort_values(["producto_id", "fecha"]).reset_index(drop=True)
    return Resultado(df, correcciones, series, origen, externas)


def filas_para_entrenar(df: pd.DataFrame) -> pd.DataFrame:
    """Quita las primeras filas de cada producto, que no tienen todos los rezagos. No las rellena."""
    return df.dropna(subset=[f"lag_{k}" for k in REZAGOS] + ["media_movil_3"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Diccionario de variables
# ---------------------------------------------------------------------------

VARIABLES = [
    # nombre, descripción, fuente, rezago, uso
    ("producto_id", "Id corto del producto (el de la selección y de ingest/productos.yml)",
     "modelado/seleccion_productos.csv", "-", "identificador"),
    ("grupo", "Grupo de alimentos: granos, vegetales, frutas, pecuarios, hierbas", "modelado/seleccion_productos.csv",
     "-", "identificador"),
    ("fecha", "Mes, siempre el día 1", "MAGA", "-", "identificador"),
    ("precio", "Precio mensual al mayorista en GTQ, ya interpolado o corregido", "MAGA", "0 (mes actual)",
     "objetivo (en quetzales)"),
    ("imputado", "True si el precio se interpoló (hueco de 1 o 2 meses)", "calculado", "-", "control"),
    ("corregido", "True si el precio era un error de captura y se corrigió (ver correcciones.csv)", "calculado", "-",
     "control"),
    ("log_precio", "Logaritmo natural del precio. El modelo lo pronostica; se regresa a quetzales con exp()",
     "calculado", "0 (mes actual)", "objetivo"),
    ("cambio_pct", "Cambio porcentual del precio contra el mes anterior", "calculado", "0 (mes actual)",
     "volatilidad y alertas; no usar como predictor del mismo mes"),
    ("mes", "Mes del año, 1 a 12", "calendario", "0 (se conoce de antemano)", "predictor"),
    ("trimestre", "Trimestre, 1 a 4", "calendario", "0 (se conoce de antemano)", "predictor"),
    ("epoca_lluvia", "1 de mayo a octubre, 0 de noviembre a abril", "calendario", "0 (se conoce de antemano)",
     "predictor"),
    *[(f"lag_{k}", f"log del precio real de hace {k} {'mes' if k == 1 else 'meses'} (último valor real conocido)",
       "calculado", f"{k}", "predictor") for k in REZAGOS],
    ("media_movil_3", "Promedio de lag_1, lag_2 y lag_3 (solo meses pasados)", "calculado", "1 a 3", "predictor"),
    ("region_clima", "Región productora usada para la lluvia; vacía si el producto no depende de la lluvia local",
     "modelado/regiones_productos.yml", "-", "identificador"),
    *[(f"lluvia_anom_lag_{k}", f"Lluvia de la región hace {k} {'mes' if k == 1 else 'meses'} menos el promedio de "
       "ese mes en los años anteriores (mm)", "Open-Meteo ERA5 (ingest/clima.py, data/procesado/clima_region.csv)",
       f"{k}", "predictor") for k in REZAGOS_LLUVIA],
    *[(f"evento_{t}", f"1 si el mes está dentro de un evento de tipo {t}", "ingest/eventos.yml",
       "0 (escenario: en el pronóstico normal vale 0)", "predictor de escenario") for t in TIPOS_EVENTO],
]


def diccionario() -> pd.DataFrame:
    d = pd.DataFrame(VARIABLES, columns=["nombre", "descripcion", "fuente", "rezago_meses", "uso"])
    assert list(d["nombre"]) == COLUMNAS, "El diccionario no coincide con las columnas del dataset"
    return d


def escribir_diccionario(ruta: Path) -> None:
    d = diccionario()
    filas = ["| Variable | Descripción | Fuente | Rezago (meses) | Uso |", "|---|---|---|---|---|"]
    filas += [f"| `{r.nombre}` | {r.descripcion} | {r.fuente} | {r.rezago_meses} | {r.uso} |"
              for r in d.itertuples()]
    ruta.write_text("# Diccionario de variables: `data/modelo/dataset_modelo.parquet`\n\n"
                    "Generado con `modelado.features.escribir_diccionario()`. "
                    "Variables externas que no existen en el repositorio y no se incluyen: "
                    "RONI, tipo de cambio y petróleo.\n\n" + "\n".join(filas) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Guardar
# ---------------------------------------------------------------------------

def guardar(res: Resultado, destino: Path = DESTINO) -> dict:
    destino.mkdir(parents=True, exist_ok=True)
    ruta = destino / "dataset_modelo.parquet"
    res.dataset.to_parquet(ruta, index=False)
    res.correcciones.to_csv(destino / "correcciones.csv", index=False, lineterminator="\n")
    res.series.to_csv(destino / "series.csv", index=False, lineterminator="\n")
    # Versión: huella del contenido (no del archivo, que cambia con la versión de pyarrow).
    huella = hashlib.sha256(pd.util.hash_pandas_object(res.dataset, index=False).values.tobytes()).hexdigest()
    manifiesto = {
        "filas": len(res.dataset), "productos": int(res.dataset["producto_id"].nunique()),
        "desde": f"{res.dataset['fecha'].min():%Y-%m}", "hasta": f"{res.dataset['fecha'].max():%Y-%m}",
        "filas_para_entrenar": len(filas_para_entrenar(res.dataset)),
        "correcciones": len(res.correcciones), "fuente_precios": res.fuente, "externas": res.externas,
        "version": huella[:12],
    }
    (destino / "manifiesto.json").write_text(json.dumps(manifiesto, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    return manifiesto


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-prioridad", type=int, default=20, help="productos con prioridad <= N (0 = todos)")
    ap.add_argument("--fuente", choices=["auto", "procesado", "maga"], default="auto")
    ap.add_argument("--sin-lluvia", action="store_true")
    args = ap.parse_args(argv)
    res = construir_dataset(args.max_prioridad or None, args.fuente, not args.sin_lluvia)
    m = guardar(res)
    print(json.dumps(m, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
