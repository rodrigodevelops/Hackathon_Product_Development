"""Lectura, validación y limpieza de los datos abiertos de precios del MAGA.

Este módulo no toca la base de datos: solo transforma el archivo del MAGA en una
tabla limpia que cumple el contrato 1. Así se puede probar sin Postgres.
"""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

COLUMNAS = ["Actor", "Periodicidad", "Mercado", "Producto", "Medida", "Fecha", "Moneda", "Precio"]
LLAVE = ["mercado", "producto", "medida"]
ID_VALIDO = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


@dataclass
class Resumen:
    """Lo que pasó con cada fila del archivo, para dejarlo registrado."""

    filas_leidas: int = 0
    otro_actor_o_periodicidad: int = 0
    otra_moneda: int = 0
    fecha_invalida: int = 0
    sin_precio: int = 0
    precio_no_positivo: int = 0
    fecha_ajustada_a_dia_1: int = 0
    duplicados_promediados: int = 0
    series_con_duplicados: list[str] = field(default_factory=list)
    filas_limpias: int = 0

    @property
    def filas_descartadas(self) -> int:
        return (self.otro_actor_o_periodicidad + self.otra_moneda + self.fecha_invalida
                + self.sin_precio + self.precio_no_positivo + self.duplicados_promediados)


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def leer_archivo(ruta: Path) -> pd.DataFrame:
    """Lee el CSV del MAGA, ya sea suelto o dentro del ZIP que publica el portal."""
    ruta = Path(ruta)
    if ruta.suffix.lower() == ".zip":
        with zipfile.ZipFile(ruta) as z:
            csvs = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if len(csvs) != 1:
                raise ValueError(f"Se esperaba un CSV dentro de {ruta.name}, se encontraron {len(csvs)}: {csvs}")
            contenido = z.read(csvs[0])
        return pd.read_csv(io.BytesIO(contenido), encoding="utf-8-sig", dtype=str)
    return pd.read_csv(ruta, encoding="utf-8-sig", dtype=str)


def validar_columnas(df: pd.DataFrame) -> None:
    faltan = [c for c in COLUMNAS if c not in df.columns]
    if faltan:
        raise ValueError(
            f"El archivo no tiene el formato esperado del MAGA. Faltan las columnas {faltan}. "
            f"Columnas encontradas: {list(df.columns)}"
        )


def limpiar(df: pd.DataFrame) -> tuple[pd.DataFrame, Resumen]:
    """Convierte el CSV crudo en precios limpios: una fila por serie y mes."""
    validar_columnas(df)
    r = Resumen(filas_leidas=len(df))
    df = df[COLUMNAS].copy()
    for c in ["Actor", "Periodicidad", "Mercado", "Producto", "Medida", "Moneda"]:
        df[c] = df[c].astype("string").str.strip()

    # Solo precios mensuales al mayorista en quetzales, que es lo que define el contrato.
    ok = (df["Actor"] == "Mayorista") & (df["Periodicidad"] == "Mensual")
    r.otro_actor_o_periodicidad = int((~ok).sum())
    df = df[ok]
    ok = df["Moneda"] == "GTQ"
    r.otra_moneda = int((~ok).sum())
    df = df[ok]

    df["Fecha"] = pd.to_datetime(df["Fecha"], format="%Y-%m-%d", errors="coerce")
    r.fecha_invalida = int(df["Fecha"].isna().sum())
    df = df.dropna(subset=["Fecha"])

    # El MAGA usa celdas vacías para los meses sin oferta o sin monitoreo.
    df["Precio"] = pd.to_numeric(df["Precio"], errors="coerce")
    r.sin_precio = int(df["Precio"].isna().sum())
    df = df.dropna(subset=["Precio"])
    r.precio_no_positivo = int((df["Precio"] <= 0).sum())
    df = df[df["Precio"] > 0]

    dia_1 = df["Fecha"].dt.to_period("M").dt.to_timestamp()
    r.fecha_ajustada_a_dia_1 = int((dia_1 != df["Fecha"]).sum())
    df["Fecha"] = dia_1

    df = df.rename(columns={"Mercado": "mercado", "Producto": "producto", "Medida": "medida",
                            "Fecha": "fecha", "Precio": "precio"})
    df = df[LLAVE + ["fecha", "precio"]]

    # Algunas series traen dos filas para el mismo mes (p. ej. una cebolla importada).
    # El contrato pide una sola: se promedian y se deja registrado.
    llave_mes = LLAVE + ["fecha"]
    dup = df.duplicated(llave_mes, keep=False)
    if dup.any():
        r.series_con_duplicados = sorted(
            {f"{m} | {p} | {u}" for m, p, u in df.loc[dup, LLAVE].itertuples(index=False)}
        )
        antes = len(df)
        df = df.groupby(llave_mes, as_index=False)["precio"].mean()
        r.duplicados_promediados = antes - len(df)

    df["precio"] = df["precio"].round(2)
    df = df.sort_values(llave_mes).reset_index(drop=True)
    r.filas_limpias = len(df)
    return df, r


def slug(texto: str) -> str:
    """'Maíz blanco, de primera' -> 'maiz-blanco-de-primera'."""
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", sin_tildes.lower()).strip("-")


def id_automatico(mercado: str, producto: str, medida: str) -> str:
    """Id para las series que no están en productos.yml. Lleva '--' entre partes,
    así nunca choca con un id corto elegido por el equipo."""
    return f"{slug(mercado)}--{slug(producto)}--{slug(medida)}"


def leer_config(ruta: Path) -> pd.DataFrame:
    """Lee productos.yml y revisa que esté bien escrito."""
    with open(ruta, encoding="utf-8") as f:
        datos = yaml.safe_load(f) or {}
    filas = datos.get("productos") or []
    if not filas:
        raise ValueError(f"{ruta} no tiene ninguna serie en 'productos'.")
    cfg = pd.DataFrame(filas)
    faltan = {"id", "mercado", "producto", "medida"} - set(cfg.columns)
    if faltan:
        raise ValueError(f"A {ruta} le faltan los campos {sorted(faltan)}.")
    if "grupo" not in cfg.columns:
        cfg["grupo"] = None
    malos = [i for i in cfg["id"] if not ID_VALIDO.match(str(i))]
    if malos:
        raise ValueError(f"Ids no válidos en {ruta} (solo minúsculas, números y guiones): {malos}")
    for col, nombre in [("id", "ids"), (LLAVE, "series")]:
        rep = cfg[cfg.duplicated(col, keep=False)]
        if not rep.empty:
            raise ValueError(f"Hay {nombre} repetidos en {ruta}:\n{rep.to_string(index=False)}")
    return cfg[["id", "grupo"] + LLAVE]


def catalogo(precios: pd.DataFrame, cfg: pd.DataFrame) -> pd.DataFrame:
    """Arma la tabla productos: todas las series del archivo, con id corto y
    activo=True para las de productos.yml e id automático para las demás."""
    series = precios[LLAVE].drop_duplicates()
    no_estan = cfg.merge(series, on=LLAVE, how="left", indicator=True)
    no_estan = no_estan[no_estan["_merge"] == "left_only"]
    if not no_estan.empty:
        raise ValueError(
            "Estas series de productos.yml no existen en el archivo del MAGA. "
            "Revisa que mercado, producto y medida estén escritos exactamente igual:\n"
            + no_estan[["id"] + LLAVE].to_string(index=False)
        )
    cat = series.merge(cfg, on=LLAVE, how="left")
    cat["activo"] = cat["id"].notna()
    sin_id = cat["id"].isna()
    cat.loc[sin_id, "id"] = [id_automatico(*t) for t in cat.loc[sin_id, LLAVE].itertuples(index=False)]
    rep = cat[cat.duplicated("id", keep=False)]
    if not rep.empty:
        raise ValueError(f"Dos series generaron el mismo id:\n{rep.to_string(index=False)}")
    cat["grupo"] = cat["grupo"].where(cat["grupo"].notna(), None)
    return cat[["id"] + LLAVE + ["grupo", "activo"]].sort_values("id").reset_index(drop=True)
