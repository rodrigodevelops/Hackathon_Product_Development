"""Descarga del clima diario de Open-Meteo y resumen mensual por zona.

API de datos históricos: https://open-meteo.com/en/docs/historical-weather-api
Uso gratuito no comercial; hay que citar a Open-Meteo y a ERA5 como fuente.
"""

from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
import yaml

URL = "https://archive-api.open-meteo.com/v1/archive"
VARIABLES = ["precipitation_sum", "temperature_2m_mean"]
UMBRAL_LLUVIA_MM = 1.0       # un "día con lluvia" es uno con 1 mm o más
RETRASO_DIAS = 6             # ERA5 se publica con unos 5 días de retraso


def leer_zonas(ruta: Path) -> tuple[dict, pd.DataFrame]:
    with open(ruta, encoding="utf-8") as f:
        datos = yaml.safe_load(f) or {}
    fuente = datos.get("fuente") or {}
    zonas = pd.DataFrame(datos.get("zonas") or [])
    if zonas.empty:
        raise ValueError(f"{ruta} no tiene zonas.")
    faltan = {"id", "nombre", "region", "lat", "lon"} - set(zonas.columns)
    if faltan:
        raise ValueError(f"A las zonas de {ruta} les faltan los campos {sorted(faltan)}.")
    if zonas["id"].duplicated().any():
        raise ValueError(f"Hay ids de zona repetidos en {ruta}: {zonas.loc[zonas['id'].duplicated(), 'id'].tolist()}")
    fuera = zonas[~zonas["lat"].between(13.5, 18.0) | ~zonas["lon"].between(-92.5, -88.0)]
    if not fuera.empty:
        raise ValueError(f"Estas zonas tienen coordenadas fuera de Guatemala:\n{fuera.to_string(index=False)}")
    fuente.setdefault("modelo", "era5")
    fuente.setdefault("desde", "1997-01-01")
    return fuente, zonas[["id", "nombre", "region", "lat", "lon"]]


def ultimo_mes_completo(hoy: date | None = None) -> date:
    """Último día del mes más reciente que ya tiene todos sus días publicados."""
    disponible = (hoy or date.today()) - timedelta(days=RETRASO_DIAS)
    primero_del_mes = disponible.replace(day=1)
    siguiente = (disponible + timedelta(days=1)).replace(day=1)
    if siguiente != primero_del_mes:      # 'disponible' es el último día de su mes
        return disponible
    return primero_del_mes - timedelta(days=1)


def inicio_zona(tiene_datos: bool, desde: date, fin: date, meses: int | None) -> date:
    """Desde cuándo descargar una zona: los últimos `meses` si ya tiene datos,
    o toda la historia desde `desde` si todavía no tiene ninguno."""
    if meses and tiene_datos:
        return (pd.Timestamp(fin.replace(day=1)) - pd.DateOffset(months=meses - 1)).date()
    return desde


def pedir(lat: float, lon: float, inicio: date, fin: date, modelo: str,
          sesion: requests.Session | None = None, reintentos: int = 3) -> pd.DataFrame:
    """Clima diario de un punto. Reintenta si Open-Meteo pide esperar (429) o falla la red."""
    sesion = sesion or requests.Session()
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": inicio.isoformat(), "end_date": fin.isoformat(),
        "daily": ",".join(VARIABLES), "timezone": "America/Guatemala", "models": modelo,
    }
    for intento in range(1, reintentos + 1):
        try:
            r = sesion.get(URL, params=params, timeout=120)
        except requests.RequestException:
            if intento == reintentos:
                raise
            time.sleep(5 * intento)
            continue
        if r.status_code == 429 and intento < reintentos:
            time.sleep(60)
            continue
        datos = r.json()
        if r.status_code != 200 or datos.get("error"):
            raise RuntimeError(f"Open-Meteo respondió {r.status_code}: {datos.get('reason', r.text[:200])}")
        return a_tabla(datos)
    raise RuntimeError("Open-Meteo no respondió después de varios intentos.")


def a_tabla(datos: dict) -> pd.DataFrame:
    """Convierte la respuesta JSON en una tabla diaria. Acepta los nombres con o
    sin sufijo de modelo (precipitation_sum o precipitation_sum_era5_land)."""
    diario = datos.get("daily") or {}
    if "time" not in diario:
        raise RuntimeError("La respuesta de Open-Meteo no trae datos diarios.")
    tabla = {"fecha": pd.to_datetime(diario["time"])}
    for var, nombre in [("precipitation_sum", "lluvia_mm"), ("temperature_2m_mean", "temp_c")]:
        clave = next((k for k in diario if k == var or k.startswith(var + "_")), None)
        if clave is None:
            raise RuntimeError(f"La respuesta de Open-Meteo no trae {var}. Claves: {list(diario)}")
        tabla[nombre] = pd.to_numeric(pd.Series(diario[clave]), errors="coerce")
    return pd.DataFrame(tabla)


def diagnostico(diario: pd.DataFrame) -> str:
    """Explica qué trajo la respuesta, para entender por qué no quedó ningún mes completo."""
    if diario.empty:
        return "la respuesta no trajo ningún día"
    partes = [f"{len(diario)} días ({diario['fecha'].min():%Y-%m-%d} a {diario['fecha'].max():%Y-%m-%d})"]
    for col, nombre in [("lluvia_mm", "lluvia"), ("temp_c", "temperatura")]:
        con_dato = diario.loc[diario[col].notna(), "fecha"]
        if con_dato.empty:
            partes.append(f"{nombre}: todos los valores vacíos")
        else:
            partes.append(f"{nombre}: {len(con_dato)} días con dato, "
                          f"de {con_dato.min():%Y-%m-%d} a {con_dato.max():%Y-%m-%d}")
    return "; ".join(partes)


def mensual(diario: pd.DataFrame) -> pd.DataFrame:
    """Resume por mes. Descarta los meses a los que les falta la lluvia de algún día."""
    d = diario.copy()
    d["mes"] = d["fecha"].dt.to_period("M")
    g = d.groupby("mes")
    res = pd.DataFrame({
        "lluvia_mm": g["lluvia_mm"].sum(min_count=1),
        "dias_lluvia": g["lluvia_mm"].apply(lambda s: int((s >= UMBRAL_LLUVIA_MM).sum())),
        "temp_media_c": g["temp_c"].mean(),
        "dias_con_dato": g["lluvia_mm"].count(),
    })
    res["dias_del_mes"] = res.index.days_in_month
    res = res[res["dias_con_dato"] == res["dias_del_mes"]]
    res = res.reset_index()
    res["fecha"] = res["mes"].dt.to_timestamp()
    res["lluvia_mm"] = res["lluvia_mm"].round(1)
    res["temp_media_c"] = res["temp_media_c"].round(2)
    return res[["fecha", "lluvia_mm", "dias_lluvia", "temp_media_c"]]
