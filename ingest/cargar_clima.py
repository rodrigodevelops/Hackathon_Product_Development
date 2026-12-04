"""Descarga el clima de las zonas de ingest/zonas.yml y lo guarda por mes en Postgres.

Uso (desde la raíz del repositorio):
    python -m ingest.cargar_clima              # toda la historia desde 'desde' en zonas.yml
    python -m ingest.cargar_clima --meses 6    # solo los últimos 6 meses (actualización mensual)
    python -m ingest.cargar_clima --diagnosticar               # muestra la respuesta cruda de una zona
    python -m ingest.cargar_clima --modelo era5 --diagnosticar # prueba otro modelo de Open-Meteo

Es idempotente: volver a correrlo actualiza los meses que ya estaban.
"""

from __future__ import annotations

import argparse
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from ingest import clima
from ingest.db import RAIZ, asegurar_esquema, conectar

CONFIG = RAIZ / "ingest" / "zonas.yml"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--meses", type=int, help="descargar solo los últimos N meses")
    ap.add_argument("--modelo", help="modelo de Open-Meteo (reemplaza el de zonas.yml)")
    ap.add_argument("--diagnosticar", action="store_true",
                    help="pide 40 días de la primera zona, muestra la respuesta y no guarda nada")
    args = ap.parse_args(argv)

    fuente, zonas = clima.leer_zonas(args.config)
    if args.modelo:
        fuente["modelo"] = args.modelo
    fin = clima.ultimo_mes_completo()

    if args.diagnosticar:
        z = zonas.iloc[0]
        inicio = fin - timedelta(days=39)
        print(f"Diagnóstico: {z['id']}, {inicio} a {fin}, modelo {fuente['modelo']}")
        diario = clima.pedir(z["lat"], z["lon"], inicio, fin, fuente["modelo"])
        print(diario.to_string(index=False))
        print("\nResumen:", clima.diagnostico(diario))
        print("Meses completos:", len(clima.mensual(diario)))
        return

    desde = date.fromisoformat(str(fuente["desde"]))
    etiqueta = f"open-meteo {fuente['modelo']}"
    alcance = f"últimos {args.meses} meses" if args.meses else f"desde {desde:%Y-%m}"
    print(f"Clima de {len(zonas)} zonas, {alcance} hasta {fin:%Y-%m} ({etiqueta})")

    with conectar() as con:
        asegurar_esquema(con)
        con_datos = {r[0] for r in con.execute("SELECT DISTINCT zona_id FROM clima_mensual")}
        con.cursor().executemany(
            """INSERT INTO zonas (id, nombre, region, lat, lon) VALUES (%s, %s, %s, %s, %s)
               ON CONFLICT (id) DO UPDATE SET nombre = EXCLUDED.nombre, region = EXCLUDED.region,
                                              lat = EXCLUDED.lat, lon = EXCLUDED.lon""",
            [tuple(z) for z in zonas.itertuples(index=False)],
        )
        con.commit()

        sesion = requests.Session()
        fallidas = []
        for z in zonas.itertuples(index=False):
            # Una zona sin datos (base nueva o zona recién agregada) baja toda su historia,
            # aunque se haya pedido --meses: así un solo disparo del DAG deja todo cargado.
            inicio = clima.inicio_zona(z.id in con_datos, desde, fin, args.meses)
            if args.meses and z.id not in con_datos:
                print(f"  {z.id:<15} sin datos todavía: se descarga la historia desde {desde:%Y-%m}")
            try:
                diario = clima.pedir(z.lat, z.lon, inicio, fin, fuente["modelo"], sesion)
                meses = clima.mensual(diario)
            except Exception as e:  # una zona que falla no detiene a las demás
                fallidas.append(z.id)
                print(f"  {z.id:<15} ERROR: {e}")
                continue
            if meses.empty:
                fallidas.append(z.id)
                print(f"  {z.id:<15} ERROR: ningún mes completo. Llegaron {clima.diagnostico(diario)}")
                continue
            with con.transaction():
                con.cursor().executemany(
                    """INSERT INTO clima_mensual (zona_id, fecha, lluvia_mm, dias_lluvia, temp_media_c, fuente)
                       VALUES (%s, %s, %s, %s, %s, %s)
                       ON CONFLICT (zona_id, fecha) DO UPDATE
                          SET lluvia_mm = EXCLUDED.lluvia_mm, dias_lluvia = EXCLUDED.dias_lluvia,
                              temp_media_c = EXCLUDED.temp_media_c, fuente = EXCLUDED.fuente,
                              actualizado_en = now()""",
                    [(z.id, m.fecha.date(), m.lluvia_mm, m.dias_lluvia,
                      None if m.temp_media_c != m.temp_media_c else m.temp_media_c, etiqueta)
                     for m in meses.itertuples(index=False)],
                )
            ultimo = meses["fecha"].max()
            print(f"  {z.id:<15} {len(meses):>4} meses, hasta {ultimo:%Y-%m}, "
                  f"lluvia media {meses['lluvia_mm'].mean():6.1f} mm/mes")
            time.sleep(1)  # cortesía con la API gratuita

        if fallidas:
            raise SystemExit(f"\nFallaron {len(fallidas)} zonas: {fallidas}. Las demás quedaron guardadas.\n"
                             "Para ver qué responde Open-Meteo: python -m ingest.cargar_clima --diagnosticar")
        print("\nListo. El promedio por región está en la vista v_clima_region.")


if __name__ == "__main__":
    main()
