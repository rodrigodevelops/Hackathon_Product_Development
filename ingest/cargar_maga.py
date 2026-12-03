"""Carga los precios mensuales del MAGA en Postgres.

Uso (desde la raíz del repositorio):
    python -m ingest.cargar_maga --archivo "data/raw/Precios mensuales ... CSV.zip"
    python -m ingest.cargar_maga --descargar

Es idempotente: si el archivo ya se cargó bien (misma huella sha256), no hace nada.
Si el MAGA corrige un precio en un archivo nuevo, se actualiza; si no cambió, no se toca.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from ingest import maga
from ingest.descargar import descargar

RAIZ = Path(__file__).resolve().parent.parent
CONFIG = RAIZ / "ingest" / "productos.yml"
FUENTE = "MAGA datos abiertos, precios mensuales"


def conectar() -> psycopg.Connection:
    load_dotenv(RAIZ / ".env")
    faltan = [v for v in ["POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"] if not os.getenv(v)]
    if faltan:
        sys.exit(f"Faltan variables {faltan}. ¿Copiaste .env.example como .env?")
    return psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
        dbname=os.getenv("POSTGRES_DB"),
    )


def ya_cargado(con: psycopg.Connection, huella: str) -> bool:
    fila = con.execute("SELECT 1 FROM cargas WHERE sha256 = %s AND estado = 'ok' LIMIT 1", (huella,)).fetchone()
    return fila is not None


def guardar_productos(cur: psycopg.Cursor, cat) -> None:
    filas = [tuple(x) for x in cat[["id", "mercado", "producto", "medida", "grupo", "activo"]].itertuples(index=False)]
    # Si la serie ya existe, se actualiza su id (el cambio llega a precios por ON UPDATE CASCADE).
    cur.executemany(
        """
        INSERT INTO productos (id, mercado, producto, medida, grupo, activo)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (mercado, producto, medida) DO UPDATE
           SET id = EXCLUDED.id, grupo = EXCLUDED.grupo, activo = EXCLUDED.activo
        """,
        filas,
    )
    # productos.yml manda: lo que no está ahí queda inactivo, aunque venga de una carga anterior.
    cur.execute("UPDATE productos SET activo = (id = ANY(%s))", (list(cat.loc[cat["activo"], "id"]),))


def guardar_precios(cur: psycopg.Cursor, precios, carga_id: int) -> tuple[int, int]:
    cur.execute(
        """CREATE TEMP TABLE tmp_precios (
               mercado TEXT, producto TEXT, medida TEXT, fecha DATE, precio NUMERIC(12,2)
           ) ON COMMIT DROP"""
    )
    with cur.copy("COPY tmp_precios (mercado, producto, medida, fecha, precio) FROM STDIN") as copia:
        for m, p, u, f, v in precios[["mercado", "producto", "medida", "fecha", "precio"]].itertuples(index=False):
            copia.write_row((m, p, u, f.date(), v))
    cur.execute(
        """
        INSERT INTO precios (producto_id, fecha, precio, carga_id)
        SELECT pr.id, t.fecha, t.precio, %s
        FROM tmp_precios t
        JOIN productos pr USING (mercado, producto, medida)
        ON CONFLICT (producto_id, fecha) DO UPDATE
           SET precio = EXCLUDED.precio, carga_id = EXCLUDED.carga_id
           WHERE precios.precio IS DISTINCT FROM EXCLUDED.precio
        RETURNING (xmax = 0) AS nueva
        """,
        (carga_id,),
    )
    resultado = [r[0] for r in cur.fetchall()]
    return sum(resultado), len(resultado) - sum(resultado)


def reporte(con: psycopg.Connection) -> None:
    filas = con.execute(
        """
        SELECT v.producto_id, MIN(p.fecha), v.ultimo_dato, v.meses_con_dato,
               (EXTRACT(YEAR FROM AGE(v.ultimo_dato, MIN(p.fecha))) * 12
                + EXTRACT(MONTH FROM AGE(v.ultimo_dato, MIN(p.fecha))) + 1)::int - v.meses_con_dato AS huecos
        FROM v_ultimo_dato v JOIN precios p ON p.producto_id = v.producto_id
        WHERE v.activo
        GROUP BY v.producto_id, v.ultimo_dato, v.meses_con_dato
        ORDER BY v.producto_id
        """
    ).fetchall()
    print("\nSeries activas:")
    print(f"  {'id':<14} {'desde':<10} {'hasta':<10} {'meses':>6} {'huecos':>7}")
    for pid, ini, fin, n, huecos in filas:
        print(f"  {pid:<14} {ini:%Y-%m}    {fin:%Y-%m}    {n:>6} {huecos:>7}")
    ultimo = max((f[2] for f in filas), default=None)
    atrasadas = [f[0] for f in filas if f[2] < ultimo]
    if atrasadas:
        print(f"\n  AVISO: estas series no llegan al último mes ({ultimo:%Y-%m}): {atrasadas}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    origen = ap.add_mutually_exclusive_group(required=True)
    origen.add_argument("--archivo", type=Path, help="ZIP o CSV del MAGA ya descargado")
    origen.add_argument("--descargar", action="store_true", help="descarga el archivo vigente del portal del MAGA")
    ap.add_argument("--config", type=Path, default=CONFIG, help="lista de series activas (productos.yml)")
    ap.add_argument("--forzar", action="store_true", help="carga aunque el archivo ya se haya cargado antes")
    args = ap.parse_args(argv)

    ruta = descargar(RAIZ / "data" / "raw") if args.descargar else args.archivo
    if not ruta.exists():
        sys.exit(f"No existe el archivo {ruta}")
    huella = maga.sha256(ruta)

    # Primero se valida todo en memoria: si el archivo o la configuración están mal, no se toca la base.
    print(f"Leyendo {ruta.name}")
    precios, r = maga.limpiar(maga.leer_archivo(ruta))
    cat = maga.catalogo(precios, maga.leer_config(args.config))
    print(f"  filas leídas: {r.filas_leidas:,}  limpias: {r.filas_limpias:,}  descartadas: {r.filas_descartadas:,}")
    print(f"    sin precio (meses sin oferta): {r.sin_precio:,}   duplicados promediados: {r.duplicados_promediados:,}")
    for s in r.series_con_duplicados:
        print(f"    serie con meses duplicados: {s}")
    print(f"  series: {len(cat)}  activas: {int(cat['activo'].sum())}  último mes: {precios['fecha'].max():%Y-%m}")

    with conectar() as con:
        if ya_cargado(con, huella) and not args.forzar:
            print("\nEste archivo ya se había cargado (misma huella sha256). No hay nada que hacer.")
            print("Si cambiaste productos.yml, vuelve a correr con --forzar para actualizar la lista de activos.")
            reporte(con)
            return
        carga_id = con.execute(
            "INSERT INTO cargas (fuente, archivo, sha256, filas_leidas) VALUES (%s, %s, %s, %s) RETURNING id",
            (FUENTE, ruta.name, huella, r.filas_leidas),
        ).fetchone()[0]
        con.commit()  # el registro "en_curso" queda guardado aunque la carga falle

        try:
            with con.transaction():
                cur = con.cursor()
                guardar_productos(cur, cat)
                nuevas, actualizadas = guardar_precios(cur, precios, carga_id)
                cur.execute(
                    """UPDATE cargas SET estado = 'ok', terminada_en = now(), filas_cargadas = %s,
                              filas_descartadas = %s, ultimo_dato = %s WHERE id = %s""",
                    (nuevas + actualizadas, r.filas_descartadas, precios["fecha"].max().date(), carga_id),
                )
        except Exception:
            con.rollback()
            con.execute("UPDATE cargas SET estado = 'error', terminada_en = now() WHERE id = %s", (carga_id,))
            con.commit()
            raise
        print(f"\nCarga {carga_id} lista: {nuevas:,} precios nuevos, {actualizadas:,} actualizados.")
        reporte(con)


if __name__ == "__main__":
    main()
