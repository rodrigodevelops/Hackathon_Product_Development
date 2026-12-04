"""Revisa que los datos en Postgres estén completos y al día antes de entrenar.

Uso (desde la raíz del repositorio):
    python -m ingest.validar

Termina con código 1 si encuentra un ERROR, así Airflow marca la tarea como
fallida y no se entrena con datos malos. Los AVISOS no detienen nada.
"""

from __future__ import annotations

import sys
from datetime import date

from ingest import clima
from ingest.db import conectar

MESES_MAXIMOS_SIN_PRECIOS = 9     # el MAGA publica con unos 3 meses de retraso
SALTO_SOSPECHOSO = 3.0            # un precio que se triplica o cae a un tercio en un mes


def meses_entre(a: date, b: date) -> int:
    return (b.year - a.year) * 12 + b.month - a.month


def revisar(con, hoy: date | None = None) -> tuple[list[str], list[str], list[str]]:
    hoy = hoy or date.today()
    ok, avisos, errores = [], [], []

    # Precios: series activas con datos y al día
    activas = con.execute(
        "SELECT producto_id, ultimo_dato, meses_con_dato FROM v_ultimo_dato WHERE activo ORDER BY producto_id"
    ).fetchall()
    if not activas:
        errores.append("No hay ninguna serie activa. Revisa ingest/productos.yml y corre la carga del MAGA.")
    else:
        sin_datos = [p for p, ultimo, _ in activas if ultimo is None]
        if sin_datos:
            errores.append(f"Series activas sin ningún precio: {sin_datos}")
        fechas = [u for _, u, _ in activas if u is not None]
        if fechas:
            ultimo = max(fechas)
            retraso = meses_entre(ultimo, hoy)
            if retraso > MESES_MAXIMOS_SIN_PRECIOS:
                errores.append(f"El último precio es de {ultimo:%Y-%m}, hace {retraso} meses. "
                               "¿El MAGA dejó de publicar o falló la descarga?")
            else:
                ok.append(f"{len(activas)} series activas, último precio {ultimo:%Y-%m} ({retraso} meses de retraso)")
            atrasadas = [p for p, u, _ in activas if u is not None and u < ultimo]
            if atrasadas:
                avisos.append(f"Series activas que no llegan a {ultimo:%Y-%m}: {atrasadas}")

    # Precios: saltos sospechosos en el último mes de cada serie activa
    saltos = con.execute(
        """
        WITH ult AS (
            SELECT producto_id, fecha, precio,
                   LAG(precio) OVER (PARTITION BY producto_id ORDER BY fecha) AS anterior,
                   ROW_NUMBER() OVER (PARTITION BY producto_id ORDER BY fecha DESC) AS n
            FROM precios WHERE producto_id IN (SELECT id FROM productos WHERE activo)
        )
        SELECT producto_id, fecha, anterior, precio FROM ult
        WHERE n = 1 AND anterior IS NOT NULL
          AND (precio / anterior > %s OR anterior / precio > %s)
        """,
        (SALTO_SOSPECHOSO, SALTO_SOSPECHOSO),
    ).fetchall()
    for pid, fecha, anterior, precio in saltos:
        avisos.append(f"{pid}: el precio pasó de Q{anterior} a Q{precio} en {fecha:%Y-%m}. Revisa si es un error del MAGA.")

    # Cargas que quedaron a medias
    colgadas = con.execute(
        "SELECT id, archivo FROM cargas WHERE estado = 'en_curso' AND iniciada_en < now() - interval '1 hour'"
    ).fetchall()
    for cid, archivo in colgadas:
        avisos.append(f"La carga {cid} ({archivo}) quedó 'en_curso'; probablemente se interrumpió.")

    # Clima: todas las zonas al día
    esperado = clima.ultimo_mes_completo(hoy).replace(day=1)
    zonas = con.execute(
        "SELECT z.id, MAX(c.fecha) FROM zonas z LEFT JOIN clima_mensual c ON c.zona_id = z.id GROUP BY z.id ORDER BY z.id"
    ).fetchall()
    if not zonas:
        errores.append("No hay zonas de clima. Corre: python -m ingest.cargar_clima")
    else:
        vacias = [z for z, u in zonas if u is None]
        atrasadas = [f"{z} ({u:%Y-%m})" for z, u in zonas if u is not None and meses_entre(u, esperado) > 2]
        if vacias:
            errores.append(f"Zonas sin datos de clima: {vacias}")
        if atrasadas:
            errores.append(f"Zonas con el clima atrasado más de 2 meses (se esperaba {esperado:%Y-%m}): {atrasadas}")
        if not vacias and not atrasadas:
            ok.append(f"{len(zonas)} zonas de clima, al día hasta {max(u for _, u in zonas):%Y-%m}")

    # Eventos
    n_eventos = con.execute("SELECT COUNT(*) FROM eventos").fetchone()[0]
    if n_eventos == 0:
        errores.append("No hay eventos. Corre: python -m ingest.cargar_eventos")
    else:
        ok.append(f"{n_eventos} eventos en el calendario")

    return ok, avisos, errores


def main() -> None:
    with conectar() as con:
        ok, avisos, errores = revisar(con)
    for linea in ok:
        print(f"OK     {linea}")
    for linea in avisos:
        print(f"AVISO  {linea}")
    for linea in errores:
        print(f"ERROR  {linea}")
    if errores:
        sys.exit(f"\n{len(errores)} error(es): los datos no están listos para entrenar.")
    print("\nDatos listos para entrenar.")


if __name__ == "__main__":
    main()
