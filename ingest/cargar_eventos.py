"""Carga el calendario de ingest/eventos.yml en Postgres.

Uso (desde la raíz del repositorio):
    python -m ingest.cargar_eventos

El archivo es la fuente de verdad: la tabla eventos queda igual a él.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import yaml

from ingest.db import RAIZ, asegurar_esquema, conectar
from ingest.maga import ID_VALIDO

CONFIG = RAIZ / "ingest" / "eventos.yml"
TIPOS = {"clima", "social", "sanitario", "economico"}


def leer_eventos(ruta: Path) -> list[dict]:
    with open(ruta, encoding="utf-8") as f:
        eventos = (yaml.safe_load(f) or {}).get("eventos") or []
    errores, vistos = [], set()
    for e in eventos:
        eid = e.get("id", "?")
        for campo in ["id", "nombre", "tipo", "inicio", "fin"]:
            if not e.get(campo):
                errores.append(f"{eid}: falta '{campo}'")
        if eid in vistos:
            errores.append(f"{eid}: id repetido")
        vistos.add(eid)
        if not ID_VALIDO.match(str(eid)):
            errores.append(f"{eid}: id no válido (solo minúsculas, números y guiones)")
        if e.get("tipo") and e["tipo"] not in TIPOS:
            errores.append(f"{eid}: tipo '{e['tipo']}' no es uno de {sorted(TIPOS)}")
        for campo in ["inicio", "fin"]:
            if e.get(campo) and not isinstance(e[campo], date):
                errores.append(f"{eid}: '{campo}' debe ser una fecha AAAA-MM-DD")
        if isinstance(e.get("inicio"), date) and isinstance(e.get("fin"), date) and e["fin"] < e["inicio"]:
            errores.append(f"{eid}: 'fin' es anterior a 'inicio'")
    if errores:
        raise ValueError(f"Errores en {ruta}:\n  " + "\n  ".join(errores))
    return eventos


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=CONFIG)
    args = ap.parse_args(argv)
    eventos = leer_eventos(args.config)

    with conectar() as con:
        asegurar_esquema(con)
        with con.transaction():
            cur = con.cursor()
            cur.execute("DELETE FROM eventos WHERE NOT (id = ANY(%s))", ([e["id"] for e in eventos],))
            borrados = cur.rowcount
            cur.executemany(
                """INSERT INTO eventos (id, nombre, tipo, inicio, fin, descripcion, fuente)
                   VALUES (%(id)s, %(nombre)s, %(tipo)s, %(inicio)s, %(fin)s, %(descripcion)s, %(fuente)s)
                   ON CONFLICT (id) DO UPDATE SET nombre = EXCLUDED.nombre, tipo = EXCLUDED.tipo,
                       inicio = EXCLUDED.inicio, fin = EXCLUDED.fin,
                       descripcion = EXCLUDED.descripcion, fuente = EXCLUDED.fuente""",
                [{"descripcion": None, "fuente": None, **e} for e in eventos],
            )
        filas = con.execute(
            "SELECT evento_id, MIN(fecha), COUNT(*) FROM v_eventos_mes GROUP BY evento_id ORDER BY MIN(fecha)"
        ).fetchall()
    print(f"{len(eventos)} eventos cargados" + (f", {borrados} borrados" if borrados else "") + ":")
    for eid, desde, meses in filas:
        print(f"  {eid:<16} desde {desde:%Y-%m}, {meses} mes(es) marcados")


if __name__ == "__main__":
    main()
