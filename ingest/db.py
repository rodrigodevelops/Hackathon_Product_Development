"""Conexión a Postgres y esquema, compartidos por todos los scripts de ingesta."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parent.parent
ESQUEMA = RAIZ / "db" / "init"


def conectar() -> psycopg.Connection:
    """Conecta con las variables de .env. POSTGRES_HOST es 'localhost' desde tu
    máquina y 'db' desde otro contenedor (Airflow)."""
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


def asegurar_esquema(con: psycopg.Connection) -> None:
    """Aplica los scripts de db/init (menos 00, que crea bases de datos).
    Son idempotentes, así que una tabla nueva aparece sin borrar el volumen."""
    for sql in sorted(ESQUEMA.glob("[0-9][0-9]_*.sql")):
        if sql.name.startswith("00_"):
            continue
        con.execute(sql.read_text(encoding="utf-8"))
    con.commit()
