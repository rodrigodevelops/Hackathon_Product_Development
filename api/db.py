"""Consultas de solo lectura a Postgres (contrato 1: db/init/01_schema.sql)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date

import psycopg
from psycopg.rows import dict_row


@dataclass(frozen=True)
class InfoProducto:
    id: str
    nombre: str
    grupo: str | None
    mercado: str
    unidad: str
    activo: bool
    ultimo_dato: date | None
    meses_con_dato: int


@dataclass(frozen=True)
class Evento:
    id: str
    nombre: str
    tipo: str
    descripcion: str | None
    inicio: date
    fin: date


_SELECT_PRODUCTO = """
    SELECT p.id, p.producto AS nombre, p.grupo, p.mercado, p.medida AS unidad,
           p.activo, u.ultimo_dato, u.meses_con_dato
    FROM productos p
    JOIN v_ultimo_dato u ON u.producto_id = p.id
"""


class Repositorio:
    """Acceso a la base de precios. Una conexión corta por consulta: la API
    hace pocas consultas y así no hay conexiones colgadas si Postgres se reinicia."""

    def _conectar(self) -> psycopg.Connection:
        return psycopg.connect(
            host=os.getenv("POSTGRES_HOST", "localhost"),
            port=os.getenv("POSTGRES_PORT", "5432"),
            user=os.getenv("POSTGRES_USER"),
            password=os.getenv("POSTGRES_PASSWORD"),
            dbname=os.getenv("POSTGRES_DB"),
            connect_timeout=5,
            row_factory=dict_row,
        )

    def productos_activos(self) -> list[InfoProducto]:
        with self._conectar() as con:
            filas = con.execute(_SELECT_PRODUCTO + " WHERE p.activo ORDER BY p.grupo, p.id").fetchall()
        return [InfoProducto(**f) for f in filas]

    def producto(self, producto_id: str) -> InfoProducto | None:
        with self._conectar() as con:
            fila = con.execute(_SELECT_PRODUCTO + " WHERE p.id = %s", (producto_id,)).fetchone()
        return InfoProducto(**fila) if fila else None

    def historial(self, producto_id: str, desde: date | None = None) -> list[tuple[date, float]]:
        """Precios mensuales en orden cronológico. Un mes sin oferta no tiene fila."""
        sql = "SELECT fecha, precio FROM precios WHERE producto_id = %s"
        params: list = [producto_id]
        if desde:
            sql += " AND fecha >= %s"
            params.append(desde)
        with self._conectar() as con:
            filas = con.execute(sql + " ORDER BY fecha", params).fetchall()
        return [(f["fecha"], float(f["precio"])) for f in filas]

    def eventos(self) -> list[Evento]:
        """Eventos que alteraron los precios (tabla eventos, cargada de ingest/eventos.yml)."""
        with self._conectar() as con:
            filas = con.execute("SELECT id, nombre, tipo, descripcion, inicio, fin "
                                "FROM eventos ORDER BY inicio").fetchall()
        return [Evento(**f) for f in filas]
