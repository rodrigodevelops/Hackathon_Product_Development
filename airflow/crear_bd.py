"""Crea la base de datos de Airflow si no existe.

db/init/00_databases.sql la crea en una instalación nueva, pero los scripts de
db/init solo corren la primera vez. Esto cubre el caso de una base que ya existía
antes de agregar Airflow, sin tener que borrar el volumen.
"""

import os

import psycopg

conexion = dict(
    host=os.environ["POSTGRES_HOST"],
    port=os.environ["POSTGRES_PORT"],
    user=os.environ["POSTGRES_USER"],
    password=os.environ["POSTGRES_PASSWORD"],
    dbname="postgres",
    autocommit=True,  # CREATE DATABASE no puede ir dentro de una transacción
)

with psycopg.connect(**conexion) as con:
    existe = con.execute("SELECT 1 FROM pg_database WHERE datname = 'airflow'").fetchone()
    if existe:
        print("La base de datos 'airflow' ya existe.")
    else:
        con.execute("CREATE DATABASE airflow")
        print("Base de datos 'airflow' creada.")
