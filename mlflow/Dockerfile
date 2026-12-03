# Servidor de MLflow con soporte para Postgres.
# La imagen oficial no trae el driver de Postgres, por eso se arma una propia.
# Importante: el cliente de MLflow del equipo debe usar la MISMA versión (3.17.2).
FROM python:3.12-slim

RUN pip install --no-cache-dir mlflow==3.17.2 psycopg2-binary==2.9.10

EXPOSE 5000
