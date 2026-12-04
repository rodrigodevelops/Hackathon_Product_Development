-- Se ejecuta solo la primera vez que arranca Postgres (con el volumen vacío).
-- Crea las bases de datos de MLflow (experimentos y modelos) y de Airflow (su estado).
-- La base de datos de precios la crea Postgres a partir de POSTGRES_DB.
-- Si el volumen ya existía antes de agregar Airflow, airflow/crear_bd.py crea la suya.
CREATE DATABASE mlflow;
CREATE DATABASE airflow;
