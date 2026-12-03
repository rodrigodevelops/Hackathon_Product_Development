-- Se ejecuta solo la primera vez que arranca Postgres (con el volumen vacío).
-- Crea la base de datos que usará MLflow para guardar experimentos y modelos.
-- La base de datos de precios la crea Postgres a partir de POSTGRES_DB.
CREATE DATABASE mlflow;
