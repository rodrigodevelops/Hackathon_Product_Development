# Airflow con las dependencias de los scripts de ingesta y del reentrenamiento.
FROM apache/airflow:3.3.2-python3.12

# LightGBM (el modelo que entrena el DAG reentrenar_modelo) necesita la librería de
# OpenMP, que la imagen de Airflow no trae. Se instala como root y se vuelve al usuario airflow.
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*
USER airflow

COPY requirements.txt /tmp/requirements.txt
# Se instala junto con apache-airflow==3.3.2 para que pip no lo actualice por accidente.
RUN pip install --no-cache-dir "apache-airflow==3.3.2" -r /tmp/requirements.txt