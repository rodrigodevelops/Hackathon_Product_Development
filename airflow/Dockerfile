# Airflow con las dependencias de los scripts de ingesta.
FROM apache/airflow:3.3.2-python3.12

COPY requirements.txt /tmp/requirements.txt
# Se instala junto con apache-airflow==3.3.2 para que pip no lo actualice por accidente.
RUN pip install --no-cache-dir "apache-airflow==3.3.2" -r /tmp/requirements.txt
