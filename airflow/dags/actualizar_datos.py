"""
### Actualización mensual de datos de PrecioAlerta GT

1. **cargar_precios_maga**: descarga el archivo vigente del MAGA y lo carga.
   Si el MAGA no ha publicado uno nuevo, no hace nada.
2. **cargar_eventos**: sincroniza el calendario de `ingest/eventos.yml`.
3. **cargar_clima**: actualiza los últimos 6 meses de clima (ERA5 corrige datos recientes).
4. **validar_datos**: revisa que todo esté completo y al día. Si falla, no se entrena.
5. **exportar_datos**: guarda la foto de los datos en `data/procesado/` (la que se versiona con DVC).
6. **entrenar_modelos**: corre `modelado/entrenar.py` (persona 2) cuando exista,
   leyendo `data/procesado/`.

Versionar con DVC (`dvc add` / `dvc push` / `git commit`) queda como paso manual:
un commit al repositorio debe revisarlo una persona.

Cada tarea llama a los mismos scripts que se corren a mano, así se prueban igual
desde la terminal que desde Airflow.
"""

import os
from datetime import timedelta

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

# Carpeta del repositorio dentro del contenedor (ver docker-compose.yml).
PROYECTO = os.getenv("PRECIOALERTA_PROYECTO", "/opt/airflow/proyecto")


def en_proyecto(comando: str) -> str:
    return f"cd {PROYECTO} && {comando}"


with DAG(
    dag_id="actualizar_datos",
    description="Precios del MAGA, clima y eventos; valida y entrena",
    doc_md=__doc__,
    # El día 10 de cada mes a las 6:00 (hora de Guatemala).
    schedule="0 6 10 * *",
    start_date=pendulum.datetime(2026, 12, 1, tz="America/Guatemala"),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=30)},
    tags=["precioalerta", "datos"],
) as dag:
    # Las tareas van en fila, no en paralelo: todas aplican el esquema al
    # arrancar y Postgres no permite crear la misma vista dos veces a la vez.
    precios = BashOperator(
        task_id="cargar_precios_maga",
        bash_command=en_proyecto("python -m ingest.cargar_maga --descargar"),
    )
    eventos = BashOperator(
        task_id="cargar_eventos",
        bash_command=en_proyecto("python -m ingest.cargar_eventos"),
        retries=0,  # solo falla si eventos.yml está mal escrito: reintentar no ayuda
    )
    clima = BashOperator(
        task_id="cargar_clima",
        bash_command=en_proyecto("python -m ingest.cargar_clima --meses 6"),
    )
    validar = BashOperator(
        task_id="validar_datos",
        bash_command=en_proyecto("python -m ingest.validar"),
        retries=0,
    )
    exportar = BashOperator(
        task_id="exportar_datos",
        bash_command=en_proyecto("python -m ingest.exportar"),
        retries=0,
    )
    entrenar = BashOperator(
        task_id="entrenar_modelos",
        bash_command=en_proyecto(
            "if [ -f modelado/entrenar.py ]; then python -m modelado.entrenar; "
            "else echo 'Pendiente: modelado/entrenar.py todavía no existe (persona 2).'; fi"
        ),
        retries=0,
    )

    precios >> eventos >> clima >> validar >> exportar >> entrenar
