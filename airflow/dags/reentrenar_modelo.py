"""
### Reentrenamiento del modelo de PrecioAlerta GT

Corre después de la ingesta (`actualizar_datos`, de la persona 1) y mantiene al día el modelo en
producción **solo cuando llega un mes nuevo**. Cada tarea llama a una función de `modelado/entrenar.py`:
la lógica no vive aquí, y `python -m modelado.entrenar` hace lo mismo desde la terminal.

0. **esperar_ingesta**: espera a que `actualizar_datos` exporte los datos (`exportar_datos`) en la
   ejecución del mismo día. Si este DAG se lanza a mano, no espera.
1. **verificar_datos_nuevos**: si no llegó un mes nuevo, termina aquí (las demás tareas quedan *skipped*).
   Para la demo: **Trigger** con `forzar` marcado reentrena con los datos que hay.
2. **construir_dataset**: `features.construir_dataset()` con `data/procesado/`.
3. **validar_datos**: los 20 productos con el mes nuevo, sin precios en cero, y el mes es el siguiente
   al último evaluado. Si falla, la tarea queda en rojo y no se entrena.
4. **reentrenar**: el ganador con los mismos hiperparámetros; se registra como versión nueva, sin alias.
5. **evaluar**: `evaluar_backtesting()` en los últimos 12 meses, el candidato y el modelo en producción.
6. **decidir**: se promueve si el MAPE no empeora más de `REENTRENAR_MARGEN_MAPE` puntos (1).
7. **promover**: mueve el alias de producción solo si aprueba; si no, deja el motivo en MLflow.
8. **refrescar_alertas**: `POST /model/reload` a la API: carga el modelo y vacía la caché de `/alerts`.

Todo queda en MLflow, experimento `pronostico-reentrenamiento`. Ninguna versión se borra: para regresar
a la anterior, mueve el alias (ver `modelado/README.md`).
"""

import os
import sys
from datetime import timedelta

import pendulum
from airflow.providers.standard.sensors.external_task import ExternalTaskSensor
from airflow.sdk import DAG, Param, get_current_context, task

# Carpeta del repositorio dentro del contenedor (ver docker-compose.yml), para importar modelado/.
PROYECTO = os.getenv("PRECIOALERTA_PROYECTO", "/opt/airflow/proyecto")
if PROYECTO not in sys.path:
    sys.path.insert(0, PROYECTO)

DAG_INGESTA = "actualizar_datos"
TAREA_INGESTA = "exportar_datos"     # la última que deja los datos listos en data/procesado/


class EsperarIngesta(ExternalTaskSensor):
    """ExternalTaskSensor que no espera en una ejecución manual (no hay una ingesta del mismo instante)."""

    def execute(self, context):
        tipo = context["dag_run"].run_type
        if getattr(tipo, "value", tipo) != "scheduled":
            self.log.info("Ejecución manual: no se espera a %s; se usan los datos que ya están cargados.",
                          DAG_INGESTA)
            return None
        return super().execute(context)


with DAG(
    dag_id="reentrenar_modelo",
    description="Reentrena el modelo cuando llega un mes nuevo y lo promueve si no empeora",
    doc_md=__doc__,
    # Mismo horario que actualizar_datos (día 10, 6:00): así el sensor encuentra la ingesta de ese día.
    schedule="0 6 10 * *",
    start_date=pendulum.datetime(2026, 12, 1, tz="America/Guatemala"),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},
    tags=["precioalerta", "modelo"],
    # Opciones del formulario de Trigger (en las ejecuciones programadas valen False).
    params={
        "forzar": Param(False, type="boolean",
                        description="Reentrenar aunque no haya un mes nuevo (para la demo)"),
        "permitir_salto": Param(False, type="boolean",
                                description="Aceptar un mes nuevo que no sea el siguiente al último evaluado"),
    },
) as dag:
    esperar = EsperarIngesta(
        task_id="esperar_ingesta",
        external_dag_id=DAG_INGESTA,
        external_task_id=TAREA_INGESTA,
        allowed_states=["success"],
        failed_states=["failed", "upstream_failed", "skipped"],
        mode="reschedule",              # no ocupa un lugar del executor mientras espera
        poke_interval=10 * 60,
        timeout=12 * 60 * 60,           # la ingesta reintenta hasta 2 veces cada 30 min
    )

    @task.short_circuit
    def verificar_datos_nuevos() -> dict | bool:
        from modelado import entrenar as T

        v = T.verificar_datos_nuevos(forzar=bool(get_current_context()["params"].get("forzar")))
        print(v["motivo"])
        if not v["hay_datos_nuevos"]:
            T.registrar_sin_entrenar(v["motivo"], v["mes_nuevo"], T.SIN_DATOS)
            return False
        return v

    @task
    def construir_dataset(v: dict) -> dict:
        from modelado import entrenar as T

        return T.construir(v["mes_nuevo"])

    @task
    def validar_datos(v: dict, d: dict) -> dict:
        import pandas as pd

        from modelado import entrenar as T

        params = get_current_context()["params"]
        problemas = T.validar(pd.read_parquet(d["dataset"]), pd.read_parquet(d["precios"]), v["mes_nuevo"],
                              v["mes_anterior"],
                              permitir_salto=bool(params.get("permitir_salto") or params.get("forzar")))
        if problemas:
            error = T.DatosInvalidos(problemas)
            T.registrar_sin_entrenar(str(error), v["mes_nuevo"], T.DATOS_INVALIDOS)
            raise error
        return d

    @task(execution_timeout=timedelta(hours=1))
    def reentrenar(v: dict, d: dict) -> dict:
        import pandas as pd

        from modelado import entrenar as T

        return T.entrenar_candidato(pd.read_parquet(d["dataset"]), v["mes_nuevo"], d)

    @task(execution_timeout=timedelta(hours=2))
    def evaluar(v: dict, d: dict, c: dict) -> dict:
        import pandas as pd

        from modelado import entrenar as T
        from modelado.modelos import crear

        candidato = T.modelo_de_receta(c["receta"]) if c["receta"].get("grupos") else crear(c["modelo"])
        return T.evaluar(pd.read_parquet(d["dataset"]), v["mes_nuevo"], candidato, c["config_produccion"])

    @task
    def decidir(e: dict) -> dict:
        from modelado import entrenar as T

        d = T.decidir(e["nuevo"]["mape"], (e["actual"] or {}).get("mape"))
        print(d["motivo"])
        return d

    @task
    def promover(v: dict, c: dict, e: dict, decision: dict) -> dict:
        from modelado import entrenar as T

        return T.promover(c["version"], decision, e, v["mes_nuevo"])

    @task
    def refrescar_alertas(p: dict) -> dict:
        from modelado import entrenar as T

        r = T.refrescar_api()
        print(f"Modelo en producción: v{p['version_produccion']}. API: {r}")
        return r

    v = verificar_datos_nuevos()
    d = construir_dataset(v)
    validos = validar_datos(v, d)
    c = reentrenar(v, validos)
    e = evaluar(v, validos, c)
    decision = decidir(e)
    p = promover(v, c, e, decision)
    refrescar_alertas(p)
    esperar >> v
