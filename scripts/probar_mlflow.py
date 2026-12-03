"""Prueba de punta a punta del servidor de MLflow.

Registra un experimento, guarda un modelo de juguete, lo registra en el
Model Registry con el alias 'champion' y lo vuelve a cargar, que es justo lo
que harán el modelado (persona 2) y la API (persona 3).

Uso, con `docker compose up -d` corriendo:
    pip install -r scripts/requirements.txt
    python scripts/probar_mlflow.py
"""

import os
import sys
from pathlib import Path

import mlflow
import pandas as pd
from dotenv import load_dotenv
from mlflow import MlflowClient

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
NOMBRE = "prueba_conexion"


class Eco(mlflow.pyfunc.PythonModel):
    """Modelo de juguete: devuelve la misma tabla que recibe."""

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        return model_input


def main() -> None:
    if mlflow.__version__ != "3.17.2":
        print(f"AVISO: tu cliente es MLflow {mlflow.__version__}; el servidor es 3.17.2. "
              "Instala la misma versión para evitar errores raros.")
    mlflow.set_tracking_uri(URI)
    print(f"Servidor: {URI}")

    mlflow.set_experiment(NOMBRE)
    with mlflow.start_run(run_name="prueba") as run:
        mlflow.log_param("modelo", "eco")
        mlflow.log_metric("mase", 0.9)
        info = mlflow.pyfunc.log_model(name="modelo", python_model=Eco(), registered_model_name=NOMBRE)
    print(f"1. Run guardado: {run.info.run_id}")

    cliente = MlflowClient()
    version = info.registered_model_version
    cliente.set_registered_model_alias(NOMBRE, "champion", version)
    print(f"2. Modelo registrado: {NOMBRE} versión {version}, alias 'champion'")

    modelo = mlflow.pyfunc.load_model(f"models:/{NOMBRE}@champion")
    entrada = pd.DataFrame({"producto": ["frijol-negro"], "horizonte": [3]})
    salida = modelo.predict(entrada)
    assert salida.equals(entrada), "El modelo cargado no devolvió lo esperado"
    print("3. Modelo cargado por alias y predicción correcta")
    print("\nMLflow funciona: tracking, artefactos y Model Registry.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # mensaje claro en vez de un traceback largo
        sys.exit(f"\nFALLÓ: {type(e).__name__}: {e}\n"
                 "Revisa que `docker compose ps` muestre mlflow como healthy y que "
                 "MLFLOW_TRACKING_URI en .env apunte a http://localhost:5000")
