"""Pronóstico: la API usa el servicio del modelado (modelado/servicio_pronostico.py).

La API no toca MLflow, los modelos ni el dataset: todo pasa por ServicioPronostico, que carga el modelo
champion de MLflow una vez al arrancar (o su copia de respaldo, o el ingenuo) y pronostica desde los precios
de Postgres. Este archivo conserva los nombres que ya usaban los routers, las herramientas del LLM y las
pruebas (Pronosticador, ingenuo, sumar_meses, Punto).
"""

from modelado.servicio_pronostico import HORIZONTE_MAX, INGENUO, Punto, ingenuo, sumar_meses
from modelado.servicio_pronostico import ServicioPronostico as Pronosticador

__all__ = ["HORIZONTE_MAX", "INGENUO", "Pronosticador", "Punto", "ingenuo", "sumar_meses"]
