"""Ayudas comunes de las pruebas del modelado.

Los modelos que no ganaron (SARIMA y Prophet) necesitan librerías que no están en la imagen de Airflow, donde
se reentrena: ahí sus pruebas se saltan en vez de fallar. En tu máquina (modelado/requirements.txt) corren.
"""

import importlib.util

import pytest

LIBRERIAS = {"sarima": ("statsmodels", "pmdarima"), "prophet": ("prophet",), "prophet_eventos": ("prophet",)}


def faltan(nombre: str) -> list[str]:
    """Las librerías del modelo `nombre` que no están instaladas."""
    return [m for m in LIBRERIAS.get(nombre, ()) if importlib.util.find_spec(m) is None]


def con_librerias(nombres) -> list:
    """Los nombres como parámetros de pytest; los que no tienen sus librerías, marcados para saltarse."""
    return [pytest.param(n, marks=pytest.mark.skipif(bool(faltan(n)), reason=f"falta {', '.join(faltan(n))}"))
            for n in nombres]


def requiere(nombre: str) -> None:
    """Salta la prueba si faltan las librerías del modelo `nombre`."""
    if faltan(nombre):
        pytest.skip(f"falta {', '.join(faltan(nombre))}")
