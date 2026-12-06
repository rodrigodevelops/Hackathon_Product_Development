"""Formato de cifras y fechas en español (sin depender del locale del sistema)."""

from __future__ import annotations

MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]


def quetzales(valor: float) -> str:
    return f"Q{valor:,.2f}"


def porcentaje(cambio: float, signo: bool = True) -> str:
    """0.123 -> '+12.3 %'."""
    return f"{cambio * 100:{'+' if signo else ''}.1f} %"


def mes_largo(mes: str) -> str:
    """'2026-07' -> 'julio 2026'."""
    anio, m = mes.split("-")
    return f"{MESES[int(m) - 1]} {anio}"


def mes_corto(mes: str) -> str:
    """'2026-07' -> 'jul 2026'."""
    anio, m = mes.split("-")
    return f"{MESES[int(m) - 1][:3]} {anio}"


def nombre_corto(nombre_maga: str) -> str:
    """'Tomate de cocina, mediano, de primera' -> 'Tomate de cocina'."""
    return nombre_maga.split(",")[0].strip()


def descripcion_modelo(modelo: str) -> str:
    if modelo == "ingenuo":
        return ("Modelo ingenuo: repite el último precio real. El rango muestra cuánto "
                "se han movido los precios de este producto en plazos iguales durante "
                "los últimos 10 años (90 % de confianza).")
    return (f"Modelo entrenado ({modelo}), registrado en MLflow. El rango es su "
            "intervalo de confianza.")
