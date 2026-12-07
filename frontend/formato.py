"""Formato de cifras y fechas en español (sin depender del locale del sistema)."""

from __future__ import annotations

MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]


def quetzales(valor: float) -> str:
    return f"Q{valor:,.2f}"


def porcentaje(cambio: float, signo: bool = True) -> str:
    """0.123 -> '+12.3 %'."""
    return f"{cambio * 100:{'+' if signo else ''}.1f} %"


# Por debajo de esto (0.05 %) el cambio se muestra como "sin cambio".
CAMBIO_CERO = 0.0005


def delta_de_precio(cambio: float) -> dict:
    """Argumentos de st.metric para un cambio de precio o costo (0.12 = 12 %).

    Subir es malo para quien compra: rojo con ↑; bajar, verde con ↓. Sin cambio,
    gris y sin flecha. Antes, 0 % se mostraba como "↑ +0.0 %" en rojo, como si
    subiera, porque Streamlit toma el texto "+0.0 %" como positivo."""
    if abs(cambio) < CAMBIO_CERO:
        return {"delta": "sin cambio", "delta_color": "off", "delta_arrow": "off"}
    return {"delta": porcentaje(cambio), "delta_color": "inverse"}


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
