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


# Colores de "sube" y "baja" en las tablas, legibles en tema claro y oscuro.
COLOR_SUBE, COLOR_BAJA, COLOR_IGUAL = "#D64545", "#2E9E6A", "#7A8A82"


def estilo_cambio(valor) -> str:
    """CSS para una celda con un cambio (0.12 = 12 %): rojo si sube, verde si baja."""
    if valor is None or valor != valor:   # None o NaN
        return ""
    if abs(valor) < CAMBIO_CERO:
        return f"color: {COLOR_IGUAL}"
    return f"color: {COLOR_SUBE if valor > 0 else COLOR_BAJA}; font-weight: 700"


def mes_largo(mes: str) -> str:
    """'2026-07' -> 'julio 2026'."""
    anio, m = mes.split("-")
    return f"{MESES[int(m) - 1]} {anio}"


def sumar_meses(mes: str, n: int) -> str:
    """'2026-07' + 3 -> '2026-10'."""
    anio, m = map(int, mes.split("-"))
    total = anio * 12 + m - 1 + n
    return f"{total // 12}-{total % 12 + 1:02d}"


def cambio_con_flecha(cambio: float | None) -> str:
    """0.158 -> '▲ +15.8 %', -0.094 -> '▼ -9.4 %', 0 -> '= 0.0 %'. La flecha repite lo
    que dice el color, para quien no distingue el rojo del verde."""
    if cambio is None:
        return "—"
    if abs(cambio) < CAMBIO_CERO:
        return "= 0.0 %"
    return f"{'▲' if cambio > 0 else '▼'} {porcentaje(cambio)}"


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
    return (f"Modelo entrenado ({modelo}), registrado en MLflow: LightGBM con la historia "
            "de precios de todos los productos. El rango es su intervalo del 80 %: en las "
            "pruebas con meses pasados, el precio real cayó dentro 8 de cada 10 veces.")
