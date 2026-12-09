"""Inicio: panel con las alertas de alza y el resumen de todos los productos."""

import pandas as pd
import streamlit as st

import cliente
from formato import (cambio_con_flecha, delta_de_precio, estilo_cambio, mes_corto, mes_largo,
                     nombre_corto, quetzales, sumar_meses)

MESES = [1, 2, 3]   # el modelo pronostica hasta 3 meses
UMBRALES = [0.05, 0.10, 0.15, 0.20, 0.30]


def resumen(productos: list[dict], meses: int) -> pd.DataFrame:
    """Una fila por producto: último precio, cambio en un año, tendencia y precio esperado."""
    filas = []
    for p in productos:
        hist = cliente.precios(p["id"])["precios"]
        pron = cliente.pronostico(p["id"], meses)
        ultimo = hist[-1]["precio"]
        hace_un_anio = hist[-13]["precio"] if len(hist) > 12 else None
        esperado = pron["pronostico"][-1]["precio"]
        filas.append({
            "id": p["id"],
            "Producto": nombre_corto(p["nombre"]),
            "Unidad": p["unidad"],
            "Precio hoy": ultimo,
            "Tendencia": [x["precio"] for x in hist[-24:]],
            "En un año": ultimo / hace_un_anio - 1 if hace_un_anio else None,
            "Esperado": esperado,
            "Cambio esperado": esperado / ultimo - 1,
            "Modelo": pron["modelo"],
        })
    return pd.DataFrame(filas)


def tarjeta_alerta(a: dict, tendencia: list[float]) -> None:
    with st.container(border=True):
        st.markdown(f"**{nombre_corto(a['nombre'])}**")
        with st.container(horizontal=True, gap="small"):
            st.badge(f"Alza {a.get('nivel', 'media')}", icon=":material/trending_up:",
                     color="red" if a.get("nivel") == "alta" else "orange")
            st.badge(a["unidad"], icon=":material/scale:", color="gray")
        st.metric(f"Esperado en {mes_largo(a['mes'])}", quetzales(a["precio_esperado"]),
                  chart_data=tendencia + [a["precio_esperado"]], chart_type="area",
                  **delta_de_precio(a["cambio"]))
        st.caption(f"Hoy: {quetzales(a['precio_actual'])}")


# --- Datos ---------------------------------------------------------------------
try:
    productos = cliente.productos()
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()
if not productos:
    st.warning("Todavía no hay datos cargados. Pide a quien administra la app que los actualice.",
               icon=":material/hourglass_empty:")
    st.stop()
ultimo_dato = max(p["ultimo_dato"] for p in productos if p["ultimo_dato"])

# --- Encabezado ----------------------------------------------------------------
titulo, ajustes = st.columns([4, 1], vertical_alignment="bottom")
with titulo:
    st.title("¿Qué va a subir?")
    st.caption("Precios al mayorista del mercado La Terminal y lo que se espera en los próximos meses.")
with ajustes.popover("Ajustes", icon=":material/tune:", width="stretch"):
    meses = st.select_slider("¿Cuántos meses quieres ver?", options=MESES, value=3, key="inicio_meses",
                             format_func=lambda m: f"{m} {'mes' if m == 1 else 'meses'}")
    umbral = st.select_slider("Avisarme si el precio sube al menos", options=UMBRALES, value=0.10,
                              key="inicio_umbral", format_func=lambda u: f"{u:.0%}")

fin = sumar_meses(ultimo_dato, meses)
with st.container(horizontal=True, gap="small"):
    st.badge(f"Último precio real: {mes_largo(ultimo_dato)}", icon=":material/event_available:",
             color="gray", help="El MAGA publica sus precios con unos meses de retraso.")
    st.badge(f"Pronóstico: {mes_corto(sumar_meses(ultimo_dato, 1))} a {mes_corto(fin)}",
             icon=":material/insights:", color="green",
             help="El pronóstico empieza el mes siguiente al último precio real.")

try:
    with st.spinner("Preparando el resumen..."):
        respuesta_alertas = cliente.alertas(umbral, meses)
        alertas = respuesta_alertas["alertas"]
        oportunidades = respuesta_alertas.get("oportunidades", [])
        tabla = resumen(productos, meses)
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()

# --- Cifras clave ----------------------------------------------------------------
mayor = tabla.loc[tabla["Cambio esperado"].idxmax()]
k1, k2, k3 = st.columns(3)
k1.metric("Productos que seguimos", len(tabla), border=True, height="stretch")
k2.metric("Alertas de alza", len(alertas), border=True, height="stretch",
          help=(respuesta_alertas.get("regla") or {}).get("descripcion",
                f"Productos cuyo precio esperado sube al menos {umbral:.0%} el próximo mes."))
if mayor["Cambio esperado"] >= 0.0005:
    k3.metric("Mayor alza esperada", cambio_con_flecha(mayor["Cambio esperado"]), border=True, height="stretch",
              delta=mayor["Producto"], delta_color="off", delta_arrow="off")
else:
    k3.metric("Mayor alza esperada", "Ninguna", border=True, height="stretch",
              help="Ningún producto sube en el pronóstico de estos meses.")

# --- Alertas ------------------------------------------------------------------------
st.subheader("Alertas de alza")
if alertas:
    tendencias = dict(zip(tabla["id"], tabla["Tendencia"]))
    columnas = st.columns(3)
    for i, a in enumerate(alertas):
        with columnas[i % 3]:
            tarjeta_alerta(a, tendencias.get(a["producto"], [])[-12:])
else:
    with st.container(border=True):
        st.markdown(f":material/check_circle: **Sin alertas por ahora.** Ningún producto sube "
                    f"{umbral:.0%} o más el próximo mes con suficiente seguridad.")
        if (tabla["Modelo"] == "ingenuo").all():
            st.caption("Los pronósticos todavía usan un modelo simple que repite el último precio, "
                       "por eso no anticipan alzas. Las alertas aparecerán con el modelo entrenado.")

# --- Oportunidades de compra ---------------------------------------------------------------
if oportunidades:
    st.subheader("Oportunidades de compra")
    st.caption("Productos que se espera que bajen el próximo mes: puede convenir esperar para comprarlos.")
    for o in oportunidades:
        st.markdown(f"- **{nombre_corto(o['nombre'])}**: de {quetzales(o['precio_actual'])} a "
                    f"{quetzales(o['precio_esperado'])} en {mes_largo(o['mes'])} "
                    f"({cambio_con_flecha(o['cambio'])})")

# --- Todos los productos --------------------------------------------------------------
st.subheader("Todos los productos")
st.caption("Toca una fila para ver el historial y el pronóstico del producto.")
vista = tabla.drop(columns=["id", "Modelo"]).rename(columns={"Esperado": f"Esperado en {mes_corto(fin)}"})
estilo = (vista.style
          .format({"En un año": cambio_con_flecha, "Cambio esperado": cambio_con_flecha})
          .map(estilo_cambio, subset=["En un año", "Cambio esperado"]))
seleccion = st.dataframe(
    estilo, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
    column_config={
        "Precio hoy": st.column_config.NumberColumn(format="Q%,.2f", help="Último precio real"),
        "Tendencia": st.column_config.LineChartColumn(width="small", color="#257de0",
                                                      help="Precio real de los últimos 2 años"),
        "En un año": st.column_config.TextColumn(help="Cambio del precio frente a hace 12 meses"),
        f"Esperado en {mes_corto(fin)}": st.column_config.NumberColumn(
            format="Q%,.2f", help=f"Precio pronosticado para {mes_largo(fin)}"),
        "Cambio esperado": st.column_config.TextColumn(help="Cambio esperado frente al precio de hoy"),
    },
)
if seleccion.selection.rows:
    st.session_state["producto"] = tabla.iloc[seleccion.selection.rows[0]]["id"]
    st.switch_page("paginas/producto.py")
