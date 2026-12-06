"""Inicio: alertas de alza y resumen de todos los productos."""

import pandas as pd
import streamlit as st

import cliente
from formato import mes_largo, nombre_corto, porcentaje, quetzales


def resumen(productos: list[dict], meses: int) -> pd.DataFrame:
    """Una fila por producto: último precio, cambios recientes y precio esperado."""
    filas = []
    for p in productos:
        hist = cliente.precios(p["id"])["precios"]
        pron = cliente.pronostico(p["id"], meses)
        ultimo = hist[-1]["precio"]
        anterior = hist[-2]["precio"] if len(hist) > 1 else None
        hace_un_anio = hist[-13]["precio"] if len(hist) > 12 else None
        esperado = pron["pronostico"][-1]["precio"]
        filas.append({
            "id": p["id"],
            "Producto": nombre_corto(p["nombre"]),
            "Grupo": p["grupo"],
            "Unidad": p["unidad"],
            "Último precio": ultimo,
            "vs. mes anterior": ultimo / anterior - 1 if anterior else None,
            "vs. hace un año": ultimo / hace_un_anio - 1 if hace_un_anio else None,
            "Precio esperado": esperado,
            "Cambio esperado": esperado / ultimo - 1,
            "Últimos 24 meses": [x["precio"] for x in hist[-24:]],
            "Modelo": pron["modelo"],
        })
    return pd.DataFrame(filas)


st.title("¿Qué va a subir?")
st.caption("Precios al mayorista en el mercado La Terminal, publicados por el MAGA, "
           "y su pronóstico para los próximos meses.")

try:
    productos = cliente.productos()
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()

if not productos:
    st.warning("Todavía no hay datos cargados. Corre la actualización de datos en Airflow.",
               icon=":material/warning:")
    st.stop()

ultimo_dato = max(p["ultimo_dato"] for p in productos if p["ultimo_dato"])

c1, c2 = st.columns(2)
meses = c1.select_slider("Horizonte del pronóstico", options=[1, 2, 3, 4, 5, 6], value=3,
                         format_func=lambda m: f"{m} {'mes' if m == 1 else 'meses'}")
umbral = c2.select_slider("Avisar si el precio sube al menos", options=[0.05, 0.10, 0.15, 0.20, 0.30],
                          value=0.10, format_func=lambda u: f"{u:.0%}")

st.info(f"El MAGA publica con unos meses de retraso: el último precio real es de "
        f"**{mes_largo(ultimo_dato)}**, y el pronóstico cubre los {meses} meses siguientes.",
        icon=":material/info:")

# --- Alertas -----------------------------------------------------------------
st.subheader("Alertas de alza")
try:
    with st.spinner("Calculando pronósticos..."):
        datos_alertas = cliente.alertas(umbral, meses)
        tabla = resumen(productos, meses)
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()

alertas = datos_alertas["alertas"]
if alertas:
    columnas = st.columns(min(len(alertas), 3))
    for i, a in enumerate(alertas):
        with columnas[i % len(columnas)].container(border=True):
            st.markdown(f":material/trending_up: **{nombre_corto(a['nombre'])}**")
            st.metric(f"Precio esperado en {mes_largo(a['mes'])}", quetzales(a["precio_esperado"]),
                      delta=porcentaje(a["cambio"]), delta_color="inverse")
            st.caption(f"Hoy: {quetzales(a['precio_actual'])} por {a['unidad'].lower()}")
else:
    st.success(f"Ningún producto sube {umbral:.0%} o más en los próximos {meses} meses.",
               icon=":material/check_circle:")
    if (tabla["Modelo"] == "ingenuo").all():
        st.caption("Por ahora los pronósticos usan el modelo ingenuo, que repite el último "
                   "precio y por eso no anticipa alzas. Las alertas aparecerán cuando el "
                   "modelo entrenado esté disponible.")

# --- Resumen ------------------------------------------------------------------
st.subheader("Todos los productos")
st.caption("Selecciona una fila para ver su historial y pronóstico.")
seleccion = st.dataframe(
    tabla.drop(columns=["id", "Modelo"]),
    hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
    column_config={
        "Último precio": st.column_config.NumberColumn(format="Q%,.2f"),
        "Precio esperado": st.column_config.NumberColumn(
            format="Q%,.2f", help=f"Precio pronosticado para dentro de {meses} meses"),
        "vs. mes anterior": st.column_config.NumberColumn(format="percent"),
        "vs. hace un año": st.column_config.NumberColumn(format="percent"),
        "Cambio esperado": st.column_config.NumberColumn(format="percent"),
        "Últimos 24 meses": st.column_config.LineChartColumn(width="small"),
    },
)
if seleccion.selection.rows:
    st.session_state["producto"] = tabla.iloc[seleccion.selection.rows[0]]["id"]
    st.switch_page("paginas/producto.py")
