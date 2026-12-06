"""Simulador: ¿y si se repite un evento pasado (bloqueos, tormentas) o cambian los precios?"""

import pandas as pd
import streamlit as st

import cliente
from formato import mes_corto, mes_largo, nombre_corto, porcentaje, quetzales
from graficas import escenario_vs_normal

PERSONALIZADO = "personalizado"

st.title("¿Y si...? Simulador de escenarios")
st.caption("Mira cómo cambiaría el pronóstico si se repitiera un evento del pasado, "
           "o si los precios subieran o bajaran.")

try:
    lista = cliente.escenarios()
    productos = cliente.productos()
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()
if not productos:
    st.warning("Todavía no hay datos cargados.", icon=":material/warning:")
    st.stop()

# Los eventos más recientes primero; al final, el ajuste libre.
opciones = {e["id"]: f"{e['nombre']} ({mes_corto(e['inicio'])})" for e in reversed(lista)}
opciones[PERSONALIZADO] = "Personalizado: yo digo cuánto suben o bajan los precios"
ids = list(opciones)

# Meses del pronóstico, para elegir cuándo empieza el escenario.
a, m = map(int, max(p["ultimo_dato"] for p in productos).split("-"))
horizonte = [f"{a + (m + k - 1) // 12}-{(m + k - 1) % 12 + 1:02d}" for k in range(1, 7)]

c1, c2 = st.columns([2, 1])
escenario = c1.selectbox("Escenario", ids, format_func=opciones.get,
                         index=ids.index("bloqueos-2023") if "bloqueos-2023" in ids else 0)
inicio = c2.selectbox("Empieza en", horizonte, format_func=mes_largo)
ajuste, duracion = None, 2
if escenario == PERSONALIZADO:
    a1, a2 = st.columns(2)
    ajuste = a1.slider("Cambio de precio", -50, 100, 20, step=5, format="%d %%") / 100
    duracion = a2.slider("Meses que dura", 1, 6, 2)

try:
    with st.spinner("Calculando el escenario..."):
        r = cliente.simular(escenario, ajuste, duracion, horizonte.index(inicio) + 1)
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()

esc = r["escenario"]
if esc["descripcion"] and esc["id"] != PERSONALIZADO:
    periodo = mes_largo(esc["inicio"]) + ("" if esc["fin"] == esc["inicio"] else f" a {mes_largo(esc['fin'])}")
    st.info(f"**{esc['nombre']}** ({periodo}). {esc['descripcion']}", icon=":material/history:")
st.caption(r["metodo"])


def fila(p: dict) -> dict:
    j = next((i for i, x in enumerate(p["base"]) if x["mes"] == p["mes_mayor_impacto"]), 0)
    return {
        "id": p["producto"],
        "Producto": f"{nombre_corto(p['nombre'])} ({p['unidad'].lower()})",
        "Mes de mayor efecto": mes_largo(p["mes_mayor_impacto"]) if p["mes_mayor_impacto"] else "—",
        "Precio normal": p["base"][j]["precio"],
        "Con el escenario": p["escenario"][j]["precio"],
        "Cambio": porcentaje(p["cambio_maximo"]) if p["con_datos"] else "sin datos del evento",
        "_orden": abs(p["cambio_maximo"]),
    }


tabla = pd.DataFrame([fila(p) for p in r["productos"]]).sort_values("_orden", ascending=False)
st.subheader("Efecto en cada producto")
sel = st.dataframe(
    tabla.drop(columns=["id", "_orden"]), hide_index=True, width="stretch",
    on_select="rerun", selection_mode="single-row", key="tabla_escenario",
    column_config={c: st.column_config.NumberColumn(format="Q%,.2f")
                   for c in ["Precio normal", "Con el escenario"]})
st.caption("Selecciona un producto para ver su gráfica. Las verduras cambian mucho de un año a otro: "
           "el mismo evento podría tener otro efecto.")

filas = sel.selection.rows
elegido = tabla.iloc[filas[0] if filas else 0]
impacto = next(p for p in r["productos"] if p["producto"] == elegido["id"])
try:
    a, m = map(int, impacto["base"][0]["mes"].split("-"))
    hist = cliente.precios(elegido["id"], f"{a - 2}-{m:02d}")
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()

st.subheader(elegido["Producto"])
if not impacto["con_datos"]:
    st.caption("No hay precios de este producto durante ese evento, así que el escenario no lo cambia.")
elif impacto["mes_mayor_impacto"]:
    j = [x["mes"] for x in impacto["base"]].index(impacto["mes_mayor_impacto"])
    con, sin = impacto["escenario"][j], impacto["base"][j]
    st.caption(f"Con el escenario, en {mes_largo(con['mes'])} se esperaría {quetzales(con['precio'])} "
               f"(rango {quetzales(con['lim_inf'])} – {quetzales(con['lim_sup'])}) en vez de "
               f"{quetzales(sin['precio'])}. Después el precio vuelve al pronóstico normal.")
st.plotly_chart(escenario_vs_normal(hist, impacto), width="stretch", theme="streamlit")
