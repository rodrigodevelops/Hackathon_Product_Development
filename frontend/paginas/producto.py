"""Producto: historial, pronóstico con rango y cómo se calculó."""

import pandas as pd
import streamlit as st

import cliente
from formato import descripcion_modelo, mes_largo, nombre_corto, porcentaje, quetzales
from graficas import historial_y_pronostico

RANGOS = {"2 años": 2, "5 años": 5, "10 años": 10, "Todo": None}

try:
    productos = cliente.productos()
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()
if not productos:
    st.warning("Todavía no hay datos cargados.", icon=":material/warning:")
    st.stop()

ids = [p["id"] for p in productos]
por_id = {p["id"]: p for p in productos}
# Viene de la tabla de Inicio o de un enlace ?producto=...
inicial = st.session_state.pop("producto", None) or st.query_params.get("producto")

c1, c2 = st.columns([2, 1])
producto_id = c1.selectbox(
    "Producto", ids, index=ids.index(inicial) if inicial in ids else 0,
    format_func=lambda i: f"{nombre_corto(por_id[i]['nombre'])} ({por_id[i]['unidad'].lower()})")
meses = c2.select_slider("Meses a pronosticar", options=[1, 2, 3, 4, 5, 6], value=3)
st.query_params["producto"] = producto_id

info = por_id[producto_id]
# Se lee antes de dibujar el control (va encima de la gráfica); si lo desmarcan, 2 años.
rango = st.session_state.get("rango") or "2 años"
try:
    pron = cliente.pronostico(producto_id, meses)
    anios = RANGOS[rango]
    desde = None
    if anios:
        a, m = map(int, info["ultimo_dato"].split("-"))
        desde = f"{a - anios}-{m:02d}"
    hist = cliente.precios(producto_id, desde)
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()

st.title(nombre_corto(info["nombre"]))
st.caption(f"{info['nombre']} · {info['unidad']} · mercado {info['mercado']}, precio al mayorista")

ultimo = pron["ultimo_precio"]
final = pron["pronostico"][-1]
m1, m2, m3 = st.columns(3)
m1.metric(f"Último precio real ({mes_largo(pron['ultimo_dato_real'])})", quetzales(ultimo))
m2.metric(f"Esperado en {mes_largo(final['mes'])}", quetzales(final["precio"]),
          delta=porcentaje(final["precio"] / ultimo - 1), delta_color="inverse")
m3.metric("Rango probable", f"{quetzales(final['lim_inf'])} – {quetzales(final['lim_sup'])}")

# --- Explicación en lenguaje sencillo (LLM) ----------------------------------
RECOMENDACIONES = {
    "comprar_ahora": (":material/shopping_cart:", "Conviene comprar ahora", st.warning),
    "esperar": (":material/schedule:", "Conviene esperar", st.info),
    "indiferente": (":material/check_circle:", "No hay apuro", st.success),
}
clave = f"explicacion-{producto_id}-{meses}"
if clave not in st.session_state:
    if st.button("Explicar en lenguaje sencillo", icon=":material/lightbulb:"):
        try:
            with st.spinner("Preparando la explicación..."):
                st.session_state[clave] = cliente.explicar(producto_id, meses)
            st.rerun()   # para que el botón desaparezca y quede solo la explicación
        except cliente.ErrorAPI as e:
            st.error(str(e), icon=":material/error:")
if clave in st.session_state:
    exp = st.session_state[clave]
    icono, titulo, caja = RECOMENDACIONES[exp["recomendacion"]]
    caja(f"**{titulo}.** {exp['resumen']}", icon=icono)
    if exp["cifras_no_verificadas"]:
        st.caption(":material/warning: Revisa estas cifras, no se pudieron comprobar con los datos: "
                   + ", ".join(exp["cifras_no_verificadas"]))
    st.caption("Explicación generada con IA a partir de los datos; la recomendación sale de reglas "
               "sobre el pronóstico." if exp["generado_por"].startswith("llm:")
               else "Explicación automática (el asistente de IA no está disponible).")

st.segmented_control("Historial", list(RANGOS), default="2 años", key="rango")
st.plotly_chart(historial_y_pronostico(hist, pron), width="stretch", theme="streamlit")

with st.expander("¿Cómo se calcula este pronóstico?"):
    st.markdown(descripcion_modelo(pron["modelo"]))
    st.markdown("El MAGA publica los precios con unos meses de retraso, así que el "
                "pronóstico empieza el mes siguiente al último dato real.")

with st.expander("Ver los datos"):
    t1, t2 = st.columns(2)
    t1.markdown("**Pronóstico**")
    t1.dataframe(
        pd.DataFrame(pron["pronostico"]).assign(mes=lambda d: d["mes"].map(mes_largo)).rename(
            columns={"mes": "Mes", "precio": "Precio", "lim_inf": "Mínimo", "lim_sup": "Máximo"}),
        hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="Q%.2f")
                       for c in ["Precio", "Mínimo", "Máximo"]})
    t2.markdown("**Historial**")
    t2.dataframe(
        pd.DataFrame(hist["precios"][::-1]).assign(mes=lambda d: d["mes"].map(mes_largo)).rename(
            columns={"mes": "Mes", "precio": "Precio"}),
        hide_index=True, width="stretch", height=250,
        column_config={"Precio": st.column_config.NumberColumn(format="Q%.2f")})
