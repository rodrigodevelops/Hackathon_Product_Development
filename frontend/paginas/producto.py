"""Producto: historial, pronóstico con rango y cómo se calculó."""

import pandas as pd
import streamlit as st

import cliente
from formato import delta_de_precio, descripcion_modelo, mes_largo, nombre_corto, quetzales
from graficas import historial_y_pronostico

RANGOS = {"2 años": 2, "5 años": 5, "10 años": 10, "Todo": None}
MESES = [1, 2, 3]   # el modelo pronostica hasta 3 meses
RECOMENDACIONES = {
    "comprar_ahora": (":material/shopping_cart:", "Conviene comprar ahora", st.warning),
    "esperar": (":material/schedule:", "Conviene esperar", st.info),
    "indiferente": (":material/check_circle:", "No hay apuro", st.success),
}

try:
    productos = cliente.productos()
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()
if not productos:
    st.warning("Todavía no hay datos cargados. Pide a quien administra la app que los actualice.",
               icon=":material/hourglass_empty:")
    st.stop()

ids = [p["id"] for p in productos]
por_id = {p["id"]: p for p in productos}
# Viene de la tabla de Inicio o de un enlace ?producto=...
inicial = st.session_state.pop("producto", None) or st.query_params.get("producto")

# --- Barra de selección --------------------------------------------------------------
c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
producto_id = c1.selectbox(
    "Producto", ids, index=ids.index(inicial) if inicial in ids else 0,
    format_func=lambda i: f"{nombre_corto(por_id[i]['nombre'])} ({por_id[i]['unidad'].lower()})")
meses = c2.segmented_control("¿Cuántos meses quieres ver?", MESES, default=3, key="producto_meses",
                             format_func=lambda m: f"{m} m", width="stretch") or 3
st.query_params["producto"] = producto_id

info = por_id[producto_id]
# Se lee antes de dibujar el control (va junto a la gráfica); si lo desmarcan, 2 años.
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

# --- Encabezado ----------------------------------------------------------------------
st.title(nombre_corto(info["nombre"]))
with st.container(horizontal=True, gap="small"):
    st.badge(info["unidad"], icon=":material/scale:", color="gray")
    if info.get("grupo"):
        st.badge(info["grupo"], icon=":material/category:", color="gray")
    st.badge(f"Mercado {info['mercado']} · precio al mayorista", icon=":material/storefront:", color="gray")
st.caption(info["nombre"])

# --- Cifras clave ------------------------------------------------------------------------
ultimo = pron["ultimo_precio"]
final = pron["pronostico"][-1]
m1, m2, m3 = st.columns(3)
m1.metric(f"Último precio real · {mes_largo(pron['ultimo_dato_real'])}", quetzales(ultimo),
          border=True, height="stretch")
m2.metric(f"Esperado en {mes_largo(final['mes'])}", quetzales(final["precio"]), border=True,
          height="stretch", **delta_de_precio(final["precio"] / ultimo - 1))
# Redondeado para que quepa en la tarjeta; el valor exacto va en la etiqueta de abajo.
m3.metric("Rango probable", f"Q{final['lim_inf']:,.0f} – Q{final['lim_sup']:,.0f}",
          border=True, height="stretch", delta=f"de {quetzales(final['lim_inf'])} a {quetzales(final['lim_sup'])}",
          delta_color="off", delta_arrow="off",
          help="Lo más probable es que el precio quede entre estos dos valores.")

# --- Recomendación en lenguaje sencillo (LLM) ----------------------------------------------
clave = f"explicacion-{producto_id}-{meses}"
if clave not in st.session_state:
    with st.container(border=True, horizontal=True, vertical_alignment="center", gap="medium"):
        st.markdown(":material/lightbulb: **¿Compro ahora o espero?**  \n"
                    "Te explicamos este pronóstico en palabras sencillas, con una recomendación.")
        if st.button("Simplificar explicación", icon=":material/auto_awesome:", type="primary"):
            try:
                with st.spinner("Preparando la explicación..."):
                    st.session_state[clave] = cliente.explicar(producto_id, meses)
                st.rerun()   # para que el botón desaparezca y quede solo la explicación
            except cliente.ErrorAPI as e:
                st.error(str(e), icon=":material/error:")
if clave in st.session_state:
    exp = st.session_state[clave]
    icono, titulo, caja = RECOMENDACIONES[exp["recomendacion"]]
    caja(f"**{titulo}**\n\n{exp['resumen']}", icon=icono)
    ctx = exp.get("contexto")
    if ctx:
        with st.expander("¿Por qué este pronóstico?", icon=":material/query_stats:"):
            for v in ctx["variables"]:
                st.markdown(f"- **{v['variable'].capitalize()}** ({v['descripcion']}): "
                            f"{v['efecto_pct']:+.1f} %")
            c = ctx["comparacion"]
            if c["precio_mismo_mes_anio_pasado"] is not None:
                st.markdown(f"- En {mes_largo(c['mes_anio_pasado'])} costaba "
                            f"{quetzales(c['precio_mismo_mes_anio_pasado'])}; el promedio de ese mes en "
                            f"{len(c['anios_promedio'])} años fue {quetzales(c['promedio_mismo_mes_3_anios'])}.")
            st.caption(f"Confianza {ctx['confianza']['nivel']}. {ctx['confianza']['texto']}")
    if exp["cifras_no_verificadas"]:
        st.caption(":material/warning: Revisa estas cifras, no se pudieron comprobar con los datos: "
                   + ", ".join(exp["cifras_no_verificadas"]))
    st.caption(":material/auto_awesome: Explicación generada con IA a partir de los datos; la "
               "recomendación sale de reglas sobre el pronóstico." if exp["generado_por"].startswith("llm:")
               else ":material/info: Explicación automática (el asistente de IA no está disponible).")

# --- Gráfica ------------------------------------------------------------------------------------
with st.container(border=True):
    titulo, control = st.columns([3, 2], vertical_alignment="center")
    titulo.markdown(f"**Precio real y pronóstico** · quetzales por {info['unidad'].lower()}")
    with control:
        st.segmented_control("Historial", list(RANGOS), default="2 años", key="rango",
                             label_visibility="collapsed", width="stretch")
    st.plotly_chart(historial_y_pronostico(hist, pron), width="stretch", theme="streamlit")

# --- Detalle ---------------------------------------------------------------------------------------
como, datos = st.tabs([":material/help: ¿Cómo se calcula?", ":material/table: Ver los datos"])
with como:
    st.markdown(descripcion_modelo(pron["modelo"]))
    st.markdown("El MAGA publica los precios con unos meses de retraso, así que el "
                "pronóstico empieza el mes siguiente al último dato real.")
with datos:
    t1, t2 = st.columns(2)
    t1.markdown("**Pronóstico**")
    t1.dataframe(
        pd.DataFrame(pron["pronostico"]).assign(mes=lambda d: d["mes"].map(mes_largo)).rename(
            columns={"mes": "Mes", "precio": "Precio", "lim_inf": "Mínimo", "lim_sup": "Máximo"}),
        hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="Q%,.2f")
                       for c in ["Precio", "Mínimo", "Máximo"]})
    t2.markdown("**Historial**")
    t2.dataframe(
        pd.DataFrame(hist["precios"][::-1]).assign(mes=lambda d: d["mes"].map(mes_largo)).rename(
            columns={"mes": "Mes", "precio": "Precio"}),
        hide_index=True, width="stretch", height=250,
        column_config={"Precio": st.column_config.NumberColumn(format="Q%,.2f")})
