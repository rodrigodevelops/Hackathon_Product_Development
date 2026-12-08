"""Mi menú: la lista de compras del usuario y cuánto costará en los próximos meses."""

import pandas as pd
import streamlit as st

import cliente
from formato import (cambio_con_flecha, delta_de_precio, estilo_cambio, mes_corto, mes_largo,
                     nombre_corto, quetzales)
from graficas import costo_menu

# Ejemplo de un comedor escolar; el usuario lo cambia a su gusto.
EJEMPLO = [("frijol-negro", 2.0), ("arroz", 1.0), ("maiz-blanco", 3.0), ("tomate", 2.0), ("papa", 1.0)]
SIN_ESCENARIO = ""
PERSONALIZADO = "personalizado"
MESES = [1, 2, 3]   # el modelo pronostica hasta 3 meses

st.title("Mi menú")
st.caption("Arma tu lista de compras y mira cuánto te costará en los próximos meses.")

try:
    productos = cliente.productos()
    lista_escenarios = cliente.escenarios()
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()
if not productos:
    st.warning("Todavía no hay datos cargados. Pide a quien administra la app que los actualice.",
               icon=":material/hourglass_empty:")
    st.stop()

etiqueta = {p["id"]: f"{nombre_corto(p['nombre'])} ({p['unidad'].lower()})" for p in productos}
por_etiqueta = {v: k for k, v in etiqueta.items()}

if "menu" not in st.session_state:
    st.session_state.menu = pd.DataFrame(
        [{"Producto": etiqueta[p], "Cantidad": q} for p, q in EJEMPLO if p in etiqueta])

# --- Lista y opciones ------------------------------------------------------------------
izq, der = st.columns([3, 2])
with izq.container(border=True, height="stretch"):
    st.markdown(":material/shopping_basket: **Tu lista de compras**")
    st.caption("Viene con un ejemplo de comedor escolar: cámbialo a tu gusto. Las cantidades van en "
               "la unidad en que el MAGA publica cada precio (quintal, caja, red...).")
    editado = st.data_editor(
        st.session_state.menu, num_rows="dynamic", hide_index=True, width="stretch", key="editor_menu",
        column_config={
            "Producto": st.column_config.SelectboxColumn(options=list(etiqueta.values()), required=True),
            "Cantidad": st.column_config.NumberColumn(min_value=0.0, max_value=100_000.0, step=0.5,
                                                      required=True)})
with der.container(border=True, height="stretch"):
    st.markdown(":material/tune: **Opciones**")
    meses = st.segmented_control("¿Cuántos meses quieres ver?", MESES, default=3, key="menu_meses",
                                 format_func=lambda m: f"{m} m", width="stretch") or 3
    opciones = {SIN_ESCENARIO: "Sin escenario (pronóstico normal)"}
    opciones |= {e["id"]: f"¿Y si se repite: {e['nombre']}?" for e in reversed(lista_escenarios)}
    opciones[PERSONALIZADO] = "¿Y si los precios cambian? (personalizado)"
    escenario = st.selectbox("Escenario", list(opciones), format_func=opciones.get)
    ajuste, duracion = None, 2
    if escenario == PERSONALIZADO:
        ajuste = st.slider("¿Cuánto cambian los precios?", -50, 100, 20, step=5, format="%d %%") / 100
        duracion = st.slider("¿Cuántos meses dura?", 1, 3, 2)

validas = editado.dropna()
validas = validas[validas["Cantidad"] > 0]
if validas.empty:
    st.info("Agrega al menos un producto con su cantidad para calcular el costo.",
            icon=":material/add_shopping_cart:")
    st.stop()
items = tuple((por_etiqueta[p], float(q)) for p, q in zip(validas["Producto"], validas["Cantidad"]))

try:
    with st.spinner("Calculando el costo..."):
        d = cliente.costo_menu(items, meses, escenario or None, ajuste, duracion)
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()

# --- Resultado --------------------------------------------------------------------------------
if d["escenario"]:
    st.info(f"Con el escenario **{d['escenario']['nombre']}**: muestra qué pasaría si se repitiera, "
            "no que vaya a pasar.", icon=":material/thunderstorm:")

final = d["meses"][-1]
barato = min(d["meses"], key=lambda x: x["costo"])
m1, m2, m3 = st.columns(3)
m1.metric(f"Costo con precios de {mes_largo(d['ultimo_dato_real'])}", quetzales(d["costo_actual"]),
          border=True, height="stretch")
m2.metric(f"Esperado en {mes_largo(final['mes'])}", quetzales(final["costo"]), border=True,
          height="stretch", **delta_de_precio(final["costo"] / d["costo_actual"] - 1))
# Compacto y sin centavos para que quepa; el valor exacto va en la etiqueta de abajo.
m3.metric("Rango probable", f"Q{final['lim_inf']:,.0f}–{final['lim_sup']:,.0f}", border=True,
          height="stretch", delta=f"de {quetzales(final['lim_inf'])} a {quetzales(final['lim_sup'])}",
          delta_color="off", delta_arrow="off",
          help="Si todos los productos salen al mínimo (o al máximo) a la vez: es amplio a propósito.")

with st.container(border=True):
    st.markdown("**Costo total del menú, mes a mes**")
    if len(d["meses"]) > 1:
        st.success(f"El mes más barato para comprar todo es **{mes_largo(barato['mes'])}**: "
                   f"{quetzales(barato['costo'])}.", icon=":material/savings:")
    st.plotly_chart(costo_menu(d), width="stretch", theme="streamlit")

st.subheader("Detalle por producto")
col_final = f"Costo en {mes_corto(final['mes'])}"
detalle = pd.DataFrame([{
    "Producto": nombre_corto(l["nombre"]),
    "Cantidad": l["cantidad"],
    "Unidad": l["unidad"].lower(),
    "Precio real": l["precio_actual"],
    "Costo real": l["costo_actual"],
    col_final: l["costos"][-1]["costo"],
    "Cambio": l["costos"][-1]["costo"] / l["costo_actual"] - 1,
} for l in d["lineas"]])
st.dataframe(
    detalle.style.format({"Cambio": cambio_con_flecha}).map(estilo_cambio, subset=["Cambio"]),
    hide_index=True, width="stretch",
    column_config={**{c: st.column_config.NumberColumn(format="Q%,.2f")
                      for c in ["Precio real", "Costo real", col_final]},
                   "Cantidad": st.column_config.NumberColumn(format="%g")})
