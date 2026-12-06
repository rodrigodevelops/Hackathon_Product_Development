"""Mi menú: la lista de compras del usuario y cuánto costará en los próximos meses."""

import pandas as pd
import streamlit as st

import cliente
from formato import mes_corto, mes_largo, nombre_corto, porcentaje, quetzales
from graficas import costo_menu

# Ejemplo de un comedor escolar; el usuario lo cambia a su gusto.
EJEMPLO = [("frijol-negro", 2.0), ("arroz", 1.0), ("maiz-blanco", 3.0), ("tomate", 2.0), ("papa", 1.0)]
SIN_ESCENARIO = ""
PERSONALIZADO = "personalizado"

st.title("Mi menú")
st.caption("Arma tu lista de compras del mes y mira cuánto costará en los próximos meses. "
           "Las cantidades van en la unidad en que el MAGA publica cada precio (quintal, caja, red...).")

try:
    productos = cliente.productos()
    lista_escenarios = cliente.escenarios()
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()
if not productos:
    st.warning("Todavía no hay datos cargados.", icon=":material/warning:")
    st.stop()

etiqueta = {p["id"]: f"{nombre_corto(p['nombre'])} ({p['unidad'].lower()})" for p in productos}
por_etiqueta = {v: k for k, v in etiqueta.items()}

if "menu" not in st.session_state:
    st.session_state.menu = pd.DataFrame(
        [{"Producto": etiqueta[p], "Cantidad": q} for p, q in EJEMPLO if p in etiqueta])

izq, der = st.columns([3, 2])
with izq:
    editado = st.data_editor(
        st.session_state.menu, num_rows="dynamic", hide_index=True, width="stretch", key="editor_menu",
        column_config={
            "Producto": st.column_config.SelectboxColumn(options=list(etiqueta.values()), required=True),
            "Cantidad": st.column_config.NumberColumn(min_value=0.0, max_value=100_000.0, step=0.5,
                                                      required=True)})
with der:
    meses = st.select_slider("Meses a pronosticar", options=[1, 2, 3, 4, 5, 6], value=3)
    opciones = {SIN_ESCENARIO: "Sin escenario (pronóstico normal)"}
    opciones |= {e["id"]: f"¿Y si se repite: {e['nombre']}?" for e in reversed(lista_escenarios)}
    opciones[PERSONALIZADO] = "¿Y si los precios cambian? (personalizado)"
    escenario = st.selectbox("Escenario", list(opciones), format_func=opciones.get)
    ajuste, duracion = None, 2
    if escenario == PERSONALIZADO:
        ajuste = st.slider("Cambio de precio", -50, 100, 20, step=5, format="%d %%") / 100
        duracion = st.slider("Meses que dura", 1, 6, 2)

validas = editado.dropna()
validas = validas[validas["Cantidad"] > 0]
if validas.empty:
    st.info("Agrega al menos un producto con su cantidad.", icon=":material/add_shopping_cart:")
    st.stop()
items = tuple((por_etiqueta[p], float(q)) for p, q in zip(validas["Producto"], validas["Cantidad"]))

try:
    with st.spinner("Calculando el costo..."):
        d = cliente.costo_menu(items, meses, escenario or None, ajuste, duracion)
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()

if d["escenario"]:
    st.info(f"Con el escenario: **{d['escenario']['nombre']}**. Muestra qué pasaría si se repitiera, "
            "no que vaya a pasar.", icon=":material/science:")

final = d["meses"][-1]
m1, m2, m3 = st.columns(3)
m1.metric(f"Con los últimos precios reales ({mes_largo(d['ultimo_dato_real'])})", quetzales(d["costo_actual"]))
m2.metric(f"Esperado en {mes_largo(final['mes'])}", quetzales(final["costo"]),
          delta=porcentaje(final["costo"] / d["costo_actual"] - 1), delta_color="inverse")
# Sin centavos: con totales grandes el rango no cabe en la tarjeta.
m3.metric("Rango probable", f"Q{final['lim_inf']:,.0f} – Q{final['lim_sup']:,.0f}")

if len(d["meses"]) > 1:
    barato = min(d["meses"], key=lambda x: x["costo"])
    st.caption(f":material/savings: De los meses pronosticados, el más barato para comprar todo es "
               f"**{mes_largo(barato['mes'])}** ({quetzales(barato['costo'])}).")

st.plotly_chart(costo_menu(d), width="stretch", theme="streamlit")
st.caption("El rango total supone que todos los productos salen al mínimo (o al máximo) a la vez, "
           "así que es amplio a propósito.")

st.subheader("Detalle por producto")
col_final = f"Costo en {mes_corto(final['mes'])}"
st.dataframe(
    pd.DataFrame([{
        "Producto": nombre_corto(l["nombre"]),
        "Cantidad": l["cantidad"],
        "Unidad": l["unidad"].lower(),
        "Precio real": l["precio_actual"],
        "Costo real": l["costo_actual"],
        col_final: l["costos"][-1]["costo"],
        "Cambio": porcentaje(l["costos"][-1]["costo"] / l["costo_actual"] - 1),
    } for l in d["lineas"]]),
    hide_index=True, width="stretch",
    column_config={c: st.column_config.NumberColumn(format="Q%,.2f")
                   for c in ["Precio real", "Costo real", col_final]})
