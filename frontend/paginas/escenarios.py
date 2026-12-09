"""Simulador: ¿y si se repite un evento pasado (bloqueos, tormentas) o cambian los precios?"""

import pandas as pd
import streamlit as st

import cliente
from formato import cambio_con_flecha, estilo_cambio, mes_largo, nombre_corto, quetzales
from graficas import escenario_vs_normal

PERSONALIZADO = "personalizado"
ICONOS = {"clima": ":material/thunderstorm:", "social": ":material/block:",
          "sanitario": ":material/coronavirus:", "economico": ":material/payments:",
          PERSONALIZADO: ":material/tune:"}

st.title("¿Y si...?")
st.caption("Mira cómo cambiaría el pronóstico si se repitiera un evento del pasado, "
           "o si los precios subieran o bajaran.")

try:
    lista = cliente.escenarios()
    productos = cliente.productos()
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()
if not productos:
    st.warning("Todavía no hay datos cargados. Pide a quien administra la app que los actualice.",
               icon=":material/hourglass_empty:")
    st.stop()

# Los eventos más recientes primero; al final, el ajuste libre.
eventos = {e["id"]: e for e in reversed(lista)}
etiquetas = {i: f"{ICONOS.get(e['tipo'], ':material/event:')} {e['nombre']} · {e['inicio'][:4]}"
             for i, e in eventos.items()}
etiquetas[PERSONALIZADO] = f"{ICONOS[PERSONALIZADO]} Yo digo cuánto cambian los precios"
ids = list(etiquetas)
por_defecto = "bloqueos-2023" if "bloqueos-2023" in ids else ids[0]

# Meses del pronóstico, para elegir cuándo empieza el escenario.
a, m = map(int, max(p["ultimo_dato"] for p in productos).split("-"))
horizonte = [f"{a + (m + k - 1) // 12}-{(m + k - 1) % 12 + 1:02d}" for k in range(1, 7)]

# --- Elegir el escenario -----------------------------------------------------------------
with st.container(border=True):
    st.markdown("**¿Qué pasaría si...?**")
    escenario = st.pills("Escenario", ids, default=por_defecto, format_func=etiquetas.get,
                         key="escenario", label_visibility="collapsed") or por_defecto
    c1, c2, c3 = st.columns(3)
    inicio = c1.selectbox("¿Desde qué mes?", horizonte, format_func=mes_largo)
    ajuste, duracion = None, 2
    if escenario == PERSONALIZADO:
        ajuste = c2.slider("¿Cuánto cambian los precios?", -50, 100, 20, step=5, format="%d %%") / 100
        duracion = c3.slider("¿Cuántos meses dura?", 1, 3, 2)

try:
    with st.spinner("Calculando el escenario..."):
        r = cliente.simular(escenario, ajuste, duracion, horizonte.index(inicio) + 1)
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()

esc = r["escenario"]
if esc["descripcion"] and esc["id"] != PERSONALIZADO:
    periodo = mes_largo(esc["inicio"]) + ("" if esc["fin"] == esc["inicio"] else f" a {mes_largo(esc['fin'])}")
    st.info(f"**{esc['nombre']}** · {periodo}\n\n{esc['descripcion']}", icon=":material/history:")
if r.get("advertencia"):
    st.warning(r["advertencia"], icon=":material/info:")
with st.expander("¿Cómo se calcula?", icon=":material/help:"):
    st.markdown(r["metodo"])
    st.caption("Las verduras cambian mucho de un año a otro: el mismo evento podría tener otro efecto.")


def fila(p: dict) -> dict:
    j = next((i for i, x in enumerate(p["base"]) if x["mes"] == p["mes_mayor_impacto"]), 0)
    return {
        "id": p["producto"],
        "Producto": f"{nombre_corto(p['nombre'])} ({p['unidad'].lower()})",
        "Mes de mayor efecto": mes_largo(p["mes_mayor_impacto"]) if p["mes_mayor_impacto"] else "—",
        "Precio normal": p["base"][j]["precio"],
        "Con el escenario": p["escenario"][j]["precio"],
        "Cambio": p["cambio_maximo"] if p["con_datos"] and (p.get("revision") or {}).get("mostrado", True) else None,
        "_orden": abs(p["cambio_maximo"]),
    }


tabla = pd.DataFrame([fila(p) for p in r["productos"]]).sort_values("_orden", ascending=False)

# --- Cifras clave ----------------------------------------------------------------------------
con_cambio = tabla.dropna(subset=["Cambio"])
mayor = tabla.iloc[0]
k1, k2, k3 = st.columns(3)
k1.metric("Productos que suben", int((con_cambio["Cambio"] >= 0.0005).sum()), border=True, height="stretch")
k2.metric("Productos que bajan", int((con_cambio["Cambio"] <= -0.0005).sum()), border=True, height="stretch")
if pd.notna(mayor["Cambio"]) and abs(mayor["Cambio"]) >= 0.0005:
    k3.metric("Mayor efecto", cambio_con_flecha(mayor["Cambio"]), border=True, height="stretch",
              delta=mayor["Producto"].split(" (")[0], delta_color="off", delta_arrow="off")
else:
    k3.metric("Mayor efecto", "Ninguno", border=True, height="stretch")

# --- Efecto en cada producto ----------------------------------------------------------------
st.subheader("Efecto en cada producto")
st.caption("Toca una fila para ver la gráfica de ese producto.")
sel = st.dataframe(
    tabla.drop(columns=["id", "_orden"]).style
         .format({"Cambio": lambda v: "no se aplica" if pd.isna(v) else cambio_con_flecha(v)})
         .map(estilo_cambio, subset=["Cambio"]),
    hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="tabla_escenario",
    column_config={c: st.column_config.NumberColumn(format="Q%,.2f")
                   for c in ["Precio normal", "Con el escenario"]})

filas = sel.selection.rows
elegido = tabla.iloc[filas[0] if filas else 0]
impacto = next(p for p in r["productos"] if p["producto"] == elegido["id"])
try:
    a, m = map(int, impacto["base"][0]["mes"].split("-"))
    hist = cliente.precios(elegido["id"], f"{a - 2}-{m:02d}")
except cliente.ErrorAPI as e:
    st.error(str(e), icon=":material/error:")
    st.stop()

# --- Gráfica del producto elegido -------------------------------------------------------------
with st.container(border=True):
    st.markdown(f"**{elegido['Producto']}** · con el escenario frente al pronóstico normal")
    revision = impacto.get("revision") or {}
    if not impacto["con_datos"]:
        st.caption("No hay precios de este producto durante ese evento, así que el escenario no lo cambia.")
    elif revision and not revision["mostrado"]:
        st.caption(f"El escenario no se aplica a este producto: {revision['motivo']}.")
    elif impacto["mes_mayor_impacto"]:
        j = [x["mes"] for x in impacto["base"]].index(impacto["mes_mayor_impacto"])
        con, sin = impacto["escenario"][j], impacto["base"][j]
        st.caption(f"Con el escenario, en {mes_largo(con['mes'])} se esperaría {quetzales(con['precio'])} "
                   f"(rango {quetzales(con['lim_inf'])} – {quetzales(con['lim_sup'])}) en vez de "
                   f"{quetzales(sin['precio'])}. Después el precio vuelve al pronóstico normal.")
        if revision.get("senal") == "dentro de la variación normal":
            st.caption(":material/warning: En este producto, el efecto del evento no se distingue de lo que "
                       "varía el precio en un año normal.")
    st.plotly_chart(escenario_vs_normal(hist, impacto), width="stretch", theme="streamlit")
