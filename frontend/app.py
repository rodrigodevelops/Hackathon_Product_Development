"""Interfaz de PrecioAlerta GT.

Regla de arquitectura: la interfaz SOLO habla con la API (variable API_URL).
Nunca se conecta directo a Postgres ni a MLflow.

Correr en tu máquina, desde la raíz del repositorio (con la API corriendo):
    streamlit run frontend/app.py
"""

import streamlit as st

import cliente

st.set_page_config(page_title="PrecioAlerta GT", page_icon="🌽", layout="wide")

paginas = st.navigation([
    st.Page("paginas/inicio.py", title="Inicio", icon=":material/home:", default=True),
    st.Page("paginas/producto.py", title="Producto", icon=":material/show_chart:",
            url_path="producto"),
    st.Page("paginas/menu.py", title="Mi menú", icon=":material/restaurant_menu:", url_path="menu"),
    st.Page("paginas/escenarios.py", title="¿Y si...?", icon=":material/science:",
            url_path="escenarios"),
    st.Page("paginas/chat.py", title="Pregúntale", icon=":material/chat:", url_path="chat"),
])

with st.sidebar:
    st.markdown("### PrecioAlerta GT")
    st.caption("Pronóstico de precios de alimentos básicos en Guatemala, "
               "con datos abiertos del MAGA.")
    lista, detalle = cliente.salud()
    if lista:
        st.caption(":material/check_circle: Conectado a la API")
    else:
        st.error(f"La API no está lista en {cliente.API_URL}. "
                 f"{detalle if detalle else 'No responde.'}", icon=":material/error:")

paginas.run()
