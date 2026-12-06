"""Interfaz de PrecioAlerta GT.

Regla de arquitectura: la interfaz SOLO habla con la API (variable API_URL).
Nunca se conecta directo a Postgres ni a MLflow.

Correr en tu máquina, desde la raíz del repositorio (con la API corriendo):
    streamlit run frontend/app.py
"""

import streamlit as st

import cliente

TAREAS = {"cargar_precios_maga": "Precios del MAGA", "cargar_eventos": "Eventos",
          "cargar_clima": "Clima", "validar_datos": "Validación", "exportar_datos": "Exportación",
          "entrenar_modelos": "Entrenamiento del modelo"}
ICONOS = {"pendiente": ":material/radio_button_unchecked:", "en_curso": ":material/sync:",
          "exitosa": ":material/check_circle:", "fallida": ":material/cancel:",
          "omitida": ":material/remove_circle_outline:", "reintentando": ":material/replay:"}


@st.fragment(run_every=5)
def avance_ingesta() -> None:
    """Avance de la última ingesta; se actualiza solo cada 5 segundos mientras corre."""
    ejecucion = st.session_state.get("ingesta")
    if not ejecucion:
        return
    try:
        d = cliente.estado_ingesta(ejecucion)
    except cliente.ErrorAPI as e:
        st.caption(f":material/error: {e}")
        return
    for t in d["tareas"]:
        st.caption(f"{ICONOS[t['estado']]} {TAREAS.get(t['tarea'], t['tarea'])}")
    if d["estado"] == "exitosa":
        st.success("Datos actualizados.", icon=":material/check_circle:")
        if st.session_state.get("ingesta_limpia") != ejecucion:
            st.cache_data.clear()   # que las páginas muestren los datos nuevos
            st.session_state.ingesta_limpia = ejecucion
    elif d["estado"] == "fallida":
        st.error("La actualización falló. Revisa el detalle en Airflow.", icon=":material/error:")
    else:
        st.caption("En curso..." if d["estado"] == "en_curso" else "En cola...")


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

    with st.expander("Actualizar datos", icon=":material/cloud_sync:"):
        st.caption("Busca los precios más recientes del MAGA, el clima y los eventos, "
                   "y vuelve a entrenar el modelo. Tarda unos minutos.")
        if st.button("Buscar datos nuevos", icon=":material/download:", width="stretch"):
            try:
                ingesta = cliente.ingestar()
                st.session_state.ingesta = ingesta["ejecucion"]
                if ingesta["ya_en_curso"]:
                    st.info("Ya había una actualización en curso; se muestra su avance.",
                            icon=":material/info:")
            except cliente.ErrorAPI as e:
                st.error(str(e), icon=":material/error:")
        avance_ingesta()

paginas.run()
