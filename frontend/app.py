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


TERMINADA = ("exitosa", "fallida")


def mostrar_ingesta(d: dict, aviso: str | None = None) -> None:
    for t in d["tareas"]:
        st.caption(f"{ICONOS[t['estado']]} {TAREAS.get(t['tarea'], t['tarea'])}")
    if aviso:
        st.caption(f":material/wifi_off: {aviso}")
    if d["estado"] == "exitosa":
        st.success("Datos actualizados.", icon=":material/check_circle:")
    elif d["estado"] == "fallida" and st.session_state.get("ingesta_cancelada") == d["ejecucion"]:
        st.warning("Actualización cancelada. Puedes lanzar otra.", icon=":material/stop_circle:")
    elif d["estado"] == "fallida":
        st.error("La actualización falló. Revisa el detalle en Airflow.", icon=":material/error:")
    else:
        st.caption("En curso..." if d["estado"] == "en_curso" else "En cola...")


@st.fragment(run_every=5)
def seguir_ingesta() -> None:
    """Consulta el avance cada 5 segundos mientras la ingesta corre. Al terminar
    recarga la app: deja de consultar y las páginas leen los datos nuevos."""
    try:
        d = cliente.estado_ingesta(st.session_state.ingesta)
    except cliente.ErrorAPI:
        # Un error pasajero (Airflow ocupado) no es una falla: se mantiene lo último que se supo.
        ultimo = st.session_state.get("ingesta_estado")
        if ultimo:
            mostrar_ingesta(ultimo, "Reintentando la conexión con Airflow...")
        else:
            st.caption(":material/wifi_off: Reintentando la conexión con Airflow...")
        return
    st.session_state.ingesta_estado = d
    if d["estado"] in TERMINADA:
        if d["estado"] == "exitosa":
            st.cache_data.clear()
        st.rerun()
    mostrar_ingesta(d)
    # Por si queda trabada (por ejemplo, esperando 30 minutos para reintentar con el MAGA).
    if st.button("Cancelar actualización", icon=":material/stop_circle:", width="stretch"):
        try:
            d = cliente.cancelar_ingesta(d["ejecucion"], st.session_state.get("clave_ingesta") or None)
            st.session_state.ingesta_estado = d
            st.session_state.ingesta_cancelada = d["ejecucion"]
        except cliente.ClaveRequerida:
            pedir_clave()
        except cliente.ErrorAPI as e:
            st.session_state.ingesta_aviso = ("error", str(e))
        st.rerun()


def pedir_clave() -> None:
    """La API exige INGEST_TOKEN: se muestra el campo de la clave en la siguiente vuelta."""
    texto = ("La clave no es correcta." if st.session_state.get("clave_ingesta")
             else "Esta instalación pide una clave para actualizar los datos.")
    st.session_state.pide_clave = True
    st.session_state.ingesta_aviso = ("warning", texto)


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
        if aviso := st.session_state.pop("ingesta_aviso", None):
            getattr(st, aviso[0])(aviso[1], icon=":material/key:" if aviso[0] == "warning"
                                  else ":material/error:")
        if st.session_state.get("pide_clave"):
            # Solo en la sesión del navegador; nunca se guarda en el .env del frontend.
            st.text_input("Clave para actualizar datos", type="password", key="clave_ingesta")
        if st.button("Buscar datos nuevos", icon=":material/download:", width="stretch"):
            try:
                ingesta = cliente.ingestar(st.session_state.get("clave_ingesta") or None)
                st.session_state.ingesta = ingesta["ejecucion"]
                st.session_state.ingesta_estado = ingesta
                if ingesta["ya_en_curso"]:
                    st.info("Ya había una actualización en curso; se muestra su avance.",
                            icon=":material/info:")
            except cliente.ClaveRequerida:
                pedir_clave()
                st.rerun()
            except cliente.ErrorAPI as e:
                st.error(str(e), icon=":material/error:")
        estado = st.session_state.get("ingesta_estado")
        if estado and estado["estado"] in TERMINADA:
            mostrar_ingesta(estado)          # ya terminó: no se vuelve a consultar
        elif st.session_state.get("ingesta"):
            seguir_ingesta()

paginas.run()
