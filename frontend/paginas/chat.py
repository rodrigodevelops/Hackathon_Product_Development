"""Chat: preguntas en lenguaje natural sobre precios y pronósticos."""

from pathlib import Path

import streamlit as st

import cliente

AVATAR = str(Path(__file__).resolve().parent.parent / "static" / "icono.svg")
EJEMPLOS = [
    (":material/shopping_cart:", "¿Me conviene comprar frijol negro ahora o esperar?"),
    (":material/trending_up:", "¿Qué productos van a subir más en los próximos meses?"),
    (":material/calculate:", "¿Cuánto cuestan 5 quintales de arroz según el pronóstico?"),
    (":material/show_chart:", "¿El precio del tomate viene subiendo o bajando?"),
    (":material/thunderstorm:", "¿Qué pasaría con la papa si hay bloqueos como en 2023?"),
]
# Nombres para el usuario de las herramientas que usó el asistente.
FUENTES = {
    "listar_productos": "lista de productos",
    "consultar_historial": "precios reales del MAGA",
    "consultar_pronostico": "pronóstico",
    "consultar_alertas": "alertas de alza",
    "listar_escenarios": "eventos pasados",
    "simular_escenario": "simulador de escenarios",
    "calcular": "calculadora",
}

if "chat" not in st.session_state:
    st.session_state.chat = []


def mostrar(mensaje: dict) -> None:
    es_usuario = mensaje["rol"] == "usuario"
    with st.chat_message("user" if es_usuario else "assistant",
                         avatar=":material/person:" if es_usuario else AVATAR):
        st.markdown(mensaje["contenido"])
        if mensaje.get("cifras_no_verificadas"):
            st.warning("Revisa estas cifras, no se pudieron comprobar con los datos: "
                       + ", ".join(mensaje["cifras_no_verificadas"]), icon=":material/warning:")
        if mensaje.get("fuentes"):
            with st.container(horizontal=True, gap="small", vertical_alignment="center"):
                st.caption("Consultó:", width="content")
                for fuente in mensaje["fuentes"]:
                    st.badge(fuente, icon=":material/database:", color="gray")


# --- Encabezado ------------------------------------------------------------------------
titulo, accion = st.columns([4, 1], vertical_alignment="bottom")
titulo.title("Pregúntale")
if st.session_state.chat and accion.button("Nueva conversación", icon=":material/add_comment:",
                                           type="tertiary", width="stretch"):
    st.session_state.chat = []
    st.rerun()

for m in st.session_state.chat:
    mostrar(m)

pregunta = st.chat_input("Escribe tu pregunta, por ejemplo: ¿cuánto costará el tomate en octubre?")

# --- Bienvenida, mientras no haya conversación ---------------------------------------------
if not st.session_state.chat and not pregunta:
    with st.container(border=True):
        icono, texto = st.columns([1, 11], vertical_alignment="center")
        icono.image(AVATAR, width=56)
        texto.markdown("**Hola, soy el asistente de PrecioAlerta.** Pregúntame por el precio de un "
                       "alimento, si conviene comprar ahora o esperar, o qué pasaría si hay un evento "
                       "como los bloqueos de 2023.")
        with st.container(horizontal=True, gap="small"):
            st.badge("Usa los precios del MAGA", icon=":material/verified:", color="green")
            st.badge("Verifica cada cifra", icon=":material/fact_check:", color="green")
            st.badge("No inventa precios", icon=":material/block:", color="green")
            st.badge("Precios al mayorista · La Terminal", icon=":material/storefront:", color="gray")
    st.markdown("**Prueba con una de estas preguntas**")
    columnas = st.columns(2)
    for i, (icono_ejemplo, ejemplo) in enumerate(EJEMPLOS):
        if columnas[i % 2].button(ejemplo, key=ejemplo, icon=icono_ejemplo, width="stretch"):
            pregunta = ejemplo

if pregunta:
    nuevo = {"rol": "usuario", "contenido": pregunta}
    st.session_state.chat.append(nuevo)
    mostrar(nuevo)
    with st.chat_message("assistant", avatar=AVATAR), st.spinner("Consultando los datos..."):
        try:
            # Con las cifras que se marcaron en cada respuesta: las demás se aceptan
            # en los turnos siguientes; las marcadas, no.
            r = cliente.chat([{"rol": m["rol"], "contenido": m["contenido"],
                               "cifras_no_verificadas": m.get("cifras_no_verificadas") or []}
                              for m in st.session_state.chat])
            respuesta = {"rol": "asistente", "contenido": r["respuesta"],
                         "cifras_no_verificadas": r["cifras_no_verificadas"],
                         "fuentes": list(dict.fromkeys(FUENTES.get(h, h) for h in r["herramientas_usadas"]))}
        except cliente.ErrorAPI as e:
            st.session_state.chat.pop()   # la pregunta se puede volver a enviar
            st.error(str(e), icon=":material/error:")
            st.stop()
    st.session_state.chat.append(respuesta)
    st.rerun()
