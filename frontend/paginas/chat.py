"""Chat: preguntas en lenguaje natural sobre precios y pronósticos."""

import streamlit as st

import cliente

EJEMPLOS = [
    "¿Me conviene comprar frijol negro ahora o esperar?",
    "¿Qué productos van a subir más en los próximos meses?",
    "¿Cuánto cuestan 5 quintales de arroz según el pronóstico?",
    "¿El precio del tomate viene subiendo o bajando?",
    "¿Qué pasaría con la papa si hay bloqueos como en 2023?",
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

st.title("Pregúntale a PrecioAlerta")
st.caption("Responde con los precios del MAGA y el pronóstico; no inventa cifras. "
           "Los precios son al mayorista en el mercado La Terminal.")

if "chat" not in st.session_state:
    st.session_state.chat = []


def mostrar(mensaje: dict) -> None:
    with st.chat_message("user" if mensaje["rol"] == "usuario" else "assistant"):
        st.markdown(mensaje["contenido"])
        if mensaje.get("cifras_no_verificadas"):
            st.warning("Revisa estas cifras, no se pudieron comprobar con los datos: "
                       + ", ".join(mensaje["cifras_no_verificadas"]), icon=":material/warning:")
        if mensaje.get("fuentes"):
            st.caption("Consultó: " + ", ".join(mensaje["fuentes"]))


for m in st.session_state.chat:
    mostrar(m)

pregunta = st.chat_input("Escribe tu pregunta, por ejemplo: ¿cuánto costará el tomate?")
if not st.session_state.chat and not pregunta:
    st.markdown("**Prueba con una de estas preguntas:**")
    for ejemplo in EJEMPLOS:
        if st.button(ejemplo, key=ejemplo):
            pregunta = ejemplo

if pregunta:
    nuevo = {"rol": "usuario", "contenido": pregunta}
    st.session_state.chat.append(nuevo)
    mostrar(nuevo)
    with st.chat_message("assistant"), st.spinner("Consultando los datos..."):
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

if st.session_state.chat and st.button("Nueva conversación", icon=":material/refresh:"):
    st.session_state.chat = []
    st.rerun()
