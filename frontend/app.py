"""Interfaz de PrecioAlerta GT.

ESQUELETO DE INFRAESTRUCTURA: la persona 3 reemplaza este archivo con la interfaz real.
Regla de arquitectura: la interfaz SOLO habla con la API (variable API_URL).
Nunca se conecta directo a Postgres ni a MLflow.

Correr en tu máquina, desde la raíz del repositorio (con la API corriendo):
    streamlit run frontend/app.py
"""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="PrecioAlerta GT", layout="wide")
st.title("PrecioAlerta GT")
st.caption("Pronóstico de precios de alimentos básicos en Guatemala")

try:
    r = requests.get(f"{API_URL}/health", timeout=5)
    estado = r.json()
    if r.ok:
        st.success(f"Conectado a la API en {API_URL}")
    else:
        st.error(f"La API responde, pero algo falla: {estado}")
except requests.RequestException as e:
    st.error(f"No se pudo conectar a la API en {API_URL}: {type(e).__name__}")

st.info("Esqueleto de infraestructura: aquí va la interfaz real (persona 3).")
