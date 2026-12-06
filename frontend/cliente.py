"""Llamadas a la API. La interfaz solo habla con la API (variable API_URL),
nunca directo con Postgres ni con MLflow."""

from __future__ import annotations

import os
from urllib.parse import quote

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
# Los datos del MAGA cambian una vez al mes: 5 minutos de caché bastan y
# evitan repetir consultas en cada clic.
CACHE_S = 300


class ErrorAPI(Exception):
    """La API no respondió o respondió con error. El mensaje es para el usuario."""


class ClaveRequerida(ErrorAPI):
    """La API pide la clave para actualizar datos (INGEST_TOKEN) y falta o no es correcta."""


def _get(ruta: str, **params) -> dict | list:
    try:
        r = requests.get(f"{API_URL}{ruta}", params=params or None, timeout=30)
    except requests.RequestException as e:
        raise ErrorAPI(f"No se pudo conectar con la API ({type(e).__name__}).") from e
    if r.status_code in (404, 503):
        raise ErrorAPI(r.json().get("detail", "El servicio no está disponible."))
    if not r.ok:
        raise ErrorAPI(f"La API respondió con error {r.status_code}.")
    return r.json()


def salud() -> tuple[bool, dict]:
    """(True si la API está lista, detalle por servicio). Sin caché: es el estado actual."""
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        return r.ok, r.json()
    except (requests.RequestException, ValueError):
        return False, {}


@st.cache_data(ttl=CACHE_S, show_spinner=False)
def productos() -> list[dict]:
    return _get("/products")


@st.cache_data(ttl=CACHE_S, show_spinner=False)
def precios(producto: str, desde: str | None = None) -> dict:
    return _get(f"/prices/{producto}", **({"desde": desde} if desde else {}))


@st.cache_data(ttl=CACHE_S, show_spinner=False)
def pronostico(producto: str, meses: int) -> dict:
    return _get(f"/forecast/{producto}", meses=meses)


@st.cache_data(ttl=CACHE_S, show_spinner=False)
def alertas(umbral: float, meses: int) -> dict:
    return _get("/alerts", umbral=umbral, meses=meses)


def _post(ruta: str, cuerpo: dict, timeout: int = 90, clave: str | None = None) -> dict:
    cabeceras = {"Authorization": f"Bearer {clave}"} if clave else None
    try:
        r = requests.post(f"{API_URL}{ruta}", json=cuerpo, timeout=timeout, headers=cabeceras)
    except requests.RequestException as e:
        raise ErrorAPI(f"No se pudo conectar con la API ({type(e).__name__}).") from e
    if r.status_code == 401:
        raise ClaveRequerida(r.json().get("detail", "Falta la clave."))
    if r.status_code in (404, 409, 503):
        raise ErrorAPI(r.json().get("detail", "El servicio no está disponible."))
    if not r.ok:
        raise ErrorAPI(f"La API respondió con error {r.status_code}.")
    return r.json()


@st.cache_data(ttl=CACHE_S, show_spinner=False)
def explicar(producto: str, meses: int) -> dict:
    """Explicación del pronóstico con el LLM (o con plantilla si no hay LLM)."""
    return _post("/explain", {"producto": producto, "meses": meses})


def chat(mensajes: list[dict]) -> dict:
    """Sin caché: cada pregunta es nueva. mensajes: [{'rol', 'contenido', 'cifras_no_verificadas'}, ...]."""
    return _post("/chat", {"mensajes": mensajes[-20:]}, timeout=120)


@st.cache_data(ttl=CACHE_S, show_spinner=False)
def escenarios() -> list[dict]:
    return _get("/scenarios")


def _parametros(escenario: str | None, ajuste: float | None, duracion: int, desde: int) -> dict:
    if not escenario:
        return {}
    return {"escenario": escenario, "desde": desde,
            **({"ajuste": ajuste, "duracion": duracion} if escenario == "personalizado" else {})}


@st.cache_data(ttl=CACHE_S, show_spinner=False)
def simular(escenario: str, ajuste: float | None = None, duracion: int = 2, desde: int = 1) -> dict:
    """Pronóstico de todos los productos con el escenario, junto al normal (6 meses)."""
    return _post("/scenario", {"meses": 6, **_parametros(escenario, ajuste, duracion, desde)})


@st.cache_data(ttl=CACHE_S, show_spinner=False)
def costo_menu(items: tuple[tuple[str, float], ...], meses: int, escenario: str | None = None,
               ajuste: float | None = None, duracion: int = 2, desde: int = 1) -> dict:
    """items: ((producto, cantidad), ...) — tupla para que sirva de clave de caché."""
    return _post("/menu", {"items": [{"producto": p, "cantidad": q} for p, q in items],
                           "meses": meses, **_parametros(escenario, ajuste, duracion, desde)})


def ingestar(clave: str | None = None) -> dict:
    """Dispara la ingesta en Airflow. Sin caché: cada clic es una petición nueva."""
    return _post("/ingest", {}, timeout=60, clave=clave)


def cancelar_ingesta(ejecucion: str, clave: str | None = None) -> dict:
    return _post(f"/ingest/{quote(ejecucion, safe='')}/cancel", {}, timeout=60, clave=clave)


def estado_ingesta(ejecucion: str) -> dict:
    return _get(f"/ingest/{quote(ejecucion, safe='')}")
