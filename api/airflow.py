"""Cliente de la API REST de Airflow 3 (v2) para disparar la ingesta.

Autenticación con token (JWT): la API lo pide a Airflow en /auth/token y lo manda
como `Authorization: Bearer`. Si vence (401), pide otro una vez.
- Con AIRFLOW_USERNAME y AIRFLOW_PASSWORD: POST /auth/token con esas credenciales.
- Sin ellas: GET /auth/token, que Airflow solo acepta en el modo sin inicio de
  sesión del docker-compose.yml (AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_ALL_ADMINS).
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from urllib.parse import quote

import requests
from contracts.esquemas import Ingesta, TareaIngesta

DAG = "actualizar_datos"
TIMEOUT_S = 20   # Airflow tarda más en responder mientras corre las tareas
CACHE_TAREAS_S = 600   # el orden de las tareas del DAG casi nunca cambia

_ESTADO_EJECUCION = {"queued": "en_cola", "running": "en_curso", "success": "exitosa", "failed": "fallida"}
_ESTADO_TAREA = {"running": "en_curso", "success": "exitosa", "failed": "fallida",
                 "upstream_failed": "fallida", "skipped": "omitida", "up_for_retry": "reintentando",
                 "up_for_reschedule": "reintentando"}   # el resto (None, scheduled, queued...) = pendiente


class AirflowNoDisponible(Exception):
    """Airflow no responde, rechaza el token o no tiene el DAG. El mensaje es para el usuario."""


class EjecucionNoEncontrada(Exception):
    """No existe esa ejecución del DAG."""


class EjecucionTerminada(Exception):
    """La ejecución ya terminó: no hay nada que cancelar."""


class ClienteAirflow:
    def __init__(self, url: str | None = None, usuario: str | None = None, clave: str | None = None,
                 sesion: requests.Session | None = None) -> None:
        self.url = (url or os.getenv("AIRFLOW_URL") or "http://localhost:8080").rstrip("/")
        self.usuario = usuario if usuario is not None else os.getenv("AIRFLOW_USERNAME") or None
        self.clave = clave if clave is not None else os.getenv("AIRFLOW_PASSWORD") or None
        self.sesion = sesion or requests.Session()
        self._token: str | None = None
        self._orden: tuple[float, list[str]] | None = None

    # --- autenticación y llamadas ---------------------------------------------

    def _pedir_token(self) -> str:
        try:
            if self.usuario:
                r = self.sesion.post(f"{self.url}/auth/token", timeout=TIMEOUT_S,
                                     json={"username": self.usuario, "password": self.clave or ""})
            else:
                r = self.sesion.get(f"{self.url}/auth/token", timeout=TIMEOUT_S)
        except requests.RequestException as e:
            raise AirflowNoDisponible(f"No se pudo conectar con Airflow ({type(e).__name__}).") from e
        if r.status_code in (401, 403):
            raise AirflowNoDisponible("Airflow rechazó la autenticación: revisa AIRFLOW_USERNAME y "
                                      "AIRFLOW_PASSWORD.")
        if not r.ok:
            raise AirflowNoDisponible(f"Airflow no entregó el token (error {r.status_code}).")
        return r.json()["access_token"]

    def _llamar(self, metodo: str, ruta: str, **kwargs) -> requests.Response:
        for intento in range(2):
            if self._token is None:
                self._token = self._pedir_token()
            try:
                r = self.sesion.request(metodo, f"{self.url}/api/v2{ruta}", timeout=TIMEOUT_S,
                                        headers={"Authorization": f"Bearer {self._token}"}, **kwargs)
            except requests.RequestException as e:
                raise AirflowNoDisponible(f"No se pudo conectar con Airflow ({type(e).__name__}).") from e
            if r.status_code != 401 or intento == 1:
                break
            self._token = None   # venció: se pide otro y se reintenta una vez
        if r.status_code in (401, 403):
            raise AirflowNoDisponible("Airflow rechazó el token de la API.")
        return r

    def _json(self, r: requests.Response, que: str) -> dict:
        if not r.ok:
            raise AirflowNoDisponible(f"Airflow respondió con error {r.status_code} al {que}.")
        return r.json()

    # --- ingesta -----------------------------------------------------------------

    def _orden_tareas(self) -> list[str]:
        """Tareas en el orden del DAG (de la primera a la última). Se guarda 10 minutos:
        así cada consulta del avance hace dos llamadas a Airflow y no tres."""
        if self._orden and time.monotonic() - self._orden[0] < CACHE_TAREAS_S:
            return self._orden[1]
        r = self._llamar("GET", f"/dags/{DAG}/tasks")
        if r.status_code == 404:
            raise AirflowNoDisponible(f"Airflow no tiene el DAG '{DAG}'.")
        tareas = {t["task_id"]: t.get("downstream_task_ids", []) for t in self._json(r, "leer las tareas")["tasks"]}
        con_padre = {h for hijos in tareas.values() for h in hijos}
        orden, pendientes = [], sorted(t for t in tareas if t not in con_padre)
        while pendientes:
            t = pendientes.pop(0)
            if t not in orden:
                orden.append(t)
                pendientes.extend(sorted(tareas[t]))
        self._orden = (time.monotonic(), orden)
        return orden

    def _a_ingesta(self, ejecucion: dict, ya_en_curso: bool = False) -> Ingesta:
        run_id = ejecucion["dag_run_id"]
        r = self._llamar("GET", f"/dags/{DAG}/dagRuns/{quote(run_id, safe='')}/taskInstances")
        estados = {t["task_id"]: t.get("state") for t in self._json(r, "leer las tareas")["task_instances"]}
        orden = self._orden_tareas()
        return Ingesta(
            dag=DAG, ejecucion=run_id, estado=_ESTADO_EJECUCION.get(ejecucion["state"], "en_curso"),
            inicio=ejecucion.get("start_date"), fin=ejecucion.get("end_date"), ya_en_curso=ya_en_curso,
            tareas=[TareaIngesta(tarea=t, estado=_ESTADO_TAREA.get(estados.get(t), "pendiente"))
                    for t in orden + sorted(set(estados) - set(orden))])

    def disparar(self) -> Ingesta:
        """Lanza el DAG. Si ya hay una ejecución en cola o en curso, devuelve esa y no lanza otra."""
        r = self._llamar("GET", f"/dags/{DAG}/dagRuns",
                         params={"state": ["queued", "running"], "order_by": "-start_date", "limit": 1})
        if r.status_code == 404:
            raise AirflowNoDisponible(f"Airflow no tiene el DAG '{DAG}'.")
        activas = self._json(r, "buscar ejecuciones activas")["dag_runs"]
        if activas:
            return self._a_ingesta(activas[0], ya_en_curso=True)
        run_id = f"api__{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
        r = self._llamar("POST", f"/dags/{DAG}/dagRuns", json={
            "dag_run_id": run_id, "logical_date": None, "conf": {},
            "note": "Disparado desde la API de PrecioAlerta GT (POST /ingest)"})
        return self._a_ingesta(self._json(r, "lanzar la ingesta"))

    def _ejecucion(self, run_id: str) -> dict:
        r = self._llamar("GET", f"/dags/{DAG}/dagRuns/{quote(run_id, safe='')}")
        if r.status_code == 404:
            raise EjecucionNoEncontrada(f"No existe la ejecución '{run_id}' de la ingesta")
        return self._json(r, "leer la ejecución")

    def estado(self, run_id: str) -> Ingesta:
        return self._a_ingesta(self._ejecucion(run_id))

    def cancelar(self, run_id: str) -> Ingesta:
        """Marca como fallida una ejecución en cola o en curso: Airflow detiene sus tareas
        y se puede lanzar otra. Una ejecución terminada no se toca (no se cambia un
        éxito por una falla)."""
        if self._ejecucion(run_id)["state"] not in ("queued", "running"):
            raise EjecucionTerminada(f"La ejecución '{run_id}' ya terminó")
        r = self._llamar("PATCH", f"/dags/{DAG}/dagRuns/{quote(run_id, safe='')}",
                         json={"state": "failed", "note": "Cancelada desde la API de PrecioAlerta GT"})
        return self._a_ingesta(self._json(r, "cancelar la ingesta"))
