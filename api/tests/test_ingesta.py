"""Pruebas de /ingest con un Airflow falso (sin red)."""

import pytest
import requests
from fastapi.testclient import TestClient

from api.airflow import ClienteAirflow
from api.main import app
from api.routers import ingesta

TAREAS = [  # en desorden a propósito: el cliente debe devolverlas en el orden del DAG
    {"task_id": "validar_datos", "downstream_task_ids": ["entrenar_modelos"]},
    {"task_id": "cargar_precios_maga", "downstream_task_ids": ["cargar_eventos"]},
    {"task_id": "entrenar_modelos", "downstream_task_ids": []},
    {"task_id": "cargar_eventos", "downstream_task_ids": ["validar_datos"]},
]


class Respuesta:
    def __init__(self, codigo: int, datos: dict | None = None):
        self.status_code, self._datos = codigo, datos or {}
        self.ok = codigo < 400

    def json(self):
        return self._datos


class AirflowFalso:
    """Imita las rutas de la API v2 de Airflow que usa el cliente."""

    def __init__(self, con_dag=True, caido=False, credenciales=None):
        self.con_dag, self.caido, self.credenciales = con_dag, caido, credenciales
        self.tokens_emitidos, self.token_valido = 0, None
        self.ejecuciones: dict[str, dict] = {}
        self.llamadas: list[tuple[str, str]] = []

    def _token(self):
        self.tokens_emitidos += 1
        self.token_valido = f"jwt-{self.tokens_emitidos}"
        return Respuesta(201, {"access_token": self.token_valido})

    def get(self, url, **kw):
        return self.request("GET", url, **kw)

    def post(self, url, **kw):
        return self.request("POST", url, **kw)

    def request(self, metodo, url, headers=None, json=None, params=None, timeout=None):
        if self.caido:
            raise requests.ConnectionError("sin conexión")
        ruta = url.split("8080", 1)[1]
        self.llamadas.append((metodo, ruta))
        if ruta == "/auth/token":
            if metodo == "GET":
                return self._token() if self.credenciales is None else Respuesta(403)
            ok = self.credenciales == (json["username"], json["password"])
            return self._token() if ok else Respuesta(401)
        if (headers or {}).get("Authorization") != f"Bearer {self.token_valido}":
            return Respuesta(401)
        if not self.con_dag:
            return Respuesta(404)
        base = "/api/v2/dags/actualizar_datos"
        if ruta == f"{base}/tasks":
            return Respuesta(200, {"tasks": TAREAS})
        if ruta == f"{base}/dagRuns" and metodo == "GET":
            activas = [e for e in self.ejecuciones.values() if e["state"] in params["state"]]
            return Respuesta(200, {"dag_runs": activas[:1]})
        if ruta == f"{base}/dagRuns" and metodo == "POST":
            e = {"dag_run_id": json["dag_run_id"], "state": "queued", "start_date": None, "end_date": None}
            self.ejecuciones[e["dag_run_id"]] = e
            return Respuesta(200, e)
        for run_id, e in self.ejecuciones.items():
            if ruta == f"{base}/dagRuns/{run_id}" and metodo == "PATCH":
                e["state"] = json["state"]
                return Respuesta(200, e)
            if ruta == f"{base}/dagRuns/{run_id}":
                return Respuesta(200, e)
            if ruta == f"{base}/dagRuns/{run_id}/taskInstances":
                estados = {"cargar_precios_maga": "success", "cargar_eventos": "running"}
                return Respuesta(200, {"task_instances": [
                    {"task_id": t["task_id"], "state": estados.get(t["task_id"])} for t in TAREAS]})
        return Respuesta(404)


@pytest.fixture
def con_airflow(monkeypatch):
    # Sin clave por defecto, aunque el .env de quien corre las pruebas tenga INGEST_TOKEN.
    monkeypatch.delenv("INGEST_TOKEN", raising=False)

    def _crear(falso: AirflowFalso, **kw):
        cliente = ClienteAirflow(url="http://airflow:8080", usuario=kw.get("usuario", ""),
                                 clave=kw.get("clave", ""), sesion=falso)
        app.dependency_overrides[ingesta.airflow] = lambda: cliente
        return TestClient(app)
    yield _crear
    app.dependency_overrides.clear()


def test_ingest_dispara_y_consulta(con_airflow):
    falso = AirflowFalso()
    c = con_airflow(falso)
    r = c.post("/ingest")
    assert r.status_code == 202
    d = r.json()
    assert d["dag"] == "actualizar_datos" and d["estado"] == "en_cola" and not d["ya_en_curso"]
    assert d["ejecucion"].startswith("api__")
    assert [t["tarea"] for t in d["tareas"]] == ["cargar_precios_maga", "cargar_eventos",
                                                 "validar_datos", "entrenar_modelos"]
    assert [t["estado"] for t in d["tareas"]] == ["exitosa", "en_curso", "pendiente", "pendiente"]
    # Sin usuario: token del modo sin inicio de sesión (GET /auth/token).
    assert ("GET", "/auth/token") in falso.llamadas

    falso.ejecuciones[d["ejecucion"]]["state"] = "running"
    r = c.get(f"/ingest/{d['ejecucion']}")
    assert r.status_code == 200 and r.json()["estado"] == "en_curso"
    # El orden de las tareas se pidió una sola vez: las consultas del avance no lo repiten.
    assert falso.llamadas.count(("GET", "/api/v2/dags/actualizar_datos/tasks")) == 1


def test_ingest_no_lanza_otra_si_hay_una_activa(con_airflow):
    falso = AirflowFalso()
    c = con_airflow(falso)
    primera = c.post("/ingest").json()["ejecucion"]
    r = c.post("/ingest")
    assert r.status_code == 200
    assert r.json()["ya_en_curso"] and r.json()["ejecucion"] == primera
    assert len(falso.ejecuciones) == 1


def test_ingest_con_usuario_y_token_vencido(con_airflow):
    falso = AirflowFalso(credenciales=("admin", "clave"))
    c = con_airflow(falso, usuario="admin", clave="clave")
    assert c.post("/ingest").status_code == 202
    assert ("POST", "/auth/token") in falso.llamadas
    falso.token_valido = "otro"           # el token venció: pide uno nuevo y reintenta
    ejecucion = next(iter(falso.ejecuciones))
    assert c.get(f"/ingest/{ejecucion}").status_code == 200
    assert falso.tokens_emitidos == 2


def test_ingest_errores(con_airflow):
    assert con_airflow(AirflowFalso(caido=True)).post("/ingest").status_code == 503
    r = con_airflow(AirflowFalso(con_dag=False)).post("/ingest")
    assert r.status_code == 503 and "actualizar_datos" in r.json()["detail"]
    r = con_airflow(AirflowFalso(credenciales=("admin", "clave")), usuario="admin", clave="mal").post("/ingest")
    assert r.status_code == 503 and "autenticación" in r.json()["detail"]
    c = con_airflow(AirflowFalso())
    assert c.get("/ingest/no-existe").status_code == 404
    assert c.get("/ingest/..%2F..%2Fvariables").status_code in (404, 422)   # no se cuela otra ruta


def test_cancelar_ingesta(con_airflow):
    falso = AirflowFalso()
    c = con_airflow(falso)
    ejecucion = c.post("/ingest").json()["ejecucion"]
    r = c.post(f"/ingest/{ejecucion}/cancel")
    assert r.status_code == 200 and r.json()["estado"] == "fallida"
    assert ("PATCH", f"/api/v2/dags/actualizar_datos/dagRuns/{ejecucion}") in falso.llamadas
    # Ya terminó: no se toca (no se cambia un éxito por una falla).
    assert c.post(f"/ingest/{ejecucion}/cancel").status_code == 409
    assert c.post("/ingest/no-existe/cancel").status_code == 404
    # Después de cancelar se puede lanzar otra.
    assert c.post("/ingest").status_code == 202


def test_clave_ingest_token(con_airflow, monkeypatch):
    c = con_airflow(AirflowFalso())
    monkeypatch.setenv("INGEST_TOKEN", "clave-larga-de-prueba")
    r = c.post("/ingest")
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    assert c.post("/ingest", headers={"Authorization": "Bearer otra"}).status_code == 401
    r = c.post("/ingest", headers={"Authorization": "Bearer clave-larga-de-prueba"})
    assert r.status_code == 202
    ejecucion = r.json()["ejecucion"]
    # Consultar el avance no pide clave; cancelar sí.
    assert c.get(f"/ingest/{ejecucion}").status_code == 200
    assert c.post(f"/ingest/{ejecucion}/cancel").status_code == 401
    assert c.post(f"/ingest/{ejecucion}/cancel",
                  headers={"Authorization": "Bearer clave-larga-de-prueba"}).status_code == 200


def test_sin_clave_configurada_no_pide_clave(con_airflow):
    assert con_airflow(AirflowFalso()).post("/ingest").status_code == 202
