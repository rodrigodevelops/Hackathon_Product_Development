"""Genera ejemplos reales de respuesta de /alerts, /scenario y /explain en contracts/ejemplos/.

Usa los endpoints de verdad (FastAPI TestClient) con el modelo champion de MLflow. En lugar de Postgres,
lee los precios del dataset del modelo (data/modelo/dataset_modelo.parquet) y el catálogo y los eventos de
ingest/*.yml, así no hace falta cargar la base. /explain usa la plantilla (sin LLM): el campo `contexto` es lo
que recibe el LLM.

Uso (desde la raíz del repositorio, con MLflow corriendo y las dependencias de la API instaladas):
    python scripts/ejemplos_api.py
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(RAIZ / ".env")
os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5000")
os.environ["MODELO_REVISAR_CADA_S"] = "0"

from fastapi.testclient import TestClient  # noqa: E402

from api import servicios  # noqa: E402
from api.db import Evento, InfoProducto  # noqa: E402
from api.llm import asistente  # noqa: E402
from api.main import app  # noqa: E402
from api.modelo import Pronosticador  # noqa: E402

DESTINO = RAIZ / "contracts" / "ejemplos"


class RepoDataset:
    """Lo mismo que api.db.Repositorio, pero con el dataset del modelo y los .yml de ingest/."""

    def __init__(self) -> None:
        d = pd.read_parquet(RAIZ / "data" / "modelo" / "dataset_modelo.parquet")
        self.precios = d[~d["imputado"]].dropna(subset=["precio"])
        self.catalogo = {p["id"]: p for p in yaml.safe_load(
            (RAIZ / "ingest" / "productos.yml").read_text(encoding="utf-8"))["productos"]}
        self.ev = yaml.safe_load((RAIZ / "ingest" / "eventos.yml").read_text(encoding="utf-8"))["eventos"]

    def producto(self, producto_id: str) -> InfoProducto | None:
        p = self.catalogo.get(producto_id)
        g = self.precios[self.precios["producto_id"] == producto_id]
        if p is None or g.empty:
            return None
        return InfoProducto(id=producto_id, nombre=p["producto"], grupo=p["grupo"], mercado=p["mercado"],
                            unidad=p["medida"], activo=True, ultimo_dato=g["fecha"].max().date(),
                            meses_con_dato=len(g))

    def productos_activos(self) -> list[InfoProducto]:
        return [i for i in (self.producto(p) for p in self.catalogo) if i is not None]

    def historial(self, producto_id: str, desde: date | None = None) -> list[tuple[date, float]]:
        g = self.precios[self.precios["producto_id"] == producto_id]
        return [(f.date(), float(p)) for f, p in zip(g["fecha"], g["precio"]) if desde is None or f.date() >= desde]

    def eventos(self) -> list[Evento]:
        def f(v):
            return v if isinstance(v, date) else date.fromisoformat(str(v))
        return [Evento(id=e["id"], nombre=e["nombre"], tipo=e["tipo"], descripcion=e.get("descripcion"),
                       inicio=f(e["inicio"]), fin=f(e["fin"])) for e in self.ev]


def main() -> None:
    repo, modelo = RepoDataset(), Pronosticador()
    app.dependency_overrides[servicios.repositorio] = lambda: repo
    app.dependency_overrides[servicios.pronosticador] = lambda: modelo
    app.dependency_overrides[asistente.llm] = lambda: None
    c = TestClient(app)
    ejemplos = {
        "alerts.json": c.get("/alerts"),
        "alerts_umbral_5.json": c.get("/alerts", params={"umbral": 0.05}),
        "scenario_bloqueos.json": c.post("/scenario", json={"escenario": "bloqueos-2023",
                                                            "productos": ["papa", "tomate"], "meses": 3}),
        "scenarios.json": c.get("/scenarios"),
        "explain_tomate.json": c.post("/explain", json={"producto": "tomate", "meses": 3}),
        "explain_arroz.json": c.post("/explain", json={"producto": "arroz", "meses": 3}),
    }
    DESTINO.mkdir(parents=True, exist_ok=True)
    for nombre, r in ejemplos.items():
        assert r.status_code == 200, (nombre, r.status_code, r.text)
        (DESTINO / nombre).write_text(json.dumps(r.json(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{nombre:<26} → contracts/ejemplos/{nombre}")


if __name__ == "__main__":
    main()
