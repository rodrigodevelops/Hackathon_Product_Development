"""Registro en MLflow: cada decisión del modelado queda como una corrida con su evidencia.

Experimentos:
    pronostico-modelos     comparación entre modelos en el periodo de prueba, la elección y el modelo final
    pronostico-variables   ablación: grupos de variables agregados uno a uno al mejor modelo (LightGBM)
    pronostico-ajuste      búsqueda de hiperparámetros del ganador, en el periodo de afinado

Qué guarda cada corrida de backtesting (registrar()):
    parámetros   modelo, familia, hiperparámetros (p_*), variables usadas, horizontes, periodos de
                 entrenamiento, prueba y validación, versión de los datos (manifiesto y DVC), semilla y commit
    métricas     globales (mape, mae, cobertura_80, ancho, sesgo, mejora_vs_ingenuo_pct), por horizonte
                 (mape_h1...) y por producto (producto/<id>/mape, .../mejora_vs_ingenuo_pct, .../cobertura_80)
    artefactos   backtesting/ (detalle, métricas, periodos, config, diagnósticos) y graficas/
    dataset      el dataset del modelo como entrada (pestaña "Datasets" de la interfaz), con su huella

La dirección del servidor sale de MLFLOW_TRACKING_URI (en tu máquina, del .env: http://localhost:5000; dentro
de Docker, http://mlflow:5000). Nunca se escribe en el código.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
EXPERIMENTOS = {
    "modelos": "pronostico-modelos",
    "variables": "pronostico-variables",
    "ajuste": "pronostico-ajuste",
}
METRICAS_GLOBALES = ["mape", "mae", "cobertura_80", "ancho_intervalo_pct", "sesgo_pct", "mape_ingenuo",
                     "mejora_vs_ingenuo_pct"]
METRICAS_POR_PRODUCTO = ["mape", "mejora_vs_ingenuo_pct", "cobertura_80"]

# El cliente reintenta varios minutos si el servidor no responde: mejor fallar pronto con un mensaje claro.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "30")


# ---------------------------------------------------------------------------
# Conexión
# ---------------------------------------------------------------------------

def configurar() -> str:
    """Lee MLFLOW_TRACKING_URI (del entorno o del .env de la raíz) y la fija en el cliente."""
    import mlflow

    try:
        from dotenv import load_dotenv
        load_dotenv(RAIZ / ".env", override=False)
    except ImportError:
        pass
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        raise RuntimeError("Falta MLFLOW_TRACKING_URI. Copia .env.example como .env (http://localhost:5000) "
                           "o defínela en el entorno.")
    mlflow.set_tracking_uri(uri)
    return uri


def hay_servidor() -> bool:
    """True si MLFLOW_TRACKING_URI está definida (en el entorno o en el .env)."""
    try:
        from dotenv import load_dotenv
        load_dotenv(RAIZ / ".env", override=False)
    except ImportError:
        pass
    return bool(os.environ.get("MLFLOW_TRACKING_URI"))


# ---------------------------------------------------------------------------
# Versiones: datos, DVC y código
# ---------------------------------------------------------------------------

def _md5_dvc(archivo: Path) -> str:
    """El md5 que DVC guardó para la carpeta (data/procesado.dvc): identifica la foto exacta de los datos."""
    if not archivo.exists():
        return ""
    import yaml

    outs = yaml.safe_load(archivo.read_text(encoding="utf-8")).get("outs") or [{}]
    return str(outs[0].get("md5", ""))


def versiones() -> dict[str, str]:
    """datos_version (data/procesado), dataset_version (data/modelo), los md5 de DVC y el commit."""
    from modelado import features

    v = {}
    try:
        from ingest.exportar import version_datos
        v["datos_version"] = version_datos()
    except (FileNotFoundError, KeyError, ImportError):
        manifiesto = features.DESTINO / "manifiesto.json"
        fuente = json.loads(manifiesto.read_text(encoding="utf-8"))["fuente_precios"] if manifiesto.exists() else ""
        v["datos_version"] = f"sin data/procesado: {fuente}"[:500]
    manifiesto = features.DESTINO / "manifiesto.json"
    v["dataset_version"] = json.loads(manifiesto.read_text(encoding="utf-8"))["version"] if manifiesto.exists() else ""
    v["dvc_procesado_md5"] = _md5_dvc(RAIZ / "data" / "procesado.dvc")
    v["dvc_modelo_md5"] = _md5_dvc(RAIZ / "data" / "modelo.dvc")
    v["git_commit"] = commit_git()
    return v


def commit_git() -> str:
    """El commit actual; termina en "+cambios" si hay archivos de modelado/ sin guardar en git."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=RAIZ, capture_output=True,
                             text=True, check=True).stdout.strip()
        sucio = subprocess.run(["git", "status", "--porcelain", "--", "modelado"], cwd=RAIZ,
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("+cambios" if sucio else "")
    except (OSError, subprocess.CalledProcessError):
        return ""


# ---------------------------------------------------------------------------
# Qué se registra
# ---------------------------------------------------------------------------

def familia(modelo: str) -> str:
    for f in ("ingenuo", "sarima", "prophet", "lightgbm"):
        if modelo.startswith(f):
            return f
    return "otro"


def _texto(v) -> str:
    if isinstance(v, (dict, list, tuple)):
        v = json.dumps(v, ensure_ascii=False, default=str)
    return str(v)[:500]


def parametros(res) -> dict[str, str]:
    """Modelo, hiperparámetros, variables, horizontes, periodos, semilla y versiones."""
    c, per = res.config, res.periodos
    p = {
        "modelo": res.modelo,
        "familia": familia(res.modelo),
        "referencia": c.get("referencia", ""),
        "variables": ",".join(c.get("variables", [])),
        "n_variables": len(c.get("variables", [])),
        "horizontes": ",".join(map(str, c.get("horizontes", []))),
        "semilla": c.get("semilla"),
        "nivel_intervalo": c.get("nivel_intervalo"),
        "ventana": c.get("ventana"),
        "n_productos": per["producto_id"].nunique(),
        "entrenamiento_desde": f"{per['inicio_serie'].min():%Y-%m}",
        "entrenamiento_inicial_hasta": f"{per['fin_entrenamiento_inicial'].max():%Y-%m}",
        "prueba_desde": f"{per['inicio_prueba'].min():%Y-%m}",
        "prueba_hasta": f"{per['fin_prueba'].max():%Y-%m}",
        "validacion_desde": f"{per['inicio_validacion'].min():%Y-%m}",
        "validacion_hasta": f"{per['fin_validacion'].max():%Y-%m}",
        "origenes": "/".join(c.get("origenes", [])),
        **versiones(),
    }
    for k, v in (c.get("parametros") or {}).items():
        p[f"p_{k}"] = v
    return {k: _texto(v) for k, v in p.items()}


def metricas(res) -> dict[str, float]:
    """Globales, por horizonte y por producto."""
    g, h, prod = res.resumen["global"].iloc[0], res.resumen["por_horizonte"], res.resumen["por_producto"]
    m = {k: float(g[k]) for k in METRICAS_GLOBALES}
    for hz, fila in h.iterrows():
        for k in ("mape", "mae", "cobertura_80", "mejora_vs_ingenuo_pct"):
            m[f"{k}_h{hz}"] = float(fila[k])
    for pid, fila in prod.iterrows():
        for k in METRICAS_POR_PRODUCTO:
            m[f"producto/{pid}/{k}"] = float(fila[k])
    if "minutos" in res.config:
        m["minutos"] = float(res.config["minutos"])
    return {k: v for k, v in m.items() if pd.notna(v)}


def _graficas(res, carpeta: Path) -> None:
    """MAPE por producto contra el ingenuo, y MAPE por horizonte."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prod = res.resumen["por_producto"].sort_values("mape")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(prod) + 1.2))
    y = range(len(prod))
    ax.barh([i + 0.2 for i in y], prod["mape_ingenuo"], height=0.4, color="#b8b8b8", label="ingenuo")
    ax.barh([i - 0.2 for i in y], prod["mape"], height=0.4, color="#2a6f97", label=res.modelo)
    ax.set_yticks(list(y), prod.index)
    ax.set_xlabel("MAPE en la prueba (%)")
    ax.set_title(f"{res.modelo}: MAPE por producto")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(carpeta / "mape_por_producto.png", dpi=110)
    plt.close(fig)

    h = res.resumen["por_horizonte"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(h.index, h["mape_ingenuo"], marker="o", color="#b8b8b8", label="ingenuo")
    ax.plot(h.index, h["mape"], marker="o", color="#2a6f97", label=res.modelo)
    ax.set_xticks(list(h.index), [f"{k} mes{'es' if k > 1 else ''}" for k in h.index])
    ax.set_ylabel("MAPE (%)")
    ax.set_title("MAPE por horizonte")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(carpeta / "mape_por_horizonte.png", dpi=110)
    plt.close(fig)


def registrar_en_activa(res, dataset: pd.DataFrame | None = None, etiquetas: dict | None = None) -> None:
    """Parámetros, métricas, etiquetas, dataset y artefactos de `res` en la corrida activa."""
    import mlflow

    from modelado import evaluacion as E

    mlflow.log_params(parametros(res))
    mlflow.log_metrics(metricas(res))
    mlflow.set_tags({"modelo": res.modelo, "familia": familia(res.modelo), **(etiquetas or {})})
    if dataset is not None:
        manifiesto = json.loads((E.features.DESTINO / "manifiesto.json").read_text(encoding="utf-8")) \
            if (E.features.DESTINO / "manifiesto.json").exists() else {}
        mlflow.log_input(mlflow.data.from_pandas(
            dataset, name=f"dataset_modelo-{manifiesto.get('version', 'sin-version')}",
            source="data/modelo/dataset_modelo.parquet"), context="backtesting")
    with tempfile.TemporaryDirectory() as tmp:
        carpeta = E.guardar_resultados(res, Path(tmp))
        mlflow.log_artifacts(str(carpeta), artifact_path="backtesting")
        graficas = Path(tmp) / "graficas"
        graficas.mkdir()
        _graficas(res, graficas)
        mlflow.log_artifacts(str(graficas), artifact_path="graficas")


def registrar(res, nombre_corrida: str, experimento: str = EXPERIMENTOS["modelos"],
              etiquetas: dict | None = None, dataset: pd.DataFrame | None = None) -> str:
    """Crea una corrida `nombre_corrida` en `experimento` con todo lo de `res`. Devuelve su run_id."""
    import mlflow

    configurar()
    mlflow.set_experiment(experimento)
    with mlflow.start_run(run_name=nombre_corrida) as run:
        registrar_en_activa(res, dataset, etiquetas)
    return run.info.run_id


def registrar_tabla(nombre_corrida: str, experimento: str, tablas: dict[str, pd.DataFrame],
                    parametros_extra: dict | None = None, metricas_extra: dict | None = None,
                    etiquetas: dict | None = None, textos: dict[str, str] | None = None) -> str:
    """Una corrida de resumen (una decisión): tablas como CSV, más parámetros, métricas y etiquetas."""
    import mlflow

    configurar()
    mlflow.set_experiment(experimento)
    with mlflow.start_run(run_name=nombre_corrida) as run:
        mlflow.log_params({k: _texto(v) for k, v in {**versiones(), **(parametros_extra or {})}.items()})
        if metricas_extra:
            mlflow.log_metrics({k: float(v) for k, v in metricas_extra.items() if pd.notna(v)})
        mlflow.set_tags({"tipo": "decisión", **(etiquetas or {})})
        with tempfile.TemporaryDirectory() as tmp:
            for nombre, tabla in tablas.items():
                tabla.round(4).to_csv(Path(tmp) / f"{nombre}.csv", lineterminator="\n")
            for nombre, texto in (textos or {}).items():
                (Path(tmp) / nombre).write_text(texto, encoding="utf-8")
            mlflow.log_artifacts(tmp, artifact_path="decision")
    return run.info.run_id


# ---------------------------------------------------------------------------
# Prueba de conexión
# ---------------------------------------------------------------------------

EXPERIMENTO_PRUEBA = "prueba-conexion"


def probar_conexion() -> dict:
    """Crea los tres experimentos (si faltan) y una corrida de prueba en "prueba-conexion" con un parámetro,
    una métrica y un artefacto. Devuelve la dirección, la corrida y dónde quedaron sus artefactos."""
    import mlflow
    from mlflow import MlflowClient

    uri = configurar()
    cliente = MlflowClient()
    for nombre in EXPERIMENTOS.values():
        if cliente.get_experiment_by_name(nombre) is None:
            cliente.create_experiment(nombre)
    mlflow.set_experiment(EXPERIMENTO_PRUEBA)
    with mlflow.start_run(run_name="prueba de conexión") as run:
        mlflow.log_params({"cliente_mlflow": mlflow.__version__, **versiones()})
        mlflow.log_metric("prueba", 1.0)
        mlflow.log_text("Si lees esto en la interfaz de MLflow, los artefactos se guardan y se sirven bien.\n",
                        "prueba.txt")
    leido = mlflow.artifacts.load_text(f"{run.info.artifact_uri}/prueba.txt")
    experimento = cliente.get_experiment_by_name(EXPERIMENTO_PRUEBA)
    return {"uri": uri, "run_id": run.info.run_id, "experiment_id": experimento.experiment_id,
            "artifact_uri": run.info.artifact_uri, "artefacto_leido": bool(leido),
            "enlace": f"{uri.rstrip('/')}/#/experiments/{experimento.experiment_id}/runs/{run.info.run_id}"}


if __name__ == "__main__":
    r = probar_conexion()
    print(f"Servidor:           {r['uri']}")
    print(f"Corrida de prueba:  {r['run_id']}")
    print(f"Artefactos en:      {r['artifact_uri']}  (leído de vuelta: {'sí' if r['artefacto_leido'] else 'no'})")
    print(f"Ábrela en:          {r['enlace']}")
