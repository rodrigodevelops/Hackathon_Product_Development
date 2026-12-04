"""Verifica que PrecioAlerta GT esté completo y funcionando.

Uso (desde la raíz del repositorio, con `docker compose up -d --build` ya corrido):
    python scripts/verificar.py              # servicios, direcciones y datos
    python scripts/verificar.py --dag        # además corre el DAG y espera a que termine
    python scripts/verificar.py -p prueba    # para un proyecto levantado con otro nombre (-p)

No necesita instalar nada: solo usa la biblioteca estándar de Python.
Termina con código 1 si algo falla.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
SERVICIOS = ["db", "mlflow", "airflow-apiserver", "airflow-scheduler", "airflow-dag-processor", "api", "frontend"]
INICIALIZACION = "airflow-init"
DAG = "actualizar_datos"
VALORES_DE_EJEMPLO = {"cambia-esta-clave", "cambia-este-secreto-por-uno-largo-y-aleatorio"}

fallas: list[str] = []


def ok(texto):
    print(f"  OK     {texto}")


def aviso(texto):
    print(f"  AVISO  {texto}")


def falla(texto):
    print(f"  FALLA  {texto}")
    fallas.append(texto)


# ---------- .env ----------

def leer_env(ruta: Path) -> dict[str, str]:
    valores = {}
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if linea and not linea.startswith("#") and "=" in linea:
            clave, valor = linea.split("=", 1)
            valores[clave.strip()] = valor.strip().strip('"').strip("'")
    return valores


def revisar_env(env: dict[str, str]) -> None:
    for clave in ["POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB", "AIRFLOW_SECRET"]:
        if not env.get(clave):
            falla(f".env: falta {clave} (cópiala de .env.example)")
    clave = env.get("POSTGRES_PASSWORD", "")
    if any(c in clave for c in "@:/#?%"):
        falla(".env: POSTGRES_PASSWORD tiene caracteres que rompen las URLs de conexión (@ : / # ? %)")
    for nombre in ["POSTGRES_PASSWORD", "AIRFLOW_SECRET"]:
        if env.get(nombre) in VALORES_DE_EJEMPLO:
            aviso(f".env: {nombre} sigue con el valor de ejemplo; cámbialo")
    if not env.get("OPENROUTER_API_KEY"):
        aviso(".env: OPENROUTER_API_KEY está vacía; la API no podrá usar el LLM")
    if not fallas:
        ok(".env completo")


# ---------- docker compose ----------

def compose(proyecto: str | None, *args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    comando = ["docker", "compose"] + (["-p", proyecto] if proyecto else []) + list(args)
    # Los contenedores responden en UTF-8; sin esto, Windows lo lee como cp1252 y rompe los acentos.
    return subprocess.run(comando, cwd=RAIZ, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


def leer_ps(salida: str) -> dict[str, dict]:
    """Interpreta `docker compose ps -a --format json`. Según la versión de Docker
    sale como una lista JSON o como un objeto JSON por línea."""
    salida = salida.strip()
    if not salida:
        return {}
    if salida.startswith("["):
        filas = json.loads(salida)
    else:
        filas = [json.loads(l) for l in salida.splitlines() if l.strip()]
    return {f["Service"]: {"estado": f.get("State", ""), "salud": f.get("Health", ""),
                           "codigo": f.get("ExitCode", 0)} for f in filas}


def esperar_servicios(proyecto: str | None, espera: int) -> bool:
    limite = time.time() + espera
    while True:
        r = compose(proyecto, "ps", "-a", "--format", "json")
        if r.returncode != 0:
            falla(f"docker compose no responde: {r.stderr.strip()[:200]}")
            return False
        estado = leer_ps(r.stdout)
        faltan = [s for s in SERVICIOS + [INICIALIZACION] if s not in estado]
        init = estado.get(INICIALIZACION, {})
        if init.get("estado") == "exited" and init.get("codigo") != 0:
            falla(f"{INICIALIZACION} terminó con error. Revisa: docker compose logs {INICIALIZACION}")
            return False
        caidos = [s for s in SERVICIOS if estado.get(s, {}).get("estado") == "exited"]
        listos = [s for s in SERVICIOS if estado.get(s, {}).get("salud") == "healthy"]
        if not faltan and not caidos and len(listos) == len(SERVICIOS) and init.get("estado") == "exited":
            ok(f"los {len(SERVICIOS)} servicios están healthy y {INICIALIZACION} terminó bien")
            return True
        if caidos or faltan or time.time() > limite:
            for s in SERVICIOS:
                e = estado.get(s)
                if e is None:
                    falla(f"{s}: no existe. ¿Corriste docker compose up -d --build?")
                elif e["salud"] != "healthy":
                    falla(f"{s}: {e['estado']} {e['salud']}. Revisa: docker compose logs {s}")
            return False
        print(f"  ...    esperando servicios ({len(listos)}/{len(SERVICIOS)} healthy)", end="\r")
        time.sleep(5)


# ---------- direcciones ----------

def pedir(url: str, metodo: str = "GET", datos: dict | None = None, timeout: int = 10):
    cuerpo = json.dumps(datos).encode() if datos is not None else None
    req = urllib.request.Request(url, data=cuerpo, method=metodo,
                                 headers={"Content-Type": "application/json"} if cuerpo else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            texto = r.read().decode()
            return r.status, (json.loads(texto) if texto.strip().startswith(("{", "[")) else texto)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:300]
    except (urllib.error.URLError, OSError) as e:
        return None, str(e)


def revisar_direcciones(env: dict[str, str]) -> None:
    p = lambda clave, defecto: env.get(clave) or defecto
    pruebas = [
        ("MLflow", f"http://localhost:{p('MLFLOW_PORT', '5000')}/health"),
        ("Airflow", f"http://localhost:{p('AIRFLOW_PORT', '8080')}/api/v2/version"),
        ("API", f"http://localhost:{p('API_PORT', '8000')}/health"),
        ("API (documentación)", f"http://localhost:{p('API_PORT', '8000')}/docs"),
        ("Interfaz", f"http://localhost:{p('FRONTEND_PORT', '8501')}/_stcore/health"),
    ]
    for nombre, url in pruebas:
        codigo, cuerpo = pedir(url)
        if codigo == 200:
            ok(f"{nombre} responde ({url})")
        else:
            falla(f"{nombre} no responde bien en {url}: {codigo} {str(cuerpo)[:150]}")


# ---------- datos ----------

def revisar_datos(proyecto: str | None) -> bool:
    r = compose(proyecto, "exec", "-T", "airflow-scheduler", "bash", "-c",
                "cd /opt/airflow/proyecto && python -m ingest.validar", timeout=180)
    for linea in r.stdout.strip().splitlines():
        if linea.strip():
            print(f"         {linea}")
    if r.returncode == 0:
        ok("datos validados")
        return True
    falla("los datos no pasan la validación. Si la base está vacía, corre: python scripts/verificar.py --dag")
    return False


def correr_dag(env: dict[str, str], espera: int) -> None:
    base = f"http://localhost:{env.get('AIRFLOW_PORT') or '8080'}/api/v2/dags/{DAG}"
    limite = time.time() + 120
    while pedir(base)[0] != 200:          # el procesador de DAGs tarda en leerlo la primera vez
        if time.time() > limite:
            falla(f"Airflow no encuentra el DAG {DAG}. Revisa: docker compose logs airflow-dag-processor")
            return
        time.sleep(5)
    codigo, run = pedir(f"{base}/dagRuns", "POST", {"logical_date": None})
    if codigo not in (200, 201):
        falla(f"no se pudo disparar el DAG: {codigo} {str(run)[:200]}")
        return
    run_id = run["dag_run_id"]
    print(f"  ...    DAG disparado ({run_id}); puede tardar varios minutos la primera vez")
    limite = time.time() + espera
    while True:
        _, run = pedir(f"{base}/dagRuns/{run_id}")
        estado = run.get("state") if isinstance(run, dict) else None
        _, tareas = pedir(f"{base}/dagRuns/{run_id}/taskInstances")
        lista = tareas.get("task_instances", []) if isinstance(tareas, dict) else []
        hechas = sum(t["state"] == "success" for t in lista)
        print(f"  ...    DAG {estado}: {hechas}/{len(lista)} tareas terminadas      ", end="\r")
        if estado in ("success", "failed") or time.time() > limite:
            print()
            orden = {t: i for i, t in enumerate(["cargar_precios_maga", "cargar_eventos", "cargar_clima",
                                                  "validar_datos", "exportar_datos", "entrenar_modelos"])}
            for t in sorted(lista, key=lambda t: orden.get(t["task_id"], 99)):
                (ok if t["state"] == "success" else falla)(f"tarea {t['task_id']}: {t['state']}")
            if estado != "success":
                falla(f"el DAG terminó en '{estado}'. Mira el log de la tarea fallida en Airflow")
            return
        time.sleep(10)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--proyecto", help="nombre del proyecto de docker compose, si usaste -p")
    ap.add_argument("--dag", action="store_true", help="correr el DAG completo y esperar a que termine")
    ap.add_argument("--espera", type=int, default=600, help="segundos máximos para que todo arranque")
    args = ap.parse_args(argv)

    print("1. Configuración")
    env_ruta = RAIZ / ".env"
    if not env_ruta.exists():
        falla("no existe .env. Corre: copy .env.example .env  (y cambia las claves)")
        sys.exit(1)
    env = leer_env(env_ruta)
    revisar_env(env)

    print("2. Servicios de Docker")
    if not esperar_servicios(args.proyecto, args.espera):
        sys.exit(f"\n{len(fallas)} falla(s). Corrige lo de arriba y vuelve a correr la verificación.")

    print("3. Direcciones")
    revisar_direcciones(env)

    if args.dag:
        print("4. DAG de Airflow")
        correr_dag(env, espera=1800)

    print(f"{5 if args.dag else 4}. Datos")
    revisar_datos(args.proyecto)

    if fallas:
        sys.exit(f"\n{len(fallas)} falla(s):\n  - " + "\n  - ".join(fallas))
    print("\nTodo funciona.")


if __name__ == "__main__":
    main()
