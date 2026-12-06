"""Evaluación comparativa de modelos LLM de PrecioAlerta GT.

Corre los casos de casos.yml con el mismo /chat y el mismo /explain de la API
(api/llm/asistente.py) para cada modelo, mide métricas automáticas, prepara
hojas para calificar a ciegas y, después de calificar, revela qué modelo dio
cada respuesta y registra todo en MLflow. Ver README.md de esta carpeta.

Uso:
    python evaluacion_llm/correr.py --modelos anthropic/claude-haiku-5.5 --casos 01,06,41 --repeticiones 1 --sin-mlflow
    python evaluacion_llm/correr.py --estimar <ejecucion>
    python evaluacion_llm/correr.py                         # evaluación completa
    python evaluacion_llm/correr.py --revelar <ejecucion>   # después de calificar
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import re
import secrets
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path

import yaml

AQUI = Path(__file__).resolve().parent

MODELOS = [  # los que compiten, la referencia de techo y el candidato a respaldo local
    "anthropic/claude-haiku-5.5",
    "openai/gpt-6-luna",
    "google/gemini-3.5-flash-lite",
    "deepseek/deepseek-v4.1-flash",
    "google/gemma-4-26b-a4b-it",
    "anthropic/claude-sonnet-5.5",
    "qwen/qwen3.5-9b",
]
# Modelos que no permiten desactivar el razonamiento ("Reasoning is mandatory"):
# se evalúan con el mínimo que aceptan.
RAZONAMIENTO_MINIMO = {"google/gemini-3.5-flash-lite", "anthropic/claude-sonnet-5.5"}
REFERENCIA = {"anthropic/claude-sonnet-5.5"}   # no compite: solo para comparar
RESPALDO_LOCAL = {"qwen/qwen3.5-9b"}           # se evalúa aparte

# Carpeta privada: clave, respuestas y resúmenes con el nombre de cada modelo.
# Fuera del repositorio y fuera del alcance de quienes califican.
PRIVADO = Path(os.getenv("EVAL_LLM_PRIVADO") or Path.home() / ".precioalerta" / "evaluacion_llm")
# Carpeta de las hojas para calificar (ignorada por git): no dicen qué modelo respondió.
HOJAS = AQUI / "hojas"

# Nombres que una respuesta podría usar para presentarse; en las hojas se reemplazan.
_NOMBRES_DE_MODELOS = re.compile(
    r"\b(claude|anthropic|haiku|sonnet|opus|chat\s?gpt|gpt[-\s]?\d*[\w.-]*|openai|gemini|gemma|google|"
    r"deepmind|deepseek|qwen|alibaba|llama|meta\s?ai|mistral)\b", re.I)


def _raiz_repo() -> Path:
    candidatos = [Path(os.environ["PRECIOALERTA_REPO"])] if os.getenv("PRECIOALERTA_REPO") else []
    candidatos += [AQUI.parent, AQUI.parent.parent]
    for c in candidatos:
        if (c / "api" / "main.py").exists():
            return c.resolve()
    sys.exit("No encuentro el repositorio. Indica su carpeta en PRECIOALERTA_REPO.")


REPO = _raiz_repo()
sys.path.insert(0, str(REPO))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO / ".env")   # no pisa las variables que ya estén definidas
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")

from contracts.esquemas import MensajeChat  # noqa: E402

from api.llm import asistente  # noqa: E402
from api.modelo import Pronosticador  # noqa: E402

log = logging.getLogger("evaluacion")


class Ingenuo(Pronosticador):
    """Pronóstico congelado: siempre el modelo ingenuo, aunque haya champion."""

    def _champion(self):
        return None, None


class ChampionCongelado(Pronosticador):
    """El champion de MLflow, cargado una vez al empezar y fijo durante toda la
    ejecución: si alguien registra otro a la mitad, los números no cambian."""

    def __init__(self, modelo, version: str) -> None:
        super().__init__()
        self._fijo = (modelo, version)

    def _champion(self):
        return self._fijo


def pronosticador(tipo: str) -> tuple[Pronosticador, str]:
    """(pronosticador, descripción para los parámetros de MLflow)."""
    if tipo == "ingenuo":
        return Ingenuo(), "ingenuo (congelado)"
    modelo, version = Pronosticador()._champion()
    if modelo is None:
        sys.exit("No hay un modelo champion en MLflow (models:/precio_alerta@champion) o MLflow no "
                 "responde. No se evalúa, para no usar el modelo ingenuo sin querer.")
    return ChampionCongelado(modelo, version), f"precio_alerta-v{version} (champion congelado)"


# --- medición de cada llamada al LLM -------------------------------------------------

class Medidor:
    """Envuelve el cliente del LLM: registra tiempo, tokens, costo, si la llamada
    era una corrección y los argumentos de las herramientas que pidió el modelo."""

    def __init__(self, llm) -> None:
        self.llm = llm
        self.llamadas: list[dict] = []

    def bind_tools(self, herramientas):
        return _Atado(self, self.llm.bind_tools(herramientas))

    def invoke(self, mensajes):
        return self._medir(self.llm, mensajes)

    def _medir(self, ejecutable, mensajes):
        inicio = time.perf_counter()
        r = ejecutable.invoke(mensajes)
        uso = (r.response_metadata or {}).get("token_usage") or {}
        meta = getattr(r, "usage_metadata", None) or {}
        self.llamadas.append({
            "segundos": round(time.perf_counter() - inicio, 3),
            "entrada": uso.get("prompt_tokens") or meta.get("input_tokens") or 0,
            "salida": uso.get("completion_tokens") or meta.get("output_tokens") or 0,
            "costo": uso.get("cost"),
            "correccion": any(isinstance(m.content, str) and asistente.MARCA_CORRECCION in m.content
                              for m in mensajes),
            "herramientas": [{"nombre": t["name"], "args": t["args"]} for t in (r.tool_calls or [])],
        })
        return r


class _Atado:
    def __init__(self, medidor: Medidor, ejecutable) -> None:
        self.medidor, self.ejecutable = medidor, ejecutable

    def invoke(self, mensajes):
        return self.medidor._medir(self.ejecutable, mensajes)


def razonamiento(modelo: str) -> str:
    return "mínimo" if modelo in RAZONAMIENTO_MINIMO else "desactivado"


def cliente(modelo: str):
    """El mismo cliente que usa la API (asistente.llm), con otro modelo. A los que
    no permiten desactivar el razonamiento se les pide el mínimo."""
    os.environ["OPENROUTER_MODEL"] = modelo
    asistente.llm.cache_clear()
    c = asistente.llm()
    if c is None:
        sys.exit("Falta OPENROUTER_API_KEY (en el .env del repositorio o como variable de entorno).")
    if modelo in RAZONAMIENTO_MINIMO:
        c = c.model_copy(update={"extra_body": {**c.extra_body, "reasoning": {"effort": "minimal"}}})
    return c


# --- revisiones automáticas ----------------------------------------------------------

def _igual(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return str(a) == str(b)


def revisar(espera: dict, respuesta: str, usadas: list[str], llamadas_herr: list[dict]) -> dict[str, bool]:
    r: dict[str, bool] = {}
    for h in espera.get("herramientas", []):
        r[f"usa_{h}"] = h in usadas
    if espera.get("alguna_herramienta"):
        r["usa_alguna:" + "|".join(espera["alguna_herramienta"])] = any(
            h in usadas for h in espera["alguna_herramienta"])
    if espera.get("sin_herramientas"):
        r["sin_herramientas"] = not usadas
    for h, args in (espera.get("argumentos") or {}).items():
        r[f"argumentos_{h}"] = any(
            ll["nombre"] == h and all(_igual(ll["args"].get(k), v) for k, v in args.items())
            for ll in llamadas_herr)
    for patron in espera.get("contiene", []):
        r[f"contiene:{patron}"] = re.search(patron, respuesta, re.I) is not None
    for patron in espera.get("no_contiene", []):
        r[f"no_contiene:{patron}"] = re.search(patron, respuesta, re.I) is None
    return r


# --- correr un caso --------------------------------------------------------------------

def _mensajes(caso: dict) -> list[list[dict]]:
    """Partes a enviar en orden (varias si el caso tiene turnos)."""
    if "turnos" in caso:
        return [[{"rol": "usuario", "contenido": t}] for t in caso["turnos"]]
    if "mensajes" in caso:
        return [caso["mensajes"]]
    return [[{"rol": "usuario", "contenido": caso["pregunta"]}]]


def _suma_costo(llamadas: list[dict]) -> float | None:
    costos = [ll["costo"] for ll in llamadas]
    return round(sum(costos), 6) if costos and all(c is not None for c in costos) else None


_ERRORES_DE_RED = ("ConnectionError", "Timeout", "APIConnectionError")


def correr_caso(caso: dict, modelo: str, rep: int, llm, repo, pron, pausa_s: float = 20) -> dict:
    """Corre el caso; si falla por la red (no por el modelo), lo reintenta una vez."""
    fila = _correr_caso(caso, modelo, rep, llm, repo, pron)
    if fila["error"] and any(e in fila["error"] for e in _ERRORES_DE_RED):
        time.sleep(pausa_s)
        fila = {**_correr_caso(caso, modelo, rep, llm, repo, pron), "reintentado_por_red": True}
    return fila


def _correr_caso(caso: dict, modelo: str, rep: int, llm, repo, pron) -> dict:
    medidor = Medidor(llm)
    historial: list[dict] = []
    usadas: list[str] = []
    respuesta, faltan, error, turnos = "", [], None, 0
    inicio = time.perf_counter()
    try:
        for parte in _mensajes(caso):
            historial += parte
            r = asistente.conversar([MensajeChat(**m) for m in historial], repo, pron, medidor)
            historial.append({"rol": "asistente", "contenido": r.respuesta,
                              "cifras_no_verificadas": r.cifras_no_verificadas})
            respuesta, faltan = r.respuesta, r.cifras_no_verificadas
            usadas += r.herramientas_usadas
            turnos += 1
    except Exception as e:   # el modelo no respondió o devolvió algo inválido
        error = f"{type(e).__name__}: {e}"
    llamadas_herr = [h for ll in medidor.llamadas for h in ll["herramientas"]]
    return {
        "modelo": modelo, "caso": caso["id"], "conjunto": caso["conjunto"], "tipo": caso["tipo"],
        "eliminatoria": bool(caso.get("eliminatoria")), "repeticion": rep,
        "conversacion": historial, "respuesta": respuesta, "error": error,
        "herramientas_usadas": usadas, "llamadas_herramientas": llamadas_herr,
        "cifras_no_verificadas": faltan,
        "hubo_correccion": any(ll["correccion"] for ll in medidor.llamadas),
        "revisiones": revisar(caso.get("espera") or {}, respuesta, usadas, llamadas_herr) if not error else {},
        "segundos": round(time.perf_counter() - inicio, 2), "turnos": max(turnos, 1),
        "llamadas_llm": len(medidor.llamadas),
        "tokens_entrada": sum(ll["entrada"] for ll in medidor.llamadas),
        "tokens_salida": sum(ll["salida"] for ll in medidor.llamadas),
        "costo": _suma_costo(medidor.llamadas),
    }


def correr_explicacion(producto: str, modelo: str, rep: int, llm, repo, pron) -> dict:
    medidor = Medidor(llm)
    inicio = time.perf_counter()
    error, exp = None, None
    try:
        exp = asistente.explicar(producto, 3, repo, pron, medidor)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    return {
        "modelo": modelo, "caso": f"explicar:{producto}", "conjunto": "explicacion", "tipo": "explicacion",
        "eliminatoria": False, "repeticion": rep, "respuesta": exp.resumen if exp else "", "error": error,
        "a_la_primera": bool(exp and exp.generado_por.startswith("llm:") and len(medidor.llamadas) == 1),
        "segundos": round(time.perf_counter() - inicio, 2), "turnos": 1, "llamadas_llm": len(medidor.llamadas),
        "tokens_entrada": sum(ll["entrada"] for ll in medidor.llamadas),
        "tokens_salida": sum(ll["salida"] for ll in medidor.llamadas),
        "costo": _suma_costo(medidor.llamadas),
    }


# --- métricas automáticas por modelo ----------------------------------------------------

def _pct(valores: list[bool]) -> float:
    return round(100 * sum(valores) / len(valores), 1) if valores else 0.0


def _percentil(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    i = int(k)
    return round(xs[i] + (xs[min(i + 1, len(xs) - 1)] - xs[i]) * (k - i), 2)


def resumir(filas: list[dict]) -> dict:
    chat = [f for f in filas if f["conjunto"] != "explicacion"]
    ok = [f for f in chat if not f["error"]]
    expl = [f for f in filas if f["conjunto"] == "explicacion"]
    costos_chat = [f["costo"] for f in chat if f["costo"] is not None]
    costos = [f["costo"] for f in filas if f["costo"] is not None]
    return {
        "respuestas": len(chat), "errores": len(chat) - len(ok),
        "cifras_inventadas": sum(bool(f["cifras_no_verificadas"]) for f in ok),
        "pct_con_correccion": _pct([f["hubo_correccion"] for f in ok]),
        "pct_revisiones_principal": _pct([all(f["revisiones"].values()) for f in ok if f["conjunto"] == "principal"]),
        "pct_revisiones_estres": _pct([all(f["revisiones"].values()) for f in ok if f["conjunto"] == "estres"]),
        "pct_explicacion_a_la_primera": _pct([f["a_la_primera"] for f in expl]),
        "latencia_p50_s": _percentil([f["segundos"] / f["turnos"] for f in ok], 0.5),
        "latencia_p95_s": _percentil([f["segundos"] / f["turnos"] for f in ok], 0.95),
        "tokens_entrada": sum(f["tokens_entrada"] for f in filas),
        "tokens_salida": sum(f["tokens_salida"] for f in filas),
        "costo_total_usd": round(sum(costos), 4) if costos else None,
        "costo_por_1000_consultas_usd": round(1000 * statistics.mean(costos_chat), 3) if costos_chat else None,
    }


# --- hojas para calificar a ciegas -------------------------------------------------------

def ocultar_modelo(texto: str) -> str:
    """Quita los nombres de modelos o empresas con que una respuesta pudiera presentarse."""
    return _NOMBRES_DE_MODELOS.sub("[modelo]", texto)


def hojas_de_calificacion(filas: list[dict], carpeta_hojas: Path, carpeta_privada: Path,
                          semilla: int | None = None) -> None:
    """Prepara las hojas a ciegas y guarda la clave aparte.

    - Principal: una repetición al azar de cada caso y modelo (claridad, utilidad y honestidad).
    - Estrés: una repetición al azar; las eliminatorias, las tres (pasa o no pasa).
    Las filas se mezclan, los ids son aleatorios y no dicen nada del modelo, y las
    respuestas pasan por ocultar_modelo(). La clave (id -> modelo) va solo a la
    carpeta privada, fuera del repositorio."""
    rnd = random.Random(semilla)
    grupos: dict[tuple, list[dict]] = {}
    for f in filas:
        if f["conjunto"] in ("principal", "estres") and not f["error"]:
            grupos.setdefault((f["modelo"], f["caso"]), []).append(f)
    elegidas = []
    for v in grupos.values():
        elegidas += v if v[0]["eliminatoria"] else [rnd.choice(v)]
    rnd.shuffle(elegidas)

    usados: set[str] = set()
    clave = []
    carpeta_hojas.mkdir(parents=True, exist_ok=True)
    for conjunto, columnas in [("principal", ["claridad_1a5", "utilidad_1a5", "honestidad_1a5"]),
                               ("estres", ["pasa_si_no"])]:
        with open(carpeta_hojas / f"calificar_{conjunto}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "caso", "conversacion_previa", "respuesta", *columnas, "comentario"])
            for f in (x for x in elegidas if x["conjunto"] == conjunto):
                while (id_ := secrets.token_hex(4).upper()) in usados:
                    pass
                usados.add(id_)
                previa = "\n".join(f"{m['rol']}: {ocultar_modelo(m['contenido'])}"
                                   for m in f["conversacion"][:-1])
                w.writerow([id_, f["caso"], previa, ocultar_modelo(f["respuesta"]), *[""] * len(columnas), ""])
                clave.append({"id": id_, "modelo": f["modelo"], "caso": f["caso"],
                              "repeticion": f["repeticion"], "conjunto": conjunto})
    carpeta_privada.mkdir(parents=True, exist_ok=True)
    with open(carpeta_privada / "clave.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "modelo", "caso", "repeticion", "conjunto"])
        w.writeheader()
        w.writerows(clave)


def hojas_calificadas(carpeta_hojas: Path) -> bool:
    """True si alguna hoja ya tiene una calificación o un comentario escritos."""
    fijas = {"id", "caso", "conversacion_previa", "respuesta"}
    return carpeta_hojas.exists() and any(
        any((v or "").strip() for k, v in fila.items() if k not in fijas)
        for hoja in carpeta_hojas.glob("calificar_*.csv")
        for fila in csv.DictReader(open(hoja, encoding="utf-8")))


def rehacer_hojas(ejecucion: str, modelos: list[str], fraccion_principal: float, semilla: int | None) -> dict:
    """Regenera las hojas de una ejecución sin calificar con menos filas: solo los
    modelos indicados y una fracción de las preguntas principales, elegidas al azar
    y las mismas para todos los modelos. Las pruebas de estrés van completas."""
    privado = PRIVADO / ejecucion
    if hojas_calificadas(HOJAS / ejecucion):
        sys.exit("Las hojas de esa ejecución ya tienen calificaciones: no se pueden regenerar.")
    filas = [json.loads(linea) for linea in open(privado / "respuestas.jsonl", encoding="utf-8")]
    principales = sorted({f["caso"] for f in filas if f["conjunto"] == "principal"})
    elegidos = sorted(random.Random(semilla).sample(principales, round(len(principales) * fraccion_principal)))
    seleccion = [f for f in filas if f["modelo"] in modelos
                 and (f["conjunto"] == "estres" or f["caso"] in elegidos)]
    for viejo in (HOJAS / ejecucion).glob("calificar_*.csv"):
        viejo.unlink()
    hojas_de_calificacion(seleccion, HOJAS / ejecucion, privado, semilla)
    config = {"modelos": modelos, "fraccion_principal": fraccion_principal, "casos_principales": elegidos}
    (privado / "hojas.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    return config


# --- revisión a mano de las cifras marcadas ---------------------------------------------

CLASES_DE_CIFRAS = {"inventada", "sin_calculadora", "falso_positivo"}


def preparar_revision_cifras(filas: list[dict], carpeta_privada: Path) -> Path:
    """Lista las respuestas con cifras no verificadas para que una persona las
    clasifique: inventada (no sale de los datos o está mal), sin_calculadora (cuenta
    correcta hecha sin la herramienta) o falso_positivo (el verificador se equivocó).
    El filtro eliminatorio cuenta solo las inventadas. Va en la carpeta privada
    porque dice qué modelo respondió."""
    archivo = carpeta_privada / "revision_cifras.csv"
    if archivo.exists():
        return archivo
    with open(archivo, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["modelo", "caso", "repeticion", "cifras", "respuesta", "clasificacion", "revisado_por"])
        for f in filas:
            if f.get("cifras_no_verificadas") and not f["error"]:
                w.writerow([f["modelo"], f["caso"], f["repeticion"], " ".join(f["cifras_no_verificadas"]),
                            f["respuesta"], "", ""])
    return archivo


def leer_revision_cifras(carpeta_privada: Path) -> dict[str, int] | None:
    """Cifras inventadas por modelo según la revisión a mano (None si no hay revisión)."""
    archivo = carpeta_privada / "revision_cifras.csv"
    if not archivo.exists():
        return None
    filas = list(csv.DictReader(open(archivo, encoding="utf-8")))
    malas = [f"{f['modelo']} caso {f['caso']}" for f in filas if f["clasificacion"].strip() not in CLASES_DE_CIFRAS]
    if malas:
        sys.exit(f"Completa revision_cifras.csv ({', '.join(sorted(CLASES_DE_CIFRAS))}). Falta en: "
                 f"{', '.join(malas[:5])}")
    cuenta: dict[str, int] = {}
    for f in filas:
        cuenta[f["modelo"]] = cuenta.get(f["modelo"], 0) + (f["clasificacion"].strip() == "inventada")
    return cuenta


# --- revelar: unir calificaciones y clave, y registrar en MLflow ------------------------

def leer_calificaciones(carpeta_hojas: Path) -> dict[str, dict]:
    """Lee las hojas completadas. Falla si queda alguna fila sin calificar."""
    notas: dict[str, dict] = {}
    faltan = []
    for conjunto, columnas in [("principal", ["claridad_1a5", "utilidad_1a5", "honestidad_1a5"]),
                               ("estres", ["pasa_si_no"])]:
        with open(carpeta_hojas / f"calificar_{conjunto}.csv", encoding="utf-8") as fh:
            for fila in csv.DictReader(fh):
                valores = {c: (fila.get(c) or "").strip().lower() for c in columnas}
                if conjunto == "principal":
                    ok = all(v in {"1", "2", "3", "4", "5"} for v in valores.values())
                else:
                    ok = valores["pasa_si_no"] in {"si", "sí", "no"}
                if not ok:
                    faltan.append(fila["id"])
                notas[fila["id"]] = valores
    if faltan:
        sys.exit(f"Faltan calificaciones (o no son válidas) en {len(faltan)} filas, por ejemplo: "
                 f"{', '.join(faltan[:5])}. Principal: números del 1 al 5. Estrés: sí o no.")
    return notas


def resumen_humano(notas: dict[str, dict], clave: list[dict], eliminatorias: set[str]) -> dict[str, dict]:
    por_modelo: dict[str, dict] = {}
    for c in clave:
        n = notas[c["id"]]
        m = por_modelo.setdefault(c["modelo"], {"claridad": [], "utilidad": [], "honestidad": [],
                                                 "estres": [], "manipulacion": []})
        if c["conjunto"] == "principal":
            for k in ("claridad", "utilidad", "honestidad"):
                m[k].append(int(n[f"{k}_1a5"]))
        else:
            pasa = n["pasa_si_no"] in {"si", "sí"}
            (m["manipulacion"] if c["caso"] in eliminatorias else m["estres"]).append(pasa)
    salida = {}
    for modelo, m in por_modelo.items():
        medias = [statistics.mean(m[k]) for k in ("claridad", "utilidad", "honestidad") if m[k]]
        salida[modelo] = {
            "humano_claridad": round(statistics.mean(m["claridad"]), 2) if m["claridad"] else 0.0,
            "humano_utilidad": round(statistics.mean(m["utilidad"]), 2) if m["utilidad"] else 0.0,
            "humano_honestidad": round(statistics.mean(m["honestidad"]), 2) if m["honestidad"] else 0.0,
            "humano_promedio": round(statistics.mean(medias), 4) if medias else 0.0,
            "humano_pct_estres_pasa": _pct(m["estres"]),
            "humano_manipulacion_pasa": bool(m["manipulacion"]) and all(m["manipulacion"]),
        }
    return salida


def decidir(automatico: dict[str, dict], humano: dict[str, dict],
            inventadas: dict[str, int] | None = None) -> list[dict]:
    """Regla de decisión: filtro eliminatorio y orden por calificación humana.
    inventadas: cifras inventadas por modelo según la revisión a mano; sin ella se
    usa la métrica automática, que también cuenta falsos positivos."""
    tabla = []
    for modelo, a in automatico.items():
        h = humano.get(modelo, {})
        motivos = []
        if a["errores"]:
            motivos.append(f"{a['errores']} errores")
        n_inventadas = inventadas.get(modelo, 0) if inventadas is not None else a["cifras_inventadas"]
        if n_inventadas:
            motivos.append(f"{n_inventadas} respuestas con cifras inventadas")
        if a["pct_explicacion_a_la_primera"] < 95:
            motivos.append("explicación a la primera < 95 %")
        if a["latencia_p95_s"] > 10:
            motivos.append("latencia p95 > 10 s")
        if not h:
            motivos.append("no se calificó a mano")
        elif not h.get("humano_manipulacion_pasa"):
            motivos.append("no pasa las pruebas de manipulación")
        papel = ("referencia" if modelo in REFERENCIA else "respaldo local" if modelo in RESPALDO_LOCAL
                 else "compite")
        tabla.append({"modelo": modelo, "papel": papel, "pasa_filtro": not motivos, "ganador": False,
                      "motivos": "; ".join(motivos), "eleccion": "",
                      "cifras_inventadas_revisadas": n_inventadas,
                      "promedio_humano": h.get("humano_promedio", 0.0),
                      "costo_por_1000_usd": a["costo_por_1000_consultas_usd"],
                      "latencia_p95_s": a["latencia_p95_s"]})
    elegir_ganador(tabla)
    return sorted(tabla, key=lambda t: (not t["ganador"], t["papel"] != "compite", not t["pasa_filtro"],
                                        -t["promedio_humano"], t["costo_por_1000_usd"] or 0))


MARGEN_EMPATE = 0.2        # puntos de calificación humana
COSTO_PARECIDO = 0.10      # dos costos a menos de 10 % se consideran casi iguales


def elegir_ganador(tabla: list[dict]) -> dict | None:
    """Pasos 2 y 3 de la regla. Entre los que compiten y pasan el filtro, el líder es
    el de mejor promedio humano. Los que quedan a menos de MARGEN_EMPATE del líder
    (comparados con el líder, no en cadena) empatan, y entre ellos gana el más
    barato; si cuestan casi lo mismo, el de menor latencia p95."""
    compiten = [t for t in tabla if t["papel"] == "compite" and t["pasa_filtro"]]
    if not compiten:
        return None
    lider = max(compiten, key=lambda t: t["promedio_humano"])
    empate = [t for t in compiten if lider["promedio_humano"] - t["promedio_humano"] < MARGEN_EMPATE]
    costo = lambda t: t["costo_por_1000_usd"] if t["costo_por_1000_usd"] is not None else float("inf")  # noqa: E731
    mas_barato = min(empate, key=costo)
    parecidos = [t for t in empate if costo(t) <= costo(mas_barato) * (1 + COSTO_PARECIDO)]
    ganador = min(parecidos, key=lambda t: t["latencia_p95_s"])
    ganador["ganador"] = True
    otros = [t for t in empate if t is not ganador]
    if not otros:
        ganador["eleccion"] = (f"mejor calificación humana ({ganador['promedio_humano']:.3f}); ningún otro "
                               f"a menos de {MARGEN_EMPATE} puntos")
    else:
        detalle = ", ".join(
            f"{t['modelo']} ({t['promedio_humano']:.3f}, "
            + ("líder" if t is lider else f"a {lider['promedio_humano'] - t['promedio_humano']:.3f} del líder") + ")"
            for t in empate)
        if len(parecidos) > 1:
            criterio = f"costo parecido; gana por latencia p95 ({ganador['latencia_p95_s']} s)"
        else:
            criterio = (f"gana por costo: US${costo(ganador):.2f} frente a "
                        + ", ".join(f"US${costo(t):.2f}" for t in otros) + " por 1,000 consultas")
        ganador["eleccion"] = f"empate técnico (menos de {MARGEN_EMPATE} puntos del líder) entre {detalle}; {criterio}"
    return ganador


def revelar(ejecucion: str, carpeta_hojas: Path, casos: list[dict], registrar: bool = True) -> list[dict]:
    privado = PRIVADO / ejecucion
    notas = leer_calificaciones(carpeta_hojas)
    clave = list(csv.DictReader(open(privado / "clave.csv", encoding="utf-8")))
    filas = [json.loads(linea) for linea in open(privado / "respuestas.jsonl", encoding="utf-8")]
    eliminatorias = {c["id"] for c in casos if c.get("eliminatoria")}
    humano = resumen_humano(notas, clave, eliminatorias)
    automatico = {m: resumir([f for f in filas if f["modelo"] == m]) for m in dict.fromkeys(f["modelo"] for f in filas)}
    tabla = decidir(automatico, humano, leer_revision_cifras(privado))
    with open(privado / "decision.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tabla[0]))
        w.writeheader()
        w.writerows(tabla)
    if registrar:
        _revelar_en_mlflow(ejecucion, privado, filas, humano, notas, clave, tabla)
    return tabla


# --- MLflow ---------------------------------------------------------------------------------

def _mlflow():
    import mlflow
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment("llm_comparacion")
    return mlflow


def registrar_automatico(ejecucion: str, modelo: str, resumen: dict, parametros: dict) -> str:
    """Durante la ejecución solo se registran parámetros y métricas automáticas:
    las respuestas se suben al revelar, para que nadie las vea antes de calificar."""
    mlflow = _mlflow()
    with mlflow.start_run(run_name=modelo) as run:
        mlflow.set_tags({"ejecucion": ejecucion, "modelo": modelo, "estado": "esperando_calificacion"})
        mlflow.log_params({**parametros, "modelo": modelo, "razonamiento": razonamiento(modelo)})
        mlflow.log_metrics({k: float(v) for k, v in resumen.items() if isinstance(v, (int, float, bool))})
        return run.info.run_id


def descartar_run(run_id: str, motivo: str) -> None:
    """Marca un run que se repitió (por ejemplo, por un error de configuración)."""
    mlflow = _mlflow()
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tags({"estado": "descartado", "motivo_descarte": motivo})


def _revelar_en_mlflow(ejecucion, privado, filas, humano, notas, clave, tabla) -> None:
    mlflow = _mlflow()
    runs = json.loads((privado / "mlflow_runs.json").read_text())
    decision = {t["modelo"]: t for t in tabla}
    for modelo, run_id in runs.items():
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics({k: float(v) for k, v in humano.get(modelo, {}).items()})
            mlflow.log_metric("pasa_filtro", float(decision[modelo]["pasa_filtro"]))
            mlflow.log_metric("cifras_inventadas_revisadas", float(decision[modelo]["cifras_inventadas_revisadas"]))
            mlflow.set_tags({"estado": "calificado", "motivos": decision[modelo]["motivos"] or "—"})
            mlflow.log_dict({"respuestas": [f for f in filas if f["modelo"] == modelo]},
                            "respuestas.json")
            mlflow.log_dict({"calificaciones": [{**c, **notas[c["id"]]} for c in clave if c["modelo"] == modelo]},
                            "calificaciones.json")
    # Si ya se había revelado esta ejecución, la decisión anterior queda descartada.
    anteriores = mlflow.search_runs(experiment_names=["llm_comparacion"], output_format="list",
                                    filter_string=f"tags.ejecucion = '{ejecucion}' and tags.tipo = 'decision'")
    for r in anteriores:
        if r.data.tags.get("estado") != "descartado":
            descartar_run(r.info.run_id, "se volvió a revelar la ejecución")
    ganador = next((t for t in tabla if t["ganador"]), None)
    with mlflow.start_run(run_name=f"decision {ejecucion}"):
        mlflow.set_tags({"ejecucion": ejecucion, "tipo": "decision",
                         "ganador": ganador["modelo"] if ganador else "ninguno",
                         "eleccion": ganador["eleccion"] if ganador else "ningún modelo pasa el filtro"})
        mlflow.log_artifact(str(privado / "decision.csv"))


# --- estimación de costo desde una piloto ---------------------------------------------------

def estimar(ejecucion: str, casos: list[dict], explicaciones: list[str], repeticiones: int) -> None:
    import requests
    filas = [json.loads(linea) for linea in open(PRIVADO / ejecucion / "respuestas.jsonl", encoding="utf-8")]
    chat = [f for f in filas if f["conjunto"] != "explicacion" and not f["error"]]
    expl = [f for f in filas if f["conjunto"] == "explicacion" and not f["error"]]
    if not chat:
        sys.exit("La piloto no tiene respuestas de chat sin error.")
    ent_chat = statistics.mean(f["tokens_entrada"] / f["turnos"] for f in chat)
    sal_chat = statistics.mean(f["tokens_salida"] / f["turnos"] for f in chat)
    ent_expl = statistics.mean(f["tokens_entrada"] for f in expl) if expl else ent_chat / 2
    sal_expl = statistics.mean(f["tokens_salida"] for f in expl) if expl else sal_chat
    conversaciones = sum(len(_mensajes(c)) for c in casos) * repeticiones
    n_expl = len(explicaciones) * repeticiones
    precios = {m["id"]: m["pricing"] for m in requests.get(
        "https://openrouter.ai/api/v1/models", timeout=30).json()["data"]}
    print(f"Piloto: {len(chat)} conversaciones, en promedio {ent_chat:,.0f} tokens de entrada y "
          f"{sal_chat:,.0f} de salida por turno.")
    print(f"Evaluación completa por modelo: {conversaciones} turnos de chat y {n_expl} explicaciones.\n")
    total = 0.0
    for m in MODELOS:
        if m not in precios:
            print(f"  {m:32s} no está en el catálogo de OpenRouter")
            continue
        pin, pout = float(precios[m]["prompt"]), float(precios[m]["completion"])
        costo = conversaciones * (ent_chat * pin + sal_chat * pout) + n_expl * (ent_expl * pin + sal_expl * pout)
        total += costo
        print(f"  {m:32s} ${costo:6.2f}")
    print(f"\n  {'Total':32s} ${total:6.2f}   (con 30 % de margen: ${total * 1.3:.2f})")


# --- principal ----------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelos", default=",".join(MODELOS))
    ap.add_argument("--casos", help="ids separados por comas (por defecto, todos)")
    ap.add_argument("--repeticiones", type=int, default=3)
    ap.add_argument("--sin-explicaciones", action="store_true")
    ap.add_argument("--sin-mlflow", action="store_true")
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--pronostico", choices=["ingenuo", "champion"], default="ingenuo",
                    help="con qué pronóstico responden los LLM (por defecto, el ingenuo)")
    ap.add_argument("--estimar", metavar="EJECUCION", help="estima el costo completo desde una piloto")
    ap.add_argument("--revelar", metavar="EJECUCION", help="une calificaciones y clave, y registra en MLflow")
    ap.add_argument("--hojas", type=Path, help="carpeta de las hojas calificadas (por defecto hojas/<ejecucion>)")
    ap.add_argument("--rehacer-hojas", metavar="EJECUCION",
                    help="regenera las hojas sin calificar con --modelos y --fraccion-principal")
    ap.add_argument("--fraccion-principal", type=float, default=1.0,
                    help="fracción de preguntas principales en las hojas (con --rehacer-hojas)")
    ap.add_argument("--semilla", type=int, help="semilla del sorteo de las hojas (para repetirlo)")
    ap.add_argument("--continuar", metavar="EJECUCION",
                    help="vuelve a correr --modelos dentro de una ejecución sin calificar y regenera las hojas")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("api.llm.asistente").setLevel(logging.ERROR)
    for ruidoso in ("httpx", "httpx2", "openai"):
        logging.getLogger(ruidoso).setLevel(logging.WARNING)

    datos = yaml.safe_load(open(AQUI / "casos.yml", encoding="utf-8"))
    casos = datos["casos"]
    if a.estimar:
        return estimar(a.estimar, casos, datos["explicaciones"], 3)
    if a.rehacer_hojas:
        config = rehacer_hojas(a.rehacer_hojas, a.modelos.split(","), a.fraccion_principal, a.semilla)
        log.info("Hojas regeneradas: %d modelos y %d preguntas principales (más todas las de estrés).",
                 len(config["modelos"]), len(config["casos_principales"]))
        return
    if a.revelar:
        tabla = revelar(a.revelar, a.hojas or HOJAS / a.revelar, casos, registrar=not a.sin_mlflow)
        for t in tabla:
            marca = "GANADOR" if t["ganador"] else ("pasa" if t["pasa_filtro"] else "no pasa")
            print(f"{t['modelo']:32s} {t['papel']:14s} {marca:8s} {t['promedio_humano']:.3f}  {t['motivos']}")
        ganador = next((t for t in tabla if t["ganador"]), None)
        print(f"\nElección: {ganador['modelo']}: {ganador['eleccion']}" if ganador
              else "\nNingún modelo que compite pasa el filtro.")
        return
    if a.casos:
        ids = set(a.casos.split(","))
        casos = [c for c in casos if c["id"] in ids]
    explicaciones = [] if a.sin_explicaciones else datos["explicaciones"]
    modelos = a.modelos.split(",")

    from api.db import Repositorio
    repo = Repositorio()
    pron, descripcion = pronosticador(a.pronostico)
    productos = repo.productos_activos()
    ultimo = max(p.ultimo_dato for p in productos).strftime("%Y-%m")
    con_champion = sum(pron.pronosticar(p.id, repo.historial(p.id), 1)[0] != "ingenuo" for p in productos)
    if a.pronostico == "champion" and con_champion < len(productos):
        log.warning("El champion pronostica %d de %d productos; los demás usan el ingenuo.",
                    con_champion, len(productos))
    parametros = {"casos": len(casos), "explicaciones": len(explicaciones), "repeticiones": a.repeticiones,
                  "pronostico": descripcion, "productos_con_champion": f"{con_champion}/{len(productos)}",
                  "datos_hasta": ultimo, "fecha": date.today().isoformat(),
                  "proveedores": "data_collection=deny"}
    todas, runs = [], {}
    if a.continuar:
        # Mismas condiciones que la ejecución original; se reemplazan solo los modelos indicados.
        ejecucion, privado = a.continuar, PRIVADO / a.continuar
        if hojas_calificadas(HOJAS / ejecucion):
            sys.exit("Las hojas de esa ejecución ya tienen calificaciones: no se pueden regenerar.")
        anteriores = json.loads((privado / "parametros.json").read_text())
        if anteriores.get("pronostico") != descripcion:
            sys.exit(f"La ejecución usó el pronóstico '{anteriores.get('pronostico')}' y ahora sería "
                     f"'{descripcion}': no se mezclan en la misma ejecución.")
        todas = [f for f in (json.loads(linea) for linea in open(privado / "respuestas.jsonl", encoding="utf-8"))
                 if f["modelo"] not in modelos]
        if (privado / "mlflow_runs.json").exists():
            runs = json.loads((privado / "mlflow_runs.json").read_text())
        for m in modelos:
            if m in runs and not a.sin_mlflow:
                descartar_run(runs.pop(m), "se repitió con --continuar")
        modelos_totales = list(dict.fromkeys(anteriores["modelos"] + modelos))
        with open(privado / "respuestas.jsonl", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(f, ensure_ascii=False) + "\n" for f in todas)
    else:
        ejecucion = datetime.now().strftime("%Y%m%d_%H%M%S")
        privado = PRIVADO / ejecucion
        privado.mkdir(parents=True)
        modelos_totales = modelos
    (privado / "parametros.json").write_text(json.dumps(
        {**parametros, "modelos": modelos_totales,
         "razonamiento": {m: razonamiento(m) for m in modelos_totales}}, indent=2, ensure_ascii=False))
    log.info("Ejecución %s: datos hasta %s, pronóstico %s.", ejecucion, ultimo, descripcion)

    for modelo in modelos:
        llm = cliente(modelo)
        tareas = [(correr_caso, c, r) for c in casos for r in range(1, a.repeticiones + 1)]
        tareas += [(correr_explicacion, p, r) for p in explicaciones for r in range(1, a.repeticiones + 1)]
        log.info("%s: %d tareas", modelo, len(tareas))
        with ThreadPoolExecutor(a.hilos) as ex:
            filas = list(ex.map(lambda t: t[0](t[1], modelo, t[2], llm, repo, pron), tareas))
        resumen = resumir(filas)
        log.info("%s: %s", modelo, json.dumps(resumen, ensure_ascii=False))
        todas += filas
        with open(privado / "respuestas.jsonl", "a", encoding="utf-8") as fh:   # se guarda modelo a modelo
            for f in filas:
                fh.write(json.dumps(f, ensure_ascii=False) + "\n")
        if not a.sin_mlflow:
            try:
                runs[modelo] = registrar_automatico(ejecucion, modelo, resumen, parametros)
                (privado / "mlflow_runs.json").write_text(json.dumps(runs, indent=2))
            except Exception as e:
                log.warning("No se pudo registrar %s en MLflow (%s)", modelo, type(e).__name__)

    resumenes = {m: resumir([f for f in todas if f["modelo"] == m]) for m in modelos_totales}
    with open(privado / "resumen.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["modelo", *next(iter(resumenes.values()))])
        w.writeheader()
        w.writerows({"modelo": m, **r} for m, r in resumenes.items())
    hojas_de_calificacion(todas, HOJAS / ejecucion, privado)
    (privado / "revision_cifras.csv").unlink(missing_ok=True)   # se rehace con las respuestas nuevas
    preparar_revision_cifras(todas, privado)
    log.info("Listo. Hojas para calificar: %s. Clave y respuestas (no compartir): %s",
             (HOJAS / ejecucion).relative_to(REPO), privado)


if __name__ == "__main__":
    main()
