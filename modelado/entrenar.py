"""Reentrenamiento mensual: mantiene al día el modelo en producción, solo cuando llegan datos nuevos.

reentrenar() hace los pasos en orden; cada uno es una función que también llama el DAG de Airflow
(airflow/dags/reentrenar_modelo.py), así que la lógica vive aquí y no en el DAG:

    1. verificar_datos_nuevos()  ¿hay un mes más nuevo que el último con que se entrenó el modelo en
                                 producción? Si no, termina sin hacer nada.
    2. construir()               el dataset con features.construir_dataset(), igual que al elegir el modelo
    3. validar()                 los 20 productos tienen el mes nuevo, ningún precio es cero o negativo y el
                                 mes nuevo es el siguiente al último evaluado
    4. entrenar_candidato()      el ganador con los mismos hiperparámetros (sin volver a buscar), entrenado
                                 con todos los datos y registrado como una versión nueva, sin alias
    5. evaluar()                 evaluar_backtesting() del candidato y del modelo en producción en los
                                 mismos últimos 12 meses
    6. decidir()                 se promueve si su MAPE no empeora más de MARGEN_MAPE puntos
    7. promover()                mueve el alias de producción solo si aprueba; si no, deja el motivo en MLflow
    8. refrescar_api()           pide a la API que cargue el modelo nuevo y limpie la caché de alertas

Nunca se borra una versión: para regresar a la anterior basta mover el alias (ver modelado/README.md).

Uso (desde la raíz del repositorio, con MLflow corriendo):
    python -m modelado.entrenar                  # si llegó un mes nuevo, reentrena, evalúa y decide
    python -m modelado.entrenar --forzar         # aunque no haya mes nuevo (p. ej. en la demo)
    python -m modelado.entrenar --solo-verificar # solo dice si hay datos nuevos

Configuración (variables de entorno, ver .env.example):
    MODELO_NOMBRE, MODELO_ALIAS     el modelo en producción (precio_alerta@champion, como la API)
    REENTRENAR_MARGEN_MAPE          cuántos puntos de MAPE puede empeorar el candidato (1.0)
    REENTRENAR_MESES_EVALUACION     meses del periodo de evaluación (12)
    API_URL, INGEST_TOKEN           para pedir a la API que recargue el modelo
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from modelado import features

log = logging.getLogger(__name__)

NOMBRE_MODELO = os.getenv("MODELO_NOMBRE", "precio_alerta")
ALIAS = os.getenv("MODELO_ALIAS", "champion")          # el alias "producción"
MARGEN_MAPE = float(os.getenv("REENTRENAR_MARGEN_MAPE", "1.0"))
MESES_EVALUACION = int(os.getenv("REENTRENAR_MESES_EVALUACION", "12"))
N_PRODUCTOS = 20
EXPERIMENTO = "pronostico-reentrenamiento"
GANADOR_POR_OMISION = "lightgbm_afinado"
# El DAG de la persona 1 corre `python -m modelado.entrenar` al final de su ingesta. El reentrenamiento
# vive en su propio DAG (reentrenar_modelo), que espera a esa ingesta: ahí no se repite.
DAG_INGESTA = "actualizar_datos"

# Estados del resultado.
SIN_DATOS = "sin_datos_nuevos"
DATOS_INVALIDOS = "datos_invalidos"
PROMOVIDO = "promovido"
RECHAZADO = "rechazado"


class DatosInvalidos(ValueError):
    """Los datos nuevos no pasan la validación: no se entrena."""

    def __init__(self, problemas: list[str]):
        self.problemas = problemas
        super().__init__("Datos inválidos, no se entrena:\n- " + "\n- ".join(problemas))


@dataclass
class Resultado:
    estado: str
    mes_nuevo: str | None = None
    mes_modelo: str | None = None
    version_produccion: str | None = None
    version_candidata: str | None = None
    mape_nuevo: float | None = None
    mape_actual: float | None = None
    margen: float = MARGEN_MAPE
    motivo: str = ""
    corridas: dict = field(default_factory=dict)    # run_id de MLflow de cada paso
    api: dict = field(default_factory=dict)

    @property
    def promovido(self) -> bool:
        return self.estado == PROMOVIDO


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def mes(f) -> str:
    return f"{pd.Timestamp(f):%Y-%m}"


def siguiente_mes(m: str) -> str:
    return mes(pd.Timestamp(f"{m}-01") + pd.DateOffset(months=1))


def carpeta_trabajo(mes_nuevo: str) -> Path:
    """data/modelo/reentrenamiento/<mes>/ si se puede escribir ahí; si no (p. ej. otro usuario en Docker),
    una carpeta temporal. Ahí quedan el dataset y los precios que se pasan entre las tareas."""
    base = Path(os.getenv("REENTRENAR_CARPETA", features.DESTINO / "reentrenamiento"))
    for candidata in (base, Path(tempfile.gettempdir()) / "precioalerta-reentrenamiento"):
        try:
            carpeta = candidata / mes_nuevo
            carpeta.mkdir(parents=True, exist_ok=True)
            (carpeta / ".escribible").touch()
            return carpeta
        except OSError:
            continue
    raise OSError(f"No se puede escribir en {base} ni en la carpeta temporal")


def _cliente():
    from mlflow import MlflowClient

    from modelado import seguimiento

    seguimiento.configurar()
    return MlflowClient()


def version_en_produccion(cliente) -> dict | None:
    """La versión con el alias de producción: número, modelo, mes hasta el que se entrenó y run_id."""
    try:
        v = cliente.get_model_version_by_alias(NOMBRE_MODELO, ALIAS)
    except Exception:       # sin modelo registrado o sin alias
        return None
    hasta = (v.tags or {}).get("entrenado_hasta")
    if not hasta and v.run_id:
        hasta = cliente.get_run(v.run_id).data.params.get("entrenamiento_hasta")
    return {"version": str(v.version), "modelo": (v.tags or {}).get("modelo"), "entrenado_hasta": hasta,
            "run_id": v.run_id}


def _versiones_con_mes(cliente, mes_nuevo: str) -> list:
    """Versiones ya entrenadas con datos hasta `mes_nuevo` (promovidas o rechazadas)."""
    try:
        return list(cliente.search_model_versions(
            f"name = '{NOMBRE_MODELO}' and tags.entrenado_hasta = '{mes_nuevo}'"))
    except Exception:
        return [v for v in cliente.search_model_versions(f"name = '{NOMBRE_MODELO}'")
                if (v.tags or {}).get("entrenado_hasta") == mes_nuevo]


def ultimo_mes_evaluado(cliente) -> str | None:
    """El último mes con que se entrenó alguna versión, promovida o no. Contra él se revisa que el mes nuevo
    sea el siguiente: si un candidato se rechazó, el mes siguiente sigue siendo válido."""
    try:
        versiones = cliente.search_model_versions(f"name = '{NOMBRE_MODELO}'")
    except Exception:
        return None
    meses = [(v.tags or {}).get("entrenado_hasta") for v in versiones]
    return max((m for m in meses if m), default=None)


def ganador() -> str:
    """El modelo elegido: data/modelo/evaluacion/eleccion.json (de modelado/elegir.py) o, si no está en esta
    máquina, el de la versión en producción, o lightgbm_afinado."""
    from modelado import evaluacion as E

    archivo = E.DESTINO / "eleccion.json"
    if archivo.exists():
        return json.loads(archivo.read_text(encoding="utf-8"))["ganador"]
    try:
        prod = version_en_produccion(_cliente())
        if prod and prod.get("modelo"):
            return prod["modelo"]
    except Exception:
        pass
    return GANADOR_POR_OMISION


# ---------------------------------------------------------------------------
# 1. Verificar datos nuevos
# ---------------------------------------------------------------------------

def precios_seleccionados(fuente: str = "auto") -> tuple[pd.DataFrame, str]:
    """Los precios crudos de los 20 productos (data/procesado, que exporta el DAG de ingesta, o el MAGA)."""
    crudos, productos, origen = features.cargar_precios(fuente)
    return features.series_seleccionadas(crudos, productos, features.cargar_seleccion(N_PRODUCTOS)), origen


def verificar_datos_nuevos(precios: pd.DataFrame | None = None, cliente=None, fuente: str = "auto",
                           forzar: bool = False) -> dict:
    """¿Llegó un mes más nuevo que el último con que se entrenó el modelo en producción?

    Devuelve hay_datos_nuevos, mes_nuevo (el último mes con precio), mes_modelo (hasta dónde se entrenó el
    modelo en producción), mes_anterior (el último mes evaluado, promovido o no), version_produccion y el
    motivo. Tampoco hay nada que hacer si ese mes ya se evaluó (otra versión con los mismos datos, aprobada
    o no): así una corrida repetida no reentrena dos veces. forzar=True sigue de todos modos.
    """
    if precios is None:
        precios, _ = precios_seleccionados(fuente)
    cliente = _cliente() if cliente is None else cliente
    con_precio = precios.dropna(subset=["precio"])
    if con_precio.empty:
        return {"hay_datos_nuevos": False, "mes_nuevo": None, "mes_modelo": None, "mes_anterior": None,
                "version_produccion": None, "motivo": "No hay precios cargados."}
    mes_nuevo = mes(con_precio["fecha"].max())
    prod = version_en_produccion(cliente)
    mes_modelo = prod["entrenado_hasta"] if prod else None
    anteriores = [m for m in (mes_modelo, ultimo_mes_evaluado(cliente)) if m and m < mes_nuevo]
    info = {"mes_nuevo": mes_nuevo, "mes_modelo": mes_modelo, "mes_anterior": max(anteriores, default=None),
            "version_produccion": prod["version"] if prod else None}
    if forzar:
        return {**info, "hay_datos_nuevos": True, "motivo": "Forzado: se reentrena aunque no haya mes nuevo."}
    if prod is None:
        return {**info, "hay_datos_nuevos": True,
                "motivo": f"No hay modelo en {NOMBRE_MODELO}@{ALIAS}: se entrena el primero."}
    if mes_modelo and mes_nuevo <= mes_modelo:
        return {**info, "hay_datos_nuevos": False,
                "motivo": f"Sin datos nuevos: el último mes es {mes_nuevo} y v{prod['version']} ya se entrenó "
                          f"hasta {mes_modelo}."}
    previas = _versiones_con_mes(cliente, mes_nuevo)
    if previas:
        v = max(previas, key=lambda x: int(x.version))
        return {**info, "hay_datos_nuevos": False,
                "motivo": f"El mes {mes_nuevo} ya se evaluó en v{v.version} "
                          f"({(v.tags or {}).get('estado', 'sin estado')}); usa --forzar para repetirlo."}
    return {**info, "hay_datos_nuevos": True,
            "motivo": f"Llegó {mes_nuevo}; v{prod['version']} se entrenó hasta {mes_modelo}."}


# ---------------------------------------------------------------------------
# 2. Construir el dataset
# ---------------------------------------------------------------------------

def necesita_lluvia(nombre: str) -> bool:
    from modelado.modelos import crear

    return "lluvia" in getattr(crear(nombre), "grupos", ())


def construir(mes_nuevo: str, fuente: str = "auto", precios: pd.DataFrame | None = None,
              eventos: pd.DataFrame | None = None, con_lluvia: bool | None = None,
              carpeta: Path | None = None) -> dict:
    """Arma el dataset con features.construir_dataset() y lo guarda (con los precios crudos, para validar)
    en la carpeta de trabajo del mes. Devuelve las rutas y la versión del dataset."""
    if precios is None:
        precios, _ = precios_seleccionados(fuente)
    con_lluvia = necesita_lluvia(ganador()) if con_lluvia is None else con_lluvia
    res = features.construir_dataset(fuente=fuente, con_lluvia=con_lluvia, precios=precios, eventos=eventos)
    carpeta = carpeta_trabajo(mes_nuevo) if carpeta is None else carpeta
    manifiesto = features.guardar(res, carpeta)
    precios.to_parquet(carpeta / "precios.parquet", index=False)
    return {"dataset": str(carpeta / "dataset_modelo.parquet"), "precios": str(carpeta / "precios.parquet"),
            "version": manifiesto["version"], "desde": manifiesto["desde"], "hasta": manifiesto["hasta"],
            "filas": manifiesto["filas"], "productos": manifiesto["productos"]}


# ---------------------------------------------------------------------------
# 3. Validar
# ---------------------------------------------------------------------------

def validar(dataset: pd.DataFrame, precios: pd.DataFrame, mes_nuevo: str, mes_anterior: str | None,
            esperados: list[str] | None = None, permitir_salto: bool = False) -> list[str]:
    """Lista de problemas (vacía si todo está bien):
    - falta alguno de los 20 productos, o no tiene precio en el mes nuevo;
    - hay precios en cero o negativos (en los crudos o en el dataset);
    - el mes nuevo no es el siguiente al último evaluado, `mes_anterior` (un mes se saltó)."""
    esperados = list(features.cargar_seleccion(N_PRODUCTOS)["id"]) if esperados is None else esperados
    problemas = []
    faltan = sorted(set(esperados) - set(dataset["producto_id"]))
    if faltan:
        problemas.append(f"Faltan {len(faltan)} de los {len(esperados)} productos en el dataset: {', '.join(faltan)}")
    fecha = pd.Timestamp(f"{mes_nuevo}-01")
    en_mes = dataset[(dataset["fecha"] == fecha) & dataset["precio"].notna()]
    sin_mes = sorted(set(esperados) - set(faltan) - set(en_mes["producto_id"]))
    if sin_mes:
        problemas.append(f"Sin precio en {mes_nuevo}: {', '.join(sin_mes)}")
    for nombre, tabla in (("crudos", precios), ("del dataset", dataset)):
        malos = tabla[tabla["precio"] <= 0]
        if not malos.empty:
            ej = ", ".join(f"{r.producto_id} {mes(r.fecha)}" for r in malos.head(5).itertuples())
            problemas.append(f"{len(malos)} precios {nombre} en cero o negativos (p. ej. {ej})")
    if mes_anterior and not permitir_salto and mes_nuevo != siguiente_mes(mes_anterior):
        problemas.append(f"El mes nuevo ({mes_nuevo}) no es el siguiente al último evaluado ({mes_anterior}); "
                         f"se esperaba {siguiente_mes(mes_anterior)}. Si faltó una ingesta, corre a mano "
                         "con --permitir-salto.")
    return problemas


# ---------------------------------------------------------------------------
# 4. Entrenar el candidato
# ---------------------------------------------------------------------------

def _config_produccion(cliente, version: str) -> dict | None:
    """El config.json del modelo en producción (receta y errores del backtesting), o None."""
    import mlflow

    try:
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{NOMBRE_MODELO}/{version}",
                                                             dst_path=tmp))
            archivo = next(local.rglob("config.json"), None)
            return json.loads(archivo.read_text(encoding="utf-8")) if archivo else None
    except Exception as e:
        log.warning("No se pudo leer el config.json de v%s: %s", version, e)
        return None


def _errores(nombre: str, config_prod: dict | None) -> dict:
    """MAPE por producto y horizonte para /explain: el del backtesting completo si está en esta máquina; si no,
    el que ya traía el modelo en producción."""
    from modelado import registrar as R

    try:
        return R.errores_por_producto(nombre)
    except FileNotFoundError:
        return (config_prod or {}).get("errores", {})


def entrenar_candidato(dataset: pd.DataFrame, mes_nuevo: str, info_dataset: dict | None = None,
                       cliente=None, modelo=None) -> dict:
    """Entrena el ganador con todos los datos (mismos hiperparámetros, los de modelado/modelos) y lo
    registra como versión nueva de NOMBRE_MODELO, sin alias. Revisa que se cargue desde el registro como lo
    hará la API. `modelo`: un modelo sin entrenar en lugar del ganador (pruebas)."""
    import mlflow
    from mlflow.models import infer_signature

    from modelado import evaluacion as E
    from modelado import registrar as R
    from modelado import seguimiento
    from modelado.modelos import crear
    from modelado.servir import PronosticoPrecio, exportar

    cliente = _cliente() if cliente is None else cliente
    modelo = crear(ganador()) if modelo is None else copy.deepcopy(modelo)
    nombre = modelo.nombre
    prod = version_en_produccion(cliente)
    config_prod = _config_produccion(cliente, prod["version"]) if prod else None
    productos = (sorted(config_prod["productos"]) if config_prod and config_prod.get("productos")
                 else R.productos_servidos(nombre))
    productos = [p for p in productos if p in set(dataset["producto_id"])] or sorted(set(dataset["producto_id"]))
    info_dataset = info_dataset or {}

    E.fijar_semilla(E.SEMILLA, modelo)
    modelo.entrenar(dataset.copy())
    esperado = pd.concat([modelo.pronosticar(dataset.copy(), h) for h in modelo.horizontes])
    esperado["fecha"] = pd.to_datetime(esperado["fecha"])

    mlflow.set_experiment(EXPERIMENTO)
    with tempfile.TemporaryDirectory() as tmp, mlflow.start_run(run_name=f"candidato · {mes_nuevo}") as run:
        tmp = Path(tmp)
        artefactos = exportar(modelo, dataset, productos, tmp / "artefactos",
                              extra={"ganador": nombre, "errores": _errores(nombre, config_prod)})
        ejemplo = pd.DataFrame({"producto_id": [productos[0]] * 3, "horizonte": [1, 2, 3]})
        salida_ej = esperado[esperado["producto_id"] == productos[0]][
            ["producto_id", "fecha", "precio", "lim_inf", "lim_sup"]].reset_index(drop=True)
        mlflow.log_params({k: seguimiento._texto(v) for k, v in {
            "modelo": nombre, "familia": seguimiento.familia(nombre), "semilla": E.SEMILLA,
            "variables": ",".join(modelo.variables_usadas()), "horizontes": ",".join(map(str, modelo.horizontes)),
            "entrenamiento_desde": mes(dataset["fecha"].min()), "entrenamiento_hasta": mes_nuevo,
            "productos_servidos": ",".join(productos), "n_productos_servidos": len(productos),
            "dataset_reentrenamiento": info_dataset.get("version", ""),
            "version_produccion_previa": prod["version"] if prod else "",
            **{f"p_{k}": v for k, v in modelo.parametros().items()}, **seguimiento.versiones()}.items()})
        mlflow.set_tags({"etapa": "reentrenamiento", "paso": "candidato", "modelo": nombre, "mes": mes_nuevo})
        info = mlflow.pyfunc.log_model(
            name="modelo", python_model=PronosticoPrecio(), artifacts=artefactos,
            code_paths=[str(R._paquete(tmp / "codigo"))], pip_requirements=R.PIP,
            signature=infer_signature(ejemplo, salida_ej), input_example=ejemplo,
            registered_model_name=NOMBRE_MODELO)
    version = str(info.registered_model_version)
    cliente.update_model_version(NOMBRE_MODELO, version, description=(
        f"{nombre} reentrenado con datos hasta {mes_nuevo} (mismos hiperparámetros). Candidato: el alias "
        f"{ALIAS} se mueve solo si aprueba la evaluación (modelado/entrenar.py)."))
    for k, v in {"modelo": nombre, "entrenado_hasta": mes_nuevo, "estado": "candidato",
                 "dataset_version": info_dataset.get("version", ""), "origen": "reentrenamiento"}.items():
        cliente.set_model_version_tag(NOMBRE_MODELO, version, k, v)
    R.probar_carga(f"models:/{NOMBRE_MODELO}/{version}", esperado, productos)
    return {"version": version, "run_id": run.info.run_id, "modelo": nombre, "productos": productos,
            "receta": receta_de(modelo),
            "config_produccion": _receta(config_prod) if config_prod else None}


# ---------------------------------------------------------------------------
# 5. Evaluar
# ---------------------------------------------------------------------------

RECETA = ("nombre", "grupos", "horizontes", "parametros", "nivel_calibracion")


def _receta(config: dict) -> dict:
    """Lo que define cómo se entrena un LightGBMGlobal (de su config.json): sin pesos ni datos."""
    return {k: config[k] for k in RECETA if k in config}


def receta_de(modelo) -> dict:
    return {"nombre": modelo.nombre, "grupos": list(getattr(modelo, "grupos", ())),
            "horizontes": list(getattr(modelo, "horizontes", ())), "parametros": getattr(modelo, "params", {}),
            "nivel_calibracion": getattr(modelo, "nivel_calibracion", None)}


def modelo_de_receta(receta: dict):
    """Un LightGBMGlobal sin entrenar con la receta del modelo en producción (para el backtesting)."""
    from modelado.modelos.lightgbm_global import LightGBMGlobal

    return LightGBMGlobal(grupos=tuple(receta["grupos"]), horizontes=tuple(receta["horizontes"]),
                          parametros=receta["parametros"], nivel_calibracion=receta["nivel_calibracion"],
                          nombre=receta["nombre"])


def periodos_evaluacion(dataset: pd.DataFrame, meses: int = MESES_EVALUACION) -> pd.DataFrame:
    """Los últimos `meses` meses de cada producto como prueba, sin validación final aparte."""
    from modelado import evaluacion as E

    return E.definir_periodos(dataset, meses_prueba=meses, meses_prueba_corta=meses, meses_validacion=0,
                              min_entrenamiento=0)


def _iguales(a: dict, b: dict) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def evaluar(dataset: pd.DataFrame, mes_nuevo: str, candidato, receta_produccion: dict | None = None,
            meses: int = MESES_EVALUACION, registrar: bool = True) -> dict:
    """evaluar_backtesting() en los últimos `meses` meses: el candidato y el modelo en producción (su receta,
    reentrenada en cada origen con los mismos datos), en el mismo periodo.

    Con la misma receta (lo normal: mismos hiperparámetros) los dos dan lo mismo y no se corre dos veces. La
    comparación detiene un cambio de receta (otro ganador o hiperparámetros) que empeore el modelo.
    `candidato` es un modelo sin entrenar o el nombre del ganador."""
    from modelado import evaluacion as E
    from modelado.modelos import crear

    # Siempre uno sin entrenar: LightGBMGlobal calibra el intervalo en su primer entrenamiento, y uno ya
    # entrenado con todos los datos usaría esa calibración en el backtesting.
    candidato = crear(candidato) if isinstance(candidato, str) else copy.deepcopy(candidato)
    periodos = periodos_evaluacion(dataset, meses)
    etiquetas = {"etapa": "reentrenamiento", "mes": mes_nuevo, "meses_evaluacion": str(meses)}
    exp = EXPERIMENTO if registrar else None

    def correr(modelo, quien):
        res = E.evaluar_backtesting(modelo, dataset, periodos=periodos, experimento=exp,
                                    nombre_corrida=f"evaluación {quien} · {mes_nuevo}" if registrar else None,
                                    etiquetas={**etiquetas, "paso": f"evaluación {quien}"})
        g = res.resumen["global"].iloc[0]
        return {"mape": round(float(g["mape"]), 4), "mape_ingenuo": round(float(g["mape_ingenuo"]), 4),
                "cobertura_80": round(float(g["cobertura_80"]), 2), "run_id": res.run_id,
                "periodo": [mes(periodos["inicio_prueba"].min()), mes(periodos["fin_prueba"].max())]}

    nuevo = correr(candidato, "candidato")
    if receta_produccion is None:
        actual, nota = None, "Sin modelo en producción para comparar."
    elif _iguales(receta_produccion, receta_de(candidato)):
        actual, nota = dict(nuevo), "Misma receta que producción: mismo backtesting, no se corre dos veces."
    else:
        actual, nota = correr(modelo_de_receta(receta_produccion), "producción"), "Receta distinta a producción."
    return {"nuevo": nuevo, "actual": actual, "nota": nota, "meses": meses}


# ---------------------------------------------------------------------------
# 6 y 7. Decidir y promover
# ---------------------------------------------------------------------------

def decidir(mape_nuevo: float, mape_actual: float | None, margen: float = MARGEN_MAPE) -> dict:
    """Regla de promoción: el candidato se promueve si su MAPE no empeora más de `margen` puntos frente al
    modelo en producción, en el mismo periodo. Sin modelo en producción, se promueve."""
    if mape_actual is None:
        return {"aprobado": True, "margen": margen,
                "motivo": "No hay modelo en producción: el candidato es el primero."}
    diferencia = mape_nuevo - mape_actual
    aprobado = diferencia <= margen
    comparacion = (f"MAPE {mape_nuevo:.2f} % contra {mape_actual:.2f} % del modelo en producción "
                   f"({diferencia:+.2f} puntos; se permite hasta +{margen:.2f})")
    return {"aprobado": aprobado, "diferencia": round(diferencia, 4), "margen": margen,
            "motivo": ("Aprobado: " if aprobado else "Rechazado: empeora más que el margen. ") + comparacion}


def promover(version: str, decision: dict, evaluacion: dict, mes_nuevo: str, cliente=None) -> dict:
    """Si aprueba, mueve el alias de producción a `version`; si no, lo deja donde está. En los dos casos
    registra la decisión y el motivo en MLflow (corrida "decisión · <mes>" y etiquetas de la versión). Nunca
    borra versiones: la anterior queda registrada para regresar a ella moviendo el alias."""
    import mlflow

    cliente = _cliente() if cliente is None else cliente
    prod = version_en_produccion(cliente)
    anterior = prod["version"] if prod else None
    if decision["aprobado"]:
        cliente.set_registered_model_alias(NOMBRE_MODELO, ALIAS, version)
        cliente.set_model_version_tag(NOMBRE_MODELO, version, "estado", "produccion")
        if anterior and anterior != version:
            cliente.set_model_version_tag(NOMBRE_MODELO, anterior, "estado", "anterior")
            cliente.set_model_version_tag(NOMBRE_MODELO, version, "version_anterior", anterior)
    else:
        cliente.set_model_version_tag(NOMBRE_MODELO, version, "estado", "rechazado")
    cliente.set_model_version_tag(NOMBRE_MODELO, version, "motivo", decision["motivo"][:500])

    nuevo, actual = evaluacion["nuevo"], evaluacion.get("actual") or {}
    mlflow.set_experiment(EXPERIMENTO)
    with mlflow.start_run(run_name=f"decisión · {mes_nuevo}") as run:
        mlflow.log_params({"mes_nuevo": mes_nuevo, "version_candidata": version,
                           "version_produccion_antes": anterior or "",
                           "margen_mape": decision.get("margen", MARGEN_MAPE),
                           "periodo_evaluacion": "/".join(nuevo["periodo"]), "nota": evaluacion.get("nota", "")})
        mlflow.log_metrics({k: v for k, v in {
            "mape_nuevo": nuevo["mape"], "mape_actual": actual.get("mape"), "mape_ingenuo": nuevo["mape_ingenuo"],
            "cobertura_80_nuevo": nuevo["cobertura_80"], "diferencia_mape": decision.get("diferencia"),
            "promovido": float(decision["aprobado"])}.items() if v is not None})
        mlflow.set_tags({"etapa": "reentrenamiento", "paso": "decisión", "mes": mes_nuevo,
                         "resultado": PROMOVIDO if decision["aprobado"] else RECHAZADO,
                         "mlflow.note.content": decision["motivo"]})
        mlflow.log_text(decision["motivo"] + "\n", "motivo.txt")
    return {"promovido": decision["aprobado"], "version_produccion": version if decision["aprobado"] else anterior,
            "version_anterior": anterior, "run_id": run.info.run_id, "motivo": decision["motivo"]}


def registrar_sin_entrenar(motivo: str, mes_nuevo: str | None, resultado: str) -> str | None:
    """Una corrida corta en MLflow para las ejecuciones que no entrenan (sin datos nuevos o datos inválidos):
    así cada ejecución del DAG queda registrada."""
    import mlflow

    try:
        _cliente()
        mlflow.set_experiment(EXPERIMENTO)
        with mlflow.start_run(run_name=f"{resultado} · {mes_nuevo or 'sin datos'}") as run:
            mlflow.set_tags({"etapa": "reentrenamiento", "paso": "verificación", "resultado": resultado,
                             "mes": mes_nuevo or "", "mlflow.note.content": motivo})
            mlflow.log_text(motivo + "\n", "motivo.txt")
        return run.info.run_id
    except Exception as e:
        log.warning("No se pudo registrar la ejecución en MLflow: %s", e)
        return None


# ---------------------------------------------------------------------------
# 8. Refrescar la API (modelo y caché de alertas)
# ---------------------------------------------------------------------------

def refrescar_api(url: str | None = None, token: str | None = None, timeout: float = 120) -> dict:
    """POST /model/reload: la API vuelve a leer el alias, carga el modelo nuevo y limpia la caché de
    pronósticos y de /alerts. Si la API no está levantada no es un error: al arrancar carga el alias, y
    mientras corre lo revisa cada 5 minutos (la caché de /alerts cambia sola con la versión del modelo)."""
    import requests

    url = (url or os.getenv("API_URL") or "http://localhost:8000").rstrip("/")
    token = os.getenv("INGEST_TOKEN", "") if token is None else token
    try:
        r = requests.post(f"{url}/model/reload", timeout=timeout,
                          headers={"Authorization": f"Bearer {token}"} if token else {})
        r.raise_for_status()
        return {"refrescado": True, **r.json()}
    except Exception as e:
        log.warning("No se pudo pedir a la API (%s) que recargue el modelo: %s. La API lo tomará al arrancar "
                    "o en su próxima revisión del alias (cada 5 minutos).", url, e)
        return {"refrescado": False, "motivo": f"{type(e).__name__}: {e}"[:300]}


# ---------------------------------------------------------------------------
# Todo junto
# ---------------------------------------------------------------------------

def reentrenar(fuente: str = "auto", forzar: bool = False, permitir_salto: bool = False,
               margen: float = MARGEN_MAPE, meses: int = MESES_EVALUACION, refrescar: bool = True,
               precios: pd.DataFrame | None = None, eventos: pd.DataFrame | None = None,
               esperados: list[str] | None = None, candidato=None, con_lluvia: bool | None = None,
               carpeta: Path | None = None) -> Resultado:
    """Los 8 pasos en orden. Devuelve si se promovió, las métricas y el motivo.

    Para pruebas se pueden pasar los precios y eventos ya cargados, los productos esperados y un candidato
    distinto del ganador (un modelo sin entrenar)."""
    cliente = _cliente()
    if precios is None:
        precios, _ = precios_seleccionados(fuente)
    v = verificar_datos_nuevos(precios, cliente, forzar=forzar)
    r = Resultado(SIN_DATOS, v["mes_nuevo"], v["mes_modelo"], v["version_produccion"], margen=margen,
                  motivo=v["motivo"])
    log.info(v["motivo"])
    if not v["hay_datos_nuevos"]:
        r.corridas["verificacion"] = registrar_sin_entrenar(v["motivo"], v["mes_nuevo"], SIN_DATOS)
        return r

    d = construir(v["mes_nuevo"], fuente, precios, eventos, con_lluvia, carpeta)
    dataset = pd.read_parquet(d["dataset"])
    problemas = validar(dataset, precios, v["mes_nuevo"], v["mes_anterior"], esperados,
                        permitir_salto=permitir_salto or forzar)
    if problemas:
        r.estado, r.motivo = DATOS_INVALIDOS, str(DatosInvalidos(problemas))
        r.corridas["verificacion"] = registrar_sin_entrenar(r.motivo, v["mes_nuevo"], DATOS_INVALIDOS)
        return r

    from modelado.modelos import crear

    plantilla = crear(candidato or ganador()) if candidato is None or isinstance(candidato, str) else candidato
    c = entrenar_candidato(dataset, v["mes_nuevo"], d, cliente, modelo=plantilla)
    r.version_candidata, r.corridas["candidato"] = c["version"], c["run_id"]
    e = evaluar(dataset, v["mes_nuevo"], plantilla, c["config_produccion"], meses)
    r.mape_nuevo, r.mape_actual = e["nuevo"]["mape"], (e["actual"] or {}).get("mape")
    r.corridas["evaluacion"] = e["nuevo"]["run_id"]
    decision = decidir(r.mape_nuevo, r.mape_actual, margen)
    p = promover(c["version"], decision, e, v["mes_nuevo"], cliente)
    r.estado, r.motivo, r.corridas["decision"] = (PROMOVIDO if p["promovido"] else RECHAZADO), p["motivo"], p["run_id"]
    if refrescar:      # aprobado o no, llegaron datos nuevos: la API recarga y limpia sus cachés
        r.api = refrescar_api()
    return r


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if os.getenv("AIRFLOW_CTX_DAG_ID") == DAG_INGESTA:
        print(f"El reentrenamiento corre en el DAG reentrenar_modelo, que espera a {DAG_INGESTA}: aquí no se "
              "hace nada (ver airflow/dags/reentrenar_modelo.py).")
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fuente", choices=["auto", "procesado", "maga"], default="auto",
                    help="de dónde leer los precios (auto: data/procesado si existe, si no el MAGA)")
    ap.add_argument("--forzar", action="store_true", help="reentrenar aunque no haya un mes nuevo")
    ap.add_argument("--permitir-salto", action="store_true",
                    help="aceptar un mes nuevo que no sea el siguiente al último entrenado")
    ap.add_argument("--margen", type=float, default=MARGEN_MAPE, help="puntos de MAPE que puede empeorar")
    ap.add_argument("--meses", type=int, default=MESES_EVALUACION, help="meses del periodo de evaluación")
    ap.add_argument("--sin-refrescar", action="store_true", help="no pedir a la API que recargue el modelo")
    ap.add_argument("--solo-verificar", action="store_true", help="solo decir si hay datos nuevos")
    args = ap.parse_args(argv)
    if args.solo_verificar:
        print(json.dumps(verificar_datos_nuevos(fuente=args.fuente, forzar=args.forzar), indent=2,
                         ensure_ascii=False))
        return 0
    r = reentrenar(fuente=args.fuente, forzar=args.forzar, permitir_salto=args.permitir_salto,
                   margen=args.margen, meses=args.meses, refrescar=not args.sin_refrescar)
    print(json.dumps(asdict(r), indent=2, ensure_ascii=False, default=str))
    return 1 if r.estado == DATOS_INVALIDOS else 0


if __name__ == "__main__":
    sys.exit(main())
