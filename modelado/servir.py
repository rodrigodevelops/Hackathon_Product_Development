"""El modelo ganador como pyfunc de MLflow: lo que carga la API (contrato 3, contracts/integracion-modelo.md).

Entrada de predict(): DataFrame con producto_id y horizonte (meses después del último precio real).
Salida: producto_id, fecha (día 1 del mes pronosticado), precio, lim_inf y lim_sup en quetzales.

El modelo trae todo lo que necesita como artefactos, así la API no tiene que mandarle el historial:
    config.json      grupos de variables, hiperparámetros, calibración del intervalo, productos y fechas
    boosters/        los árboles de LightGBM en texto (h<horizonte>_<precio|lim_inf|lim_sup>.txt)
    historia.csv     los precios con que se entrenó (el pronóstico parte del último mes)
    (config.json lleva además "errores": el MAPE del backtesting por producto y horizonte)

Además de predict(), el modelo tiene explicar(producto_id, horizonte): las variables que más movieron el
pronóstico (importancia SHAP de LightGBM, agrupada con modelado/explicacion.py) y su error histórico. La API
lo usa con load_model(...).unwrap_python_model().explicar(...).

Un producto no se devuelve (y la API usa el ingenuo para él) si:
    - el ganador no le gana al ingenuo en ese producto en la prueba (modelado/confianza_productos.csv), o
    - se pide un horizonte que el modelo no evaluó (solo 1 a 3 meses).
Este archivo, modelado/explicacion.py y modelado/modelos/{base,lightgbm_global}.py viajan con el modelo
(code_paths), así que solo pueden importar numpy, pandas, lightgbm y mlflow.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from modelado import explicacion as X
from modelado.modelos.lightgbm_global import LightGBMGlobal

CUALES = ("precio", "lim_inf", "lim_sup")
COLUMNAS_HISTORIA = ["producto_id", "fecha", "precio", "imputado", "corregido"]


class _Booster:
    """Un lightgbm.Booster con el predict() que espera LightGBMGlobal."""

    def __init__(self, booster):
        self.booster = booster

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(x)


def exportar(modelo: LightGBMGlobal, historia: pd.DataFrame, productos: list[str], carpeta: Path,
             extra: dict | None = None) -> dict[str, str]:
    """Escribe en `carpeta` los artefactos de un LightGBMGlobal ya entrenado. Devuelve {nombre: ruta}."""
    carpeta.mkdir(parents=True, exist_ok=True)
    boosters = carpeta / "boosters"
    boosters.mkdir(exist_ok=True)
    for h, m in modelo.modelos.items():
        for c in CUALES:
            m[c].booster_.save_model(str(boosters / f"h{h}_{c}.txt"))
    columnas = COLUMNAS_HISTORIA + [c for c in modelo.columnas() if c in historia.columns
                                    and c not in COLUMNAS_HISTORIA]
    historia[columnas].to_csv(carpeta / "historia.csv", index=False, lineterminator="\n", date_format="%Y-%m-%d")
    config = {
        "nombre": modelo.nombre, "grupos": list(modelo.grupos), "horizontes": list(modelo.horizontes),
        "parametros": modelo.params, "nivel_calibracion": modelo.nivel_calibracion,
        "calibracion": {str(h): v for h, v in modelo.calibracion.items()},
        "categorias_producto": list(modelo._productos), "productos": sorted(productos),
        "ultimo_mes": f"{historia['fecha'].max():%Y-%m}", **(extra or {}),
    }
    (carpeta / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"config": str(carpeta / "config.json"), "boosters": str(boosters),
            "historia": str(carpeta / "historia.csv")}


class PronosticoPrecio(mlflow.pyfunc.PythonModel):
    def load_context(self, context) -> None:
        import lightgbm as lgb

        cfg = json.loads(Path(context.artifacts["config"]).read_text(encoding="utf-8"))
        m = LightGBMGlobal(grupos=tuple(cfg["grupos"]), horizontes=tuple(cfg["horizontes"]),
                           parametros=cfg["parametros"], nivel_calibracion=cfg["nivel_calibracion"],
                           nombre=cfg["nombre"])
        m._productos = cfg["categorias_producto"]
        m.calibracion = {int(h): float(v) for h, v in cfg["calibracion"].items()}
        carpeta = Path(context.artifacts["boosters"])
        m.modelos = {h: {c: _Booster(lgb.Booster(model_file=str(carpeta / f"h{h}_{c}.txt"))) for c in CUALES}
                     for h in m.horizontes}
        historia = pd.read_csv(context.artifacts["historia"], parse_dates=["fecha"])
        historia["producto_id"] = historia["producto_id"].astype(str)
        self.config, self.productos = cfg, set(cfg["productos"])
        # El pronóstico no depende de la entrada: se calcula una vez para todos los productos y horizontes.
        pron = pd.concat([m.pronosticar(historia, h).assign(horizonte=h) for h in m.horizontes])
        pron["fecha"] = pd.to_datetime(pron["fecha"])
        self.pronostico = pron[pron["producto_id"].isin(self.productos)].reset_index(drop=True)
        self.contribuciones = self._contribuciones(m, historia)

    @staticmethod
    def _contribuciones(m: LightGBMGlobal, historia: pd.DataFrame) -> dict[tuple[str, int], dict]:
        """Importancia SHAP (TreeSHAP de LightGBM) del modelo central en el último mes, por producto y
        horizonte: {(producto, h): {"variables": {variable: contribución en log}, "base": valor esperado}}."""
        t = m.tabla(historia)
        hoy = t["fecha"] == t["fecha"].max()
        out = {}
        for h in m.horizontes:
            x = m._x(t, h)[hoy]
            b = m.modelos[h]["precio"].booster
            c = b.predict(x, pred_contrib=True)
            nombres = b.feature_name()
            for pid, fila in zip(t.loc[hoy, "producto_id"], c):
                out[(pid, h)] = {"variables": dict(zip(nombres, map(float, fila[:-1]))), "base": float(fila[-1])}
        return out

    def explicar(self, producto_id: str, horizonte: int = 1) -> dict:
        """Variables que más influyeron y error histórico de un producto a `horizonte` meses.
        variables va vacío si el modelo no sirve ese producto u horizonte (la API usa el ingenuo)."""
        error = (self.config.get("errores", {}).get(producto_id) or {}).get(str(horizonte), {})
        servido = producto_id in self.productos and horizonte in self.config["horizontes"]
        c = self.contribuciones.get((producto_id, horizonte)) if servido else None
        return {"producto_id": producto_id, "horizonte": horizonte, "servido": servido,
                "variables": X.agrupar(c["variables"]) if c else [],
                "cambio_base_pct": X.efecto_pct(c["base"]) if c else None,
                "error_promedio_pct": error.get("mape"), "error_ingenuo_pct": error.get("mape_ingenuo")}

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        entrada = pd.DataFrame(model_input)
        faltan = {"producto_id", "horizonte"} - set(entrada.columns)
        if faltan:
            raise ValueError(f"La entrada necesita las columnas {sorted(faltan)}")
        entrada = entrada.assign(producto_id=entrada["producto_id"].astype(str),
                                 horizonte=entrada["horizonte"].astype(int))
        # Un producto con algún horizonte fuera de 1-3 no se devuelve: mejor todo del ingenuo que mezclado.
        horizontes = set(self.config["horizontes"])
        fuera = entrada.loc[~entrada["horizonte"].isin(horizontes), "producto_id"]
        pedidos = entrada[~entrada["producto_id"].isin(fuera)]
        out = pedidos.merge(self.pronostico, on=["producto_id", "horizonte"], how="inner")
        return out[["producto_id", "fecha", "precio", "lim_inf", "lim_sup"]].reset_index(drop=True)
