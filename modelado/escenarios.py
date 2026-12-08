"""Escenarios "¿qué pasaría si...?": el pronóstico del modelo más el desvío que hubo en un evento real.

Por qué así (análogo histórico) y no cambiando variables del modelo: el modelo final (lightgbm_afinado) no usa
variables externas. La ablación mostró que la lluvia y los eventos no mejoran la precisión, los bloqueos solo
ocurrieron un mes (2023-10) y LightGBM no los usa (importancia 0), y RONI y petróleo no existen en el
repositorio. Cambiar esas variables no movería el pronóstico, o lo movería sin sustento. Por eso no hay
escenarios de El Niño, sequía ni combustibles.

Método, para cada producto y evento:
    1. perfil_evento(): cuánto se apartó el precio de lo normal para esa época del año en cada mes del evento
       y el siguiente, medido desde el mes anterior al evento. "Lo normal" es la mediana del cambio en los
       mismos meses de los demás años.
    2. Ese desvío se aplica al pronóstico del modelo (precio y límites), mes a mes.

Revisión antes de mostrarlo (revisar()):
    dirección   un bloqueo o una tormenta deberían subir los precios. Si en un producto el desvío medido es
                una baja, no se aplica (se muestra el pronóstico normal y el motivo).
    señal       si el desvío del evento no es mayor que el que se ve en años normales (percentil 80), es
                indistinguible de la variación normal: se marca.
    magnitud    el cambio aplicado contra el cambio real que tuvo el precio en el evento; si es más de 3 veces,
                no se aplica.
Siempre con confianza "baja": hay pocos eventos en la historia y el efecto es una aproximación.

Este módulo solo importa la biblioteca estándar al cargarse: la API lo copia a su imagen.

Uso (desde la raíz del repositorio, con MLflow corriendo):
    python -m modelado.escenarios tomate bloqueos-2023 --horizonte 1
    python -m modelado.escenarios --revisar        # revisa todos los escenarios en todos los productos
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import date
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

# Los escenarios que se ofrecen: eventos de ingest/eventos.yml con suficientes precios y una dirección esperada
# clara (o ninguna, si el efecto puede ir hacia los dos lados).
ESCENARIOS = {
    "bloqueos-2023": {"nombre": "Bloqueos como en 2023", "direccion": 1,
                      "explicacion": "Bloqueos de carreteras en todo el país (octubre de 2023)."},
    "eta-iota-2020": {"nombre": "Tormentas como Eta e Iota (2020)", "direccion": 1,
                      "explicacion": "Dos tormentas seguidas con inundaciones (noviembre de 2020)."},
    "covid-2020": {"nombre": "Restricciones como en la pandemia (2020)", "direccion": 0,
                   "explicacion": "Toque de queda y restricciones de comercio (marzo a junio de 2020). "
                                  "Algunos precios subieron y otros bajaron."},
}
CONFIANZA = "baja"
ADVERTENCIA = ("Confianza baja: hay pocos eventos parecidos en la historia, así que el efecto es una "
               "aproximación de lo que pasó entonces, no una predicción.")
MIN_ANIOS_BASE = 3          # años con datos para estimar "lo normal"; con menos, lo normal = sin cambio
PERCENTIL_SENAL = 0.80
MAX_RAZON_HISTORIA = 3.0
CAMPOS = ["producto", "escenario", "nombre", "horizonte", "mes", "base", "con_escenario", "diferencia_q",
          "diferencia_pct", "confianza", "advertencia", "revision", "metodo"]


def _indice(f: date) -> int:
    return f.year * 12 + f.month - 1


def meses_afectados(inicio: date, fin: date) -> int:
    """Meses del evento más el siguiente (los precios tardan en volver)."""
    return _indice(fin) - _indice(inicio) + 2


def _desvios(serie: dict[int, float], t0: int, meses: int) -> list[float] | None:
    """Desvío contra lo normal de cada mes desde t0 (0.2 = 20 % más caro), o None sin precio en t0."""
    if t0 not in serie:
        return None
    perfil, previo = [], 0.0
    for k in range(1, meses + 1):
        if t0 + k not in serie:            # mes sin oferta: se mantiene el desvío anterior
            perfil.append(previo)
            continue
        observado = math.log(serie[t0 + k] / serie[t0])
        normales = [math.log(serie[a + k] / serie[a]) for a in range(t0 % 12, max(serie) + 1, 12)
                    if a != t0 and a in serie and a + k in serie]
        normal = statistics.median(normales) if len(normales) >= MIN_ANIOS_BASE else 0.0
        previo = round(math.exp(observado - normal) - 1, 4)
        perfil.append(previo)
    return perfil


def perfil_evento(historial: list[tuple[date, float]], inicio: date, fin: date) -> list[float] | None:
    """Desvío del precio frente a lo normal en cada mes afectado por el evento, medido desde el mes anterior
    (0.2 = 20 % más caro de lo normal). None si no hay precio del mes anterior al evento."""
    serie = {_indice(f): p for f, p in historial}
    return _desvios(serie, _indice(inicio) - 1, meses_afectados(inicio, fin))


def _mayor(valores: list[float]) -> float:
    return max(valores, key=abs) if valores else 0.0


def revisar(historial: list[tuple[date, float]], inicio: date, fin: date, direccion: int,
            perfil: list[float] | None = None) -> dict:
    """Dirección, señal y magnitud del efecto del evento en un producto. `mostrar` dice si se aplica."""
    perfil = perfil_evento(historial, inicio, fin) if perfil is None else perfil
    if not perfil:
        return {"direccion_esperada": direccion, "direccion_ok": None, "senal": None, "razon_vs_historia": None,
                "mostrar": False, "motivo": "no hay precios del producto antes del evento"}
    serie = {_indice(f): p for f, p in historial}
    t0, n = _indice(inicio) - 1, len(perfil)
    efecto = _mayor(perfil)
    # Señal: el desvío más grande del evento contra los de las mismas fechas en los demás años.
    otros = [abs(_mayor(d)) for a in range(t0 % 12, max(serie) + 1, 12) if a != t0
             and (d := _desvios(serie, a, n)) is not None]
    umbral = sorted(otros)[int(PERCENTIL_SENAL * (len(otros) - 1))] if len(otros) >= MIN_ANIOS_BASE else None
    senal = None if umbral is None else ("clara" if abs(efecto) > umbral else "dentro de la variación normal")
    # Magnitud: contra el cambio real del precio en el evento (sin quitar la temporada).
    reales = [serie[t0 + k] / serie[t0] - 1 for k in range(1, n + 1) if t0 + k in serie]
    real = _mayor(reales)
    razon = abs(efecto) / abs(real) if real else None
    direccion_ok = None if direccion == 0 else (efecto * direccion > 0 or efecto == 0)
    motivo = ""
    if direccion_ok is False:
        motivo = "en este producto el precio bajó durante el evento, contra lo esperado: no se aplica"
    elif razon is not None and razon > MAX_RAZON_HISTORIA:
        motivo = f"el efecto sería más de {MAX_RAZON_HISTORIA:.0f} veces el cambio real del evento: no se aplica"
    return {"direccion_esperada": direccion, "direccion_ok": direccion_ok, "senal": senal,
            "efecto_maximo_pct": round(efecto * 100, 1), "cambio_real_pct": round(real * 100, 1),
            "razon_vs_historia": None if razon is None else round(razon, 2),
            "mostrar": not motivo, "motivo": motivo or None}


def impacto_por_mes(perfil: list[float] | None, desde: int, meses: int) -> list[float]:
    """Impacto en cada mes del horizonte: el perfil empieza en el mes `desde` (1 = el primero)."""
    perfil = perfil or []
    return [perfil[j - desde + 1] if 0 <= j - desde + 1 < len(perfil) else 0.0 for j in range(meses)]


def metodo(nombre: str) -> str:
    return (f"Para cada producto se midió cuánto se apartó su precio de lo normal para esa época del año durante "
            f"«{nombre}» y el mes siguiente, y ese desvío se aplica al pronóstico del modelo. Muestra qué pasaría "
            "si se repitiera lo de entonces; no es una predicción de que vaya a pasar.")


def aplicar(producto: str, escenario: str, horizonte: int, base: dict, historial: list[tuple[date, float]],
            inicio: date, fin: date, mes: str) -> dict:
    """El resultado de pronosticar_escenario() a partir del pronóstico base de ese horizonte
    (dict con precio, lim_inf y lim_sup) y el historial de precios del producto."""
    info = ESCENARIOS[escenario]
    perfil = perfil_evento(historial, inicio, fin)
    rev = revisar(historial, inicio, fin, info["direccion"], perfil)
    i = impacto_por_mes(perfil, 1, horizonte)[horizonte - 1] if rev["mostrar"] else 0.0
    base = {k: float(base[k]) for k in ("precio", "lim_inf", "lim_sup")}
    con = {k: round(base[k] * (1 + i), 2) for k in ("precio", "lim_inf", "lim_sup")}
    return {"producto": producto, "escenario": escenario, "nombre": info["nombre"], "horizonte": horizonte,
            "mes": mes, "base": {k: round(base[k], 2) for k in ("precio", "lim_inf", "lim_sup")},
            "con_escenario": con, "diferencia_q": round(con["precio"] - round(base["precio"], 2), 2),
            "diferencia_pct": round(i * 100, 1), "confianza": CONFIANZA, "advertencia": ADVERTENCIA,
            "revision": rev, "metodo": metodo(info["nombre"])}


# ---------------------------------------------------------------------------
# pronosticar_escenario(), fuera de la API: con el champion de MLflow y el dataset
# ---------------------------------------------------------------------------

def eventos() -> dict[str, tuple[date, date]]:
    """Fechas de los eventos de ingest/eventos.yml."""
    import yaml

    datos = yaml.safe_load((RAIZ / "ingest" / "eventos.yml").read_text(encoding="utf-8"))["eventos"]
    def fecha(v):
        return v if isinstance(v, date) else date.fromisoformat(str(v))
    return {e["id"]: (fecha(e["inicio"]), fecha(e["fin"])) for e in datos}


def _historial(dataset, producto: str) -> list[tuple[date, float]]:
    """Precios reales del producto (sin los interpolados), como los guarda Postgres."""
    g = dataset[(dataset["producto_id"] == producto) & ~dataset["imputado"]].dropna(subset=["precio"])
    return [(f.date(), float(p)) for f, p in zip(g["fecha"], g["precio"])]


def pronosticar_escenario(producto: str, escenario: str, horizonte: int = 1, modelo=None, dataset=None) -> dict:
    """Pronóstico base del modelo champion, el del escenario y la diferencia en quetzales y en %.
    `modelo` (pyfunc) y `dataset` se cargan si no se dan."""
    import pandas as pd

    if escenario not in ESCENARIOS:
        raise ValueError(f"Escenario desconocido: {escenario}. Opciones: {list(ESCENARIOS)}")
    if dataset is None:
        from modelado import evaluacion as E
        dataset = E.cargar_dataset()
    if modelo is None:
        import mlflow

        from modelado import seguimiento
        from modelado.registrar import ALIAS, NOMBRE_MODELO
        seguimiento.configurar()
        modelo = mlflow.pyfunc.load_model(f"models:/{NOMBRE_MODELO}@{ALIAS}")
    p = pd.DataFrame(modelo.predict(pd.DataFrame({"producto_id": [producto] * horizonte,
                                                  "horizonte": list(range(1, horizonte + 1))})))
    if p.empty:
        raise ValueError(f"El modelo no pronostica {producto} a {horizonte} meses (baja confianza o horizonte "
                         "no evaluado)")
    fila = p.sort_values("fecha").iloc[horizonte - 1]
    inicio, fin = eventos()[escenario]
    return aplicar(producto, escenario, horizonte, fila[["precio", "lim_inf", "lim_sup"]].to_dict(),
                   _historial(dataset, producto), inicio, fin, f"{pd.Timestamp(fila['fecha']):%Y-%m}")


def revisar_todos(dataset=None):
    """Tabla con la revisión de cada escenario en cada producto del dataset."""
    import pandas as pd

    if dataset is None:
        from modelado import evaluacion as E
        dataset = E.cargar_dataset()
    ev = eventos()
    filas = []
    for esc, info in ESCENARIOS.items():
        inicio, fin = ev[esc]
        for producto in sorted(dataset["producto_id"].unique()):
            r = revisar(_historial(dataset, producto), inicio, fin, info["direccion"])
            filas.append({"escenario": esc, "producto": producto, **r})
    return pd.DataFrame(filas)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("producto", nargs="?")
    ap.add_argument("escenario", nargs="?", choices=list(ESCENARIOS))
    ap.add_argument("--horizonte", type=int, default=1)
    ap.add_argument("--revisar", action="store_true")
    args = ap.parse_args(argv)
    if args.revisar or not args.producto:
        t = revisar_todos()
        print(t.drop(columns=["direccion_esperada"]).to_string(index=False))
        return
    print(json.dumps(pronosticar_escenario(args.producto, args.escenario, args.horizonte), indent=2,
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
