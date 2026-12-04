"""Exporta de Postgres una foto de los datos limpios a data/procesado/.

Uso (desde la raíz del repositorio):
    python -m ingest.exportar

Es lo que se versiona con DVC y con lo que se entrena: así cada modelo en MLflow
se puede ligar a los datos exactos que usó (campo "version" de manifiesto.json).

La salida es determinista: con los mismos datos produce archivos idénticos,
byte por byte. Por eso no lleva la fecha de exportación ni nada que cambie solo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

# Sin importar ingest.db aquí: así version_datos() se puede usar sin tener
# instalado el driver de Postgres (el modelado solo lee archivos).
RAIZ = Path(__file__).resolve().parent.parent
DESTINO = RAIZ / "data" / "procesado"

# Cada archivo: consulta y orden fijo de filas (necesario para que sea determinista).
TABLAS = {
    "productos.csv": """
        SELECT id, mercado, producto, medida, grupo, activo
        FROM productos ORDER BY id""",
    "precios.csv": """
        SELECT producto_id, fecha, precio
        FROM precios ORDER BY producto_id, fecha""",
    "clima_region.csv": """
        SELECT region, fecha, lluvia_mm, dias_lluvia, temp_media_c, zonas
        FROM v_clima_region ORDER BY region, fecha""",
    "clima_zona.csv": """
        SELECT zona_id, fecha, lluvia_mm, dias_lluvia, temp_media_c
        FROM clima_mensual ORDER BY zona_id, fecha""",
    "eventos_mes.csv": """
        SELECT evento_id, tipo, fecha
        FROM v_eventos_mes ORDER BY fecha, evento_id""",
}


def sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def exportar(con, destino: Path = DESTINO) -> dict:
    destino.mkdir(parents=True, exist_ok=True)
    manifiesto = {"archivos": {}}
    for nombre, sql in TABLAS.items():
        cur = con.execute(sql)
        columnas = [c.name for c in cur.description]
        df = pd.DataFrame(cur.fetchall(), columns=columnas)
        ruta = destino / nombre
        # Formato fijo: fechas AAAA-MM-DD, decimales tal como vienen de Postgres, saltos de línea \n.
        df.to_csv(ruta, index=False, lineterminator="\n", date_format="%Y-%m-%d")
        info = {"filas": len(df), "sha256": sha256(ruta)}
        if "fecha" in df.columns and len(df):
            info["desde"] = str(min(df["fecha"]))
            info["hasta"] = str(max(df["fecha"]))
        manifiesto["archivos"][nombre] = info

    # Versión de los datos: huella combinada de todos los archivos.
    combinado = "".join(f"{n}:{i['sha256']}" for n, i in sorted(manifiesto["archivos"].items()))
    manifiesto["version"] = hashlib.sha256(combinado.encode()).hexdigest()[:12]
    manifiesto["series_activas"] = (
        pd.read_csv(destino / "productos.csv").query("activo")["id"].tolist()
    )
    (destino / "manifiesto.json").write_text(
        json.dumps(manifiesto, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifiesto


def version_datos(destino: Path = DESTINO) -> str:
    """Versión de los datos exportados. La persona 2 la registra en MLflow:
    mlflow.log_param("datos_version", version_datos())"""
    return json.loads((destino / "manifiesto.json").read_text(encoding="utf-8"))["version"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--destino", type=Path, default=DESTINO)
    args = ap.parse_args(argv)
    anterior = None
    if (args.destino / "manifiesto.json").exists():
        anterior = version_datos(args.destino)

    from ingest.db import asegurar_esquema, conectar

    with conectar() as con:
        asegurar_esquema(con)
        m = exportar(con, args.destino)

    for nombre, info in m["archivos"].items():
        rango = f"  {info['desde']} a {info['hasta']}" if "desde" in info else ""
        print(f"  {nombre:<17} {info['filas']:>7,} filas{rango}")
    print(f"\nVersión de los datos: {m['version']}", end="")
    if anterior == m["version"]:
        print("  (igual que la anterior: los datos no cambiaron)")
    elif anterior:
        print(f"  (antes: {anterior})")
    else:
        print()


if __name__ == "__main__":
    main()
