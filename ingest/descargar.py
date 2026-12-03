"""Descarga el archivo vigente de precios mensuales del portal de datos abiertos del MAGA.

El nombre del archivo cambia cada mes ("... a octubre 2026 CSV.zip"), así que no
se puede usar una URL fija: se lee la página y se busca el enlace.
"""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin

import requests

PAGINA = "https://precios.maga.gob.gt/otros/datos-abiertos/"
CABECERAS = {"User-Agent": "PrecioAlertaGT/1.0 (proyecto academico; datos abiertos MAGA)"}


class _Enlaces(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.hrefs.append(href)


def buscar_enlace(html: str, base: str = PAGINA) -> str:
    """Devuelve la URL del ZIP en CSV de precios mensuales que aparece en la página."""
    p = _Enlaces()
    p.feed(html)
    candidatos = [
        urljoin(base, h) for h in p.hrefs
        if "precios mensuales" in unquote(h).lower() and unquote(h).lower().endswith("csv.zip")
    ]
    if not candidatos:
        raise RuntimeError(
            f"No encontré el enlace de precios mensuales en CSV en {base}. "
            "Puede que el MAGA haya cambiado la página: revísala en el navegador."
        )
    if len(set(candidatos)) > 1:
        raise RuntimeError(f"Encontré más de un archivo de precios mensuales: {sorted(set(candidatos))}")
    return candidatos[0]


def descargar(destino: Path, pagina: str = PAGINA, timeout: int = 60) -> Path:
    """Descarga el ZIP vigente a la carpeta destino y devuelve su ruta.
    Si ya existe un archivo con ese nombre, no lo vuelve a descargar."""
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    html = requests.get(pagina, headers=CABECERAS, timeout=timeout)
    html.raise_for_status()
    url = buscar_enlace(html.text, pagina)
    ruta = destino / Path(unquote(url)).name
    if ruta.exists() and ruta.stat().st_size > 0:
        print(f"Ya estaba descargado: {ruta.name}")
        return ruta
    print(f"Descargando {ruta.name} ...")
    parcial = ruta.with_suffix(ruta.suffix + ".parcial")
    with requests.get(url, headers=CABECERAS, timeout=timeout, stream=True) as r:
        r.raise_for_status()
        with open(parcial, "wb") as f:
            for bloque in r.iter_content(1 << 20):
                f.write(bloque)
    parcial.replace(ruta)  # solo queda con su nombre final si la descarga terminó
    return ruta
