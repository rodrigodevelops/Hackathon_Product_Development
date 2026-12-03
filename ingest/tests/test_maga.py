"""Pruebas de la limpieza del MAGA. No necesitan Postgres ni internet.

Correr desde la raíz del repositorio:  python -m pytest ingest
"""

import io
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from ingest import maga
from ingest.descargar import buscar_enlace

CSV = """Actor,Periodicidad,Mercado,Producto,Medida,Fecha,Moneda,Precio
Mayorista,Mensual,"La Terminal","Frijol negro, de primera","Quintal",2026-06-01,GTQ,520
Mayorista,Mensual,"La Terminal","Frijol negro, de primera","Quintal",2026-07-01,GTQ,525.004
Mayorista,Mensual,"La Terminal","Frijol negro, de primera","Quintal",2026-08-01,GTQ,
Mayorista,Mensual,"La Terminal","Cebolla seca, blanca","Quintal",2026-07-01,GTQ,400
Mayorista,Mensual,"La Terminal","Cebolla seca, blanca","Quintal",2026-07-01,GTQ,500
Mayorista,Mensual,"La Terminal","Maíz blanco, de primera","Quintal",2026-07-15,GTQ,200
Mayorista,Mensual,"La Terminal","Maíz blanco, de primera","Quintal",2026-05-01,GTQ,0
Mayorista,Mensual,"La Terminal","Maíz blanco, de primera","Quintal",no-es-fecha,GTQ,190
Detallista,Mensual,"La Terminal","Maíz blanco, de primera","Libra",2026-07-01,GTQ,2.5
Mayorista,Mensual,"La Terminal","Maíz blanco, de primera","Quintal",2026-04-01,USD,25
"""


@pytest.fixture
def crudo():
    return pd.read_csv(io.StringIO(CSV), dtype=str)


def test_limpieza_cumple_el_contrato(crudo):
    df, r = maga.limpiar(crudo)
    assert not df.duplicated(["mercado", "producto", "medida", "fecha"]).any()
    assert df["precio"].notna().all() and (df["precio"] > 0).all()
    assert (df["fecha"].dt.day == 1).all()
    assert r.filas_leidas == 10 and r.filas_limpias == 4


def test_cuenta_cada_motivo_de_descarte(crudo):
    _, r = maga.limpiar(crudo)
    assert r.sin_precio == 1
    assert r.precio_no_positivo == 1
    assert r.fecha_invalida == 1
    assert r.otro_actor_o_periodicidad == 1
    assert r.otra_moneda == 1
    assert r.duplicados_promediados == 1
    assert r.fecha_ajustada_a_dia_1 == 1
    assert r.filas_leidas == r.filas_limpias + r.filas_descartadas


def test_duplicados_se_promedian_y_precio_se_redondea(crudo):
    df, r = maga.limpiar(crudo)
    cebolla = df[df["producto"] == "Cebolla seca, blanca"]
    assert cebolla["precio"].tolist() == [450.0]
    assert r.series_con_duplicados == ["La Terminal | Cebolla seca, blanca | Quintal"]
    assert df.loc[df["fecha"] == "2026-07-01", "precio"].max() == 525.0


def test_falta_una_columna(crudo):
    with pytest.raises(ValueError, match="Precio"):
        maga.limpiar(crudo.drop(columns=["Precio"]))


def test_lee_csv_dentro_de_zip(tmp_path: Path):
    ruta = tmp_path / "datos.zip"
    with zipfile.ZipFile(ruta, "w") as z:
        z.writestr("Precios mensuales.csv", "﻿" + CSV)  # el MAGA a veces incluye BOM
        z.writestr("LEAME-CSV.txt", "texto")
    assert list(maga.leer_archivo(ruta).columns) == maga.COLUMNAS


def test_slug_e_id_automatico():
    assert maga.slug("Maíz blanco, de primera") == "maiz-blanco-de-primera"
    assert maga.id_automatico("La Terminal", "Güisquil mediano", "Ciento (40.2 kg)") == \
        "la-terminal--guisquil-mediano--ciento-40-2-kg"


def _config(tmp_path, texto):
    ruta = tmp_path / "productos.yml"
    ruta.write_text(texto, encoding="utf-8")
    return maga.leer_config(ruta)


def test_catalogo_activa_solo_lo_configurado(crudo, tmp_path):
    df, _ = maga.limpiar(crudo)
    cfg = _config(tmp_path, """
productos:
  - {id: frijol-negro, grupo: Granos básicos, mercado: La Terminal, producto: "Frijol negro, de primera", medida: Quintal}
""")
    cat = maga.catalogo(df, cfg)
    assert len(cat) == 3
    assert cat.loc[cat["activo"], "id"].tolist() == ["frijol-negro"]
    assert "la-terminal--maiz-blanco-de-primera--quintal" in cat["id"].tolist()


def test_serie_mal_escrita_en_config_falla(crudo, tmp_path):
    df, _ = maga.limpiar(crudo)
    cfg = _config(tmp_path, """
productos:
  - {id: frijol-negro, mercado: La Terminal, producto: "Frijol negro de primera", medida: Quintal}
""")
    with pytest.raises(ValueError, match="no existen en el archivo"):
        maga.catalogo(df, cfg)


@pytest.mark.parametrize("ids", [["Frijol_Negro"], ["frijol", "frijol"]])
def test_config_rechaza_ids_malos_o_repetidos(tmp_path, ids):
    filas = "\n".join(
        f'  - {{id: {i}, mercado: M, producto: "P{n}", medida: Q}}' for n, i in enumerate(ids)
    )
    with pytest.raises(ValueError):
        _config(tmp_path, "productos:\n" + filas)


def test_productos_yml_del_repo_es_valido():
    cfg = maga.leer_config(Path(__file__).resolve().parents[1] / "productos.yml")
    assert len(cfg) >= 1


def test_busca_el_enlace_del_mes_vigente():
    html = """
    <a href="https://precios.maga.gob.gt/archivos/datos-abiertos/Precios%20mensuales%20de%20diversos%20productos%20agr%c3%adcolas%20en%20Guatemala%20a%20octubre%202026%20CSV.zip">CSV</a>
    <a href="https://precios.maga.gob.gt/archivos/datos-abiertos/Precios%20mensuales%20de%20diversos%20productos%20agr%c3%adcolas%20en%20Guatemala%20a%20octubre%202026%20JSON.zip">JSON</a>
    <a href="/otros/contacto/">Contacto</a>
    """
    assert buscar_enlace(html).endswith("octubre%202026%20CSV.zip")


def test_avisa_si_el_maga_cambia_la_pagina():
    with pytest.raises(RuntimeError, match="No encontré"):
        buscar_enlace("<a href='/otra-cosa.pdf'>x</a>")
