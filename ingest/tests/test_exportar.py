"""Pruebas del exportador. Usan una conexión falsa: no necesitan Postgres."""

from datetime import date
from decimal import Decimal

from ingest.exportar import TABLAS, exportar, version_datos


class Columna:
    def __init__(self, nombre):
        self.name = nombre


class ConexionFalsa:
    """Imita psycopg: devuelve filas fijas según la tabla consultada."""

    def __init__(self, precio_papa=Decimal("150.00")):
        self.datos = {
            "productos": (["id", "mercado", "producto", "medida", "grupo", "activo"],
                          [("papa", "La Terminal", "Papa", "Quintal", "Vegetales", True),
                           ("otro", "CENMA", "Otro", "Libra", None, False)]),
            "precios": (["producto_id", "fecha", "precio"],
                        [("papa", date(2026, 6, 1), Decimal("140.50")),
                         ("papa", date(2026, 7, 1), precio_papa)]),
            "v_clima_region": (["region", "fecha", "lluvia_mm", "dias_lluvia", "temp_media_c", "zonas"],
                               [("altiplano", date(2026, 7, 1), Decimal("210.4"), Decimal("18.5"), Decimal("19.80"), 4)]),
            "clima_mensual": (["zona_id", "fecha", "lluvia_mm", "dias_lluvia", "temp_media_c"],
                              [("solola", date(2026, 7, 1), Decimal("250.1"), 20, Decimal("18.10"))]),
            "v_eventos_mes": (["evento_id", "tipo", "fecha"], [("bloqueos-2023", "social", date(2023, 10, 1))]),
        }

    def execute(self, sql):
        tabla = next(t for t in self.datos if f"FROM {t} " in sql + " ")
        columnas, filas = self.datos[tabla]
        return type("Cursor", (), {"description": [Columna(c) for c in columnas],
                                   "fetchall": lambda s: filas})()


def test_exporta_todos_los_archivos_y_el_manifiesto(tmp_path):
    m = exportar(ConexionFalsa(), tmp_path)
    assert set(m["archivos"]) == set(TABLAS)
    assert (tmp_path / "manifiesto.json").exists()
    assert m["series_activas"] == ["papa"]
    assert m["archivos"]["precios.csv"] | {"sha256": None} == {
        "filas": 2, "desde": "2026-06-01", "hasta": "2026-07-01", "sha256": None}
    assert (tmp_path / "precios.csv").read_text() == (
        "producto_id,fecha,precio\npapa,2026-06-01,140.50\npapa,2026-07-01,150.00\n")


def test_mismos_datos_misma_version_byte_por_byte(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    exportar(ConexionFalsa(), a)
    exportar(ConexionFalsa(), b)
    for nombre in list(TABLAS) + ["manifiesto.json"]:
        assert (a / nombre).read_bytes() == (b / nombre).read_bytes(), nombre
    assert version_datos(a) == version_datos(b)


def test_un_precio_distinto_cambia_la_version(tmp_path):
    exportar(ConexionFalsa(), tmp_path / "a")
    exportar(ConexionFalsa(precio_papa=Decimal("151.00")), tmp_path / "b")
    assert version_datos(tmp_path / "a") != version_datos(tmp_path / "b")
