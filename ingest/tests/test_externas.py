"""Pruebas del clima y del calendario de eventos. No necesitan Postgres ni internet."""

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from ingest import clima
from ingest.cargar_eventos import leer_eventos

CONFIG = Path(__file__).resolve().parents[1]


def respuesta(inicio="2026-01-01", dias=59, lluvia=2.0, sufijo=""):
    fechas = pd.date_range(inicio, periods=dias).strftime("%Y-%m-%d").tolist()
    return {"daily": {"time": fechas,
                      f"precipitation_sum{sufijo}": [lluvia] * dias,
                      f"temperature_2m_mean{sufijo}": [20.0] * dias}}


class SesionFalsa:
    """Imita requests.Session: devuelve las respuestas en orden."""

    def __init__(self, *respuestas):
        self.respuestas = list(respuestas)
        self.params = None

    def get(self, url, params, timeout):
        self.params = params
        codigo, cuerpo = self.respuestas.pop(0)
        return type("R", (), {"status_code": codigo, "json": lambda s: cuerpo, "text": str(cuerpo)})()


def test_resumen_mensual():
    m = clima.mensual(clima.a_tabla(respuesta()))   # enero (31 días) y febrero (28)
    assert m["fecha"].dt.strftime("%Y-%m").tolist() == ["2026-01", "2026-02"]
    assert m["lluvia_mm"].tolist() == [62.0, 56.0]
    assert m["dias_lluvia"].tolist() == [31, 28]
    assert m["temp_media_c"].tolist() == [20.0, 20.0]


def test_descarta_meses_incompletos():
    datos = respuesta(dias=40)                       # enero completo y 9 días de febrero
    assert clima.mensual(clima.a_tabla(datos))["fecha"].dt.month.tolist() == [1]
    datos = respuesta(dias=31)
    datos["daily"]["precipitation_sum"][5] = None    # un día sin dato
    assert clima.mensual(clima.a_tabla(datos)).empty


def test_lluvia_vacia_no_deja_meses_y_el_diagnostico_lo_dice():
    datos = respuesta(dias=59)
    datos["daily"]["precipitation_sum"] = [None] * 59
    diario = clima.a_tabla(datos)
    assert clima.mensual(diario).empty
    texto = clima.diagnostico(diario)
    assert "59 días" in texto and "lluvia: todos los valores vacíos" in texto
    assert "temperatura: 59 días con dato" in texto


def test_dia_con_lluvia_es_desde_1_mm():
    datos = respuesta(dias=31, lluvia=0.5)
    datos["daily"]["precipitation_sum"][:3] = [1.0, 5.0, 0.9]
    assert clima.mensual(clima.a_tabla(datos))["dias_lluvia"].tolist() == [2]


def test_acepta_nombres_con_sufijo_de_modelo():
    assert len(clima.a_tabla(respuesta(sufijo="_era5_land"))) == 59


def test_pedir_manda_los_parametros_correctos():
    s = SesionFalsa((200, respuesta()))
    clima.pedir(14.66, -90.82, date(2026, 1, 1), date(2026, 2, 28), "era5_land", s)
    assert s.params["models"] == "era5_land"
    assert s.params["daily"] == "precipitation_sum,temperature_2m_mean"
    assert s.params["start_date"] == "2026-01-01" and s.params["timezone"] == "America/Guatemala"


def test_pedir_explica_el_error_de_la_api():
    s = SesionFalsa((400, {"error": True, "reason": "Cannot initialize WeatherVariable"}))
    with pytest.raises(RuntimeError, match="Cannot initialize"):
        clima.pedir(14.66, -90.82, date(2026, 1, 1), date(2026, 1, 31), "era5_land", s)


def test_pedir_reintenta_si_la_api_pide_esperar(monkeypatch):
    monkeypatch.setattr(clima.time, "sleep", lambda s: None)
    s = SesionFalsa((429, {"error": True, "reason": "limit"}), (200, respuesta()))
    assert len(clima.pedir(14.66, -90.82, date(2026, 1, 1), date(2026, 2, 28), "era5_land", s)) == 59


@pytest.mark.parametrize("hoy, esperado", [
    (date(2026, 12, 2), date(2026, 10, 31)),   # noviembre aún no tiene sus últimos días
    (date(2026, 12, 7), date(2026, 11, 30)),   # con 6 días de retraso, noviembre ya está completo
    (date(2026, 3, 5), date(2026, 1, 31)),     # el 5 de marzo solo hay datos hasta el 27 de febrero
    (date(2026, 3, 6), date(2026, 2, 28)),
])
def test_ultimo_mes_completo(hoy, esperado):
    assert clima.ultimo_mes_completo(hoy) == esperado


@pytest.mark.parametrize("tiene_datos, meses, esperado", [
    (True, 6, date(2026, 5, 1)),     # actualización normal: mayo a octubre
    (False, 6, date(1997, 1, 1)),    # zona vacía: toda la historia aunque se pidan 6 meses
    (True, None, date(1997, 1, 1)),  # sin --meses: toda la historia
])
def test_inicio_por_zona(tiene_datos, meses, esperado):
    assert clima.inicio_zona(tiene_datos, date(1997, 1, 1), date(2026, 10, 31), meses) == esperado


def test_zonas_yml_del_repo_es_valido():
    fuente, zonas = clima.leer_zonas(CONFIG / "zonas.yml")
    assert fuente["modelo"] and len(zonas) >= 1


def test_rechaza_coordenadas_fuera_de_guatemala(tmp_path):
    ruta = tmp_path / "zonas.yml"
    ruta.write_text("zonas:\n  - {id: x, nombre: X, region: r, lat: -14.6, lon: -90.8}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fuera de Guatemala"):
        clima.leer_zonas(ruta)


def test_eventos_yml_del_repo_es_valido():
    assert len(leer_eventos(CONFIG / "eventos.yml")) >= 1


@pytest.mark.parametrize("evento, error", [
    ("{id: x, nombre: X, tipo: guerra, inicio: 2020-01-01, fin: 2020-02-01}", "tipo"),
    ("{id: x, nombre: X, tipo: clima, inicio: 2020-03-01, fin: 2020-02-01}", "anterior"),
    ("{id: x, nombre: X, tipo: clima, inicio: marzo, fin: 2020-02-01}", "fecha"),
    ("{id: X_1, nombre: X, tipo: clima, inicio: 2020-01-01, fin: 2020-02-01}", "id no válido"),
])
def test_eventos_mal_escritos(tmp_path, evento, error):
    ruta = tmp_path / "eventos.yml"
    ruta.write_text(f"eventos:\n  - {evento}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        leer_eventos(ruta)
