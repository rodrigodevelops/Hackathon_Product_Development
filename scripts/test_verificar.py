"""Pruebas del verificador. Correr: python -m pytest scripts"""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("verificar", Path(__file__).with_name("verificar.py"))
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def test_lee_ps_en_formato_lista_y_por_lineas():
    lista = '[{"Service":"db","State":"running","Health":"healthy","ExitCode":0}]'
    lineas = ('{"Service":"db","State":"running","Health":"healthy","ExitCode":0}\n'
              '{"Service":"airflow-init","State":"exited","Health":"","ExitCode":0}\n')
    assert v.leer_ps(lista) == {"db": {"estado": "running", "salud": "healthy", "codigo": 0}}
    assert set(v.leer_ps(lineas)) == {"db", "airflow-init"}
    assert v.leer_ps("") == {}


def test_env(tmp_path, capsys):
    ruta = tmp_path / ".env"
    ruta.write_text("# comentario\nPOSTGRES_USER=u\nPOSTGRES_PASSWORD=a@b\nPOSTGRES_DB=d\n"
                    "AIRFLOW_SECRET=cambia-este-secreto-por-uno-largo-y-aleatorio\n", encoding="utf-8")
    v.fallas.clear()
    v.revisar_env(v.leer_env(ruta))
    salida = capsys.readouterr().out
    assert any("caracteres" in f for f in v.fallas)
    assert "AIRFLOW_SECRET sigue con el valor de ejemplo" in salida
    assert "OPENROUTER_API_KEY" in salida
