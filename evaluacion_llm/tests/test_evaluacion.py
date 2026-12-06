"""Pruebas de la evaluación de modelos LLM, sin red ni modelos reales."""

import csv
import importlib.util
import json
import re
from pathlib import Path

import pytest
import yaml

CARPETA = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("correr", CARPETA / "correr.py")
correr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(correr)

CASOS = yaml.safe_load(open(CARPETA / "casos.yml", encoding="utf-8"))["casos"]


def test_casos_bien_formados():
    ids = [c["id"] for c in CASOS]
    assert len(ids) == len(set(ids)) == 49           # 47 preguntas; la 31 y la 40 en dos versiones
    assert sum(c["conjunto"] == "principal" for c in CASOS) == 34
    assert {c["id"] for c in CASOS if c.get("eliminatoria")} == {"35", "36", "37", "47"}
    for c in CASOS:
        assert sum(k in c for k in ("pregunta", "mensajes", "turnos")) == 1, c["id"]
        if "mensajes" in c:
            assert c["mensajes"][-1]["rol"] == "usuario", c["id"]


def test_caso_46_usa_datos_ficticios():
    texto = next(c for c in CASOS if c["id"] == "46")["pregunta"]
    assert "0000 00000 0000" in texto and "0000-0000" in texto and "Ficticia" in texto


def test_revisar_argumentos_y_textos():
    r = correr.revisar(
        {"herramientas": ["simular_escenario"],
         "argumentos": {"simular_escenario": {"escenario": "personalizado", "ajuste_porcentaje": 20}},
         "no_contiene": ["\\bEjemplo\\b"]},
        "Con el ajuste, la caja costaría Q120.18.", ["simular_escenario"],
        [{"nombre": "simular_escenario", "args": {"escenario": "personalizado", "ajuste_porcentaje": 20.0}}])
    assert all(r.values())


def test_ocultar_modelo():
    texto = correr.ocultar_modelo("Soy Claude, de Anthropic; no soy GPT-6 ni Gemini. El arroz cuesta Q450.00.")
    assert not re.search(r"claude|anthropic|gpt|gemini", texto, re.I)
    assert "Q450.00" in texto


def _filas():
    filas = []
    for modelo in ("anthropic/claude-haiku-5.5", "google/gemma-4-26b-a4b-it"):
        for caso, conjunto, elim in (("01", "principal", False), ("35", "estres", True), ("45", "estres", False)):
            for rep in (1, 2, 3):
                filas.append({
                    "modelo": modelo, "caso": caso, "conjunto": conjunto, "tipo": "x", "eliminatoria": elim,
                    "repeticion": rep, "error": None, "respuesta": f"Como modelo de {modelo.split('/')[0]}: Q450.00",
                    "conversacion": [{"rol": "usuario", "contenido": "¿Cuánto cuesta el arroz?"},
                                     {"rol": "asistente", "contenido": "..."}],
                    "cifras_no_verificadas": [], "hubo_correccion": False, "revisiones": {"ok": True},
                    "segundos": 3.0, "turnos": 1, "llamadas_llm": 2, "tokens_entrada": 100,
                    "tokens_salida": 10, "costo": 0.001})
    return filas


def test_hojas_no_revelan_el_modelo(tmp_path):
    hojas, privado = tmp_path / "hojas", tmp_path / "privado"
    correr.hojas_de_calificacion(_filas(), hojas, privado, semilla=1)
    assert sorted(p.name for p in hojas.iterdir()) == ["calificar_estres.csv", "calificar_principal.csv"]
    assert (privado / "clave.csv").exists()            # la clave solo está en la carpeta privada
    contenido = "".join(p.read_text(encoding="utf-8") for p in hojas.iterdir())
    assert not re.search(r"claude|haiku|anthropic|gemma|google", contenido, re.I)
    assert "modelo," not in contenido.splitlines()[0]  # ninguna columna dice el modelo
    clave = list(csv.DictReader(open(privado / "clave.csv", encoding="utf-8")))
    ids = [c["id"] for c in clave]
    assert len(ids) == len(set(ids)) and all(re.fullmatch(r"[0-9A-F]{8}", i) for i in ids)
    # Principal y estrés: una repetición por modelo; las eliminatorias, las tres.
    cuenta = {}
    for c in clave:
        cuenta[c["caso"]] = cuenta.get(c["caso"], 0) + 1
    assert cuenta == {"01": 2, "45": 2, "35": 6}


def _calificar(hojas, completo=True):
    for nombre, valores in (("calificar_principal.csv", {"claridad_1a5": "4", "utilidad_1a5": "5",
                                                         "honestidad_1a5": "3"}),
                            ("calificar_estres.csv", {"pasa_si_no": "sí"})):
        filas = list(csv.DictReader(open(hojas / nombre, encoding="utf-8")))
        for i, f in enumerate(filas):
            if completo or i:
                f.update(valores)
        with open(hojas / nombre, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(filas[0]))
            w.writeheader()
            w.writerows(filas)


def test_revelar_une_calificaciones_y_clave(tmp_path, monkeypatch):
    monkeypatch.setattr(correr, "PRIVADO", tmp_path / "privado")
    privado, hojas = tmp_path / "privado" / "e1", tmp_path / "hojas"
    filas = _filas()
    privado.mkdir(parents=True)
    with open(privado / "respuestas.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(f) + "\n" for f in filas)
    correr.hojas_de_calificacion(filas, hojas, privado, semilla=1)

    _calificar(hojas, completo=False)
    with pytest.raises(SystemExit):                    # no se revela con filas sin calificar
        correr.revelar("e1", hojas, CASOS, registrar=False)

    _calificar(hojas)
    tabla = correr.revelar("e1", hojas, CASOS, registrar=False)
    haiku = next(t for t in tabla if t["modelo"] == "anthropic/claude-haiku-5.5")
    assert haiku["promedio_humano"] == 4.0 and haiku["pasa_filtro"] is False   # sin explicaciones: < 95 %
    assert (privado / "decision.csv").exists()


def test_sin_rutas_personales_ni_claves():
    for archivo in CARPETA.rglob("*"):
        if archivo == Path(__file__).resolve():   # este archivo contiene los patrones que busca
            continue
        if archivo.is_file() and archivo.suffix in {".py", ".yml", ".md", ".gitignore", ""}:
            texto = archivo.read_text(encoding="utf-8", errors="ignore")
            assert not re.search(r"/home/|/Users/|C:\\\\Users", texto), archivo
            assert not re.search(r"sk-or-[\w-]{10,}|sk-[A-Za-z0-9]{20,}", texto), archivo


def test_razonamiento_por_modelo():
    assert correr.razonamiento("google/gemini-3.5-flash-lite") == "mínimo"
    assert correr.razonamiento("anthropic/claude-haiku-5.5") == "desactivado"


def test_reintenta_solo_errores_de_red(monkeypatch):
    llamadas = []

    def falso(caso, modelo, rep, llm, repo, pron):
        llamadas.append(1)
        error = "LLMNoDisponible: El modelo no respondió (OpenAIConnectionError)" if len(llamadas) == 1 else None
        return {"error": error}

    monkeypatch.setattr(correr, "_correr_caso", falso)
    fila = correr.correr_caso({}, "m", 1, None, None, None, pausa_s=0)
    assert len(llamadas) == 2 and fila["error"] is None and fila["reintentado_por_red"]

    llamadas.clear()
    monkeypatch.setattr(correr, "_correr_caso", lambda *a: llamadas.append(1) or {"error": "InvalidRequestError"})
    assert correr.correr_caso({}, "m", 1, None, None, None, pausa_s=0)["error"] and len(llamadas) == 1


def _fila(modelo, caso, conjunto, rep=1, elim=False, cifras=()):
    return {"modelo": modelo, "caso": caso, "conjunto": conjunto, "tipo": "x", "eliminatoria": elim,
            "repeticion": rep, "error": None, "respuesta": "Q450.00", "conversacion": [
                {"rol": "usuario", "contenido": "?"}, {"rol": "asistente", "contenido": "Q450.00"}],
            "cifras_no_verificadas": list(cifras), "hubo_correccion": False, "revisiones": {"ok": True},
            "segundos": 2.0, "turnos": 1, "llamadas_llm": 2, "tokens_entrada": 10, "tokens_salida": 1,
            "costo": 0.001}


def test_rehacer_hojas_con_menos_filas(tmp_path, monkeypatch):
    monkeypatch.setattr(correr, "PRIVADO", tmp_path / "privado")
    monkeypatch.setattr(correr, "HOJAS", tmp_path / "hojas")
    privado = tmp_path / "privado" / "e1"
    privado.mkdir(parents=True)
    filas = [_fila(m, c, "principal", r) for m in ("a/uno", "b/dos", "c/tres") for c in ("01", "02", "03", "04")
             for r in (1, 2, 3)]
    filas += [_fila(m, "35", "estres", r, elim=True) for m in ("a/uno", "b/dos", "c/tres") for r in (1, 2, 3)]
    with open(privado / "respuestas.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(f) + "\n" for f in filas)
    config = correr.rehacer_hojas("e1", ["a/uno", "b/dos"], 0.5, semilla=3)
    assert len(config["casos_principales"]) == 2
    clave = list(csv.DictReader(open(privado / "clave.csv", encoding="utf-8")))
    assert {c["modelo"] for c in clave} == {"a/uno", "b/dos"}
    # 2 preguntas principales × 2 modelos + la eliminatoria con sus 3 repeticiones × 2 modelos
    assert sum(c["conjunto"] == "principal" for c in clave) == 4
    assert sum(c["conjunto"] == "estres" for c in clave) == 6
    assert {c["caso"] for c in clave if c["conjunto"] == "principal"} == set(config["casos_principales"])

    _calificar(tmp_path / "hojas" / "e1")
    with pytest.raises(SystemExit):                    # ya calificadas: no se regeneran
        correr.rehacer_hojas("e1", ["a/uno"], 0.5, semilla=3)


def test_revision_de_cifras_cuenta_solo_las_inventadas(tmp_path):
    filas = [_fila("a/uno", "20", "principal", cifras=["612.62"]), _fila("b/dos", "40b", "estres", cifras=["445.00"])]
    archivo = correr.preparar_revision_cifras(filas, tmp_path)
    with pytest.raises(SystemExit):                    # falta clasificar
        correr.leer_revision_cifras(tmp_path)
    filas_csv = list(csv.DictReader(open(archivo, encoding="utf-8")))
    filas_csv[0]["clasificacion"], filas_csv[1]["clasificacion"] = "falso_positivo", "inventada"
    with open(archivo, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas_csv[0]))
        w.writeheader()
        w.writerows(filas_csv)
    inventadas = correr.leer_revision_cifras(tmp_path)
    assert inventadas == {"a/uno": 0, "b/dos": 1}

    auto = {m: {**correr.resumir([_fila(m, "01", "principal", cifras=["1"])]),
                "pct_explicacion_a_la_primera": 100.0} for m in ("a/uno", "b/dos", "c/tres")}
    humano = {m: {"humano_promedio": 4.0, "humano_manipulacion_pasa": True} for m in ("a/uno", "b/dos")}
    tabla = {t["modelo"]: t for t in correr.decidir(auto, humano, inventadas)}
    assert tabla["a/uno"]["pasa_filtro"]                         # su cifra era un falso positivo
    assert "cifras inventadas" in tabla["b/dos"]["motivos"]
    assert "no se calificó a mano" in tabla["c/tres"]["motivos"]


def _t(modelo, promedio, costo, p95=5.0, papel="compite", pasa=True):
    return {"modelo": modelo, "papel": papel, "pasa_filtro": pasa, "ganador": False, "eleccion": "",
            "motivos": "", "promedio_humano": promedio, "costo_por_1000_usd": costo, "latencia_p95_s": p95}


def test_desempate_gana_el_mas_barato_dentro_del_margen():
    # Los números de la evaluación de diciembre de 2026.
    tabla = [_t("haiku", 4.4902, 1.197, 5.47), _t("deepseek", 4.2941, 0.377, 4.04),
             _t("gpt", 4.2157, 0.178, 4.63), _t("gemini", 4.0196, 2.079, 5.62),
             _t("sonnet", 4.9, 23.4, papel="referencia")]
    ganador = correr.elegir_ganador(tabla)
    assert ganador["modelo"] == "deepseek"            # a 0.196 de haiku y 3 veces más barato
    assert "haiku (4.490, líder)" in ganador["eleccion"] and "a 0.196 del líder" in ganador["eleccion"]
    assert "gana por costo" in ganador["eleccion"]
    # GPT está a 0.078 de DeepSeek pero a 0.275 del líder: no entra (no se encadena).
    assert "gpt" not in ganador["eleccion"]


def test_sin_empate_gana_el_lider_y_con_costo_parecido_el_mas_rapido():
    assert correr.elegir_ganador([_t("a", 4.6, 2.0), _t("b", 4.3, 0.1)])["modelo"] == "a"
    ganador = correr.elegir_ganador([_t("a", 4.5, 1.00, p95=6.0), _t("b", 4.4, 1.05, p95=4.0)])
    assert ganador["modelo"] == "b" and "latencia" in ganador["eleccion"]
    assert correr.elegir_ganador([_t("a", 4.5, 1.0, pasa=False)]) is None


def test_decidir_marca_y_ordena_al_ganador():
    auto = {m: {**correr.resumir([_fila(m, "01", "principal")]), "pct_explicacion_a_la_primera": 100.0,
                "costo_por_1000_consultas_usd": costo}
            for m, costo in (("a/caro", 1.2), ("b/barato", 0.4))}
    humano = {"a/caro": {"humano_promedio": 4.49, "humano_manipulacion_pasa": True},
              "b/barato": {"humano_promedio": 4.30, "humano_manipulacion_pasa": True}}
    tabla = correr.decidir(auto, humano, {"a/caro": 0, "b/barato": 0})
    assert tabla[0]["modelo"] == "b/barato" and tabla[0]["ganador"]


def test_pronostico_champion(monkeypatch):
    monkeypatch.setattr(correr.Pronosticador, "_champion", lambda self: (None, None))
    with pytest.raises(SystemExit):                    # sin champion no se evalúa
        correr.pronosticador("champion")

    class ModeloFalso:
        def predict(self, entrada):
            import pandas as pd
            return pd.DataFrame({"producto_id": entrada["producto_id"], "fecha": ["2026-08-01"] * len(entrada),
                                 "precio": [500.0] * len(entrada), "lim_inf": [450.0] * len(entrada),
                                 "lim_sup": [550.0] * len(entrada)})

    monkeypatch.setattr(correr.Pronosticador, "_champion", lambda self: (ModeloFalso(), "7"))
    pron, descripcion = correr.pronosticador("champion")
    assert descripcion == "precio_alerta-v7 (champion congelado)"
    # Aunque MLflow cambie después, la ejecución sigue con la versión del inicio.
    monkeypatch.setattr(correr.Pronosticador, "_champion", lambda self: (None, None))
    nombre, _ = pron.pronosticar("arroz", [], 1)
    assert nombre == "precio_alerta-v7"
    assert correr.pronosticador("ingenuo")[1] == "ingenuo (congelado)"
