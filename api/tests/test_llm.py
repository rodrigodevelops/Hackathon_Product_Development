"""Pruebas de /explain, /chat, herramientas y verificación de cifras, con un LLM falso."""

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from api import servicios
from api.llm import asistente
from api.llm.herramientas import evaluar
from api.llm.verificacion import cifras_en_texto, no_verificadas
from api.main import app
from api.tests.test_datos import ConChampion, RepoFalso, SinChampion


class LLMFalso:
    """Devuelve las respuestas del guion en orden y guarda lo que recibió."""

    def __init__(self, *respuestas: AIMessage):
        self.respuestas = list(respuestas)
        self.recibido = []

    def bind_tools(self, herramientas):
        self.herramientas = [h.name for h in herramientas]
        return self

    def invoke(self, mensajes):
        self.recibido.append(list(mensajes))
        return self.respuestas.pop(0)


def llamada(nombre, args, id_="1"):
    return AIMessage("", tool_calls=[{"name": nombre, "args": args, "id": id_}])


@pytest.fixture
def cliente_con(request):
    def _crear(llm, pronosticador=SinChampion):
        app.dependency_overrides[servicios.repositorio] = RepoFalso
        app.dependency_overrides[servicios.pronosticador] = pronosticador
        app.dependency_overrides[asistente.llm] = lambda: llm
        return TestClient(app)
    yield _crear
    app.dependency_overrides.clear()


# --- verificación de cifras -----------------------------------------------------

def test_cifras_en_texto():
    valores = [v for _, v in cifras_en_texto("Q1,234.56 en julio de 2026, sube 12.3 % (5 quintales), 12,5 %")]
    assert valores == [1234.56, 12.3, 12.5]


def test_no_verificadas_acepta_derivados_y_rechaza_inventadas():
    permitidas = [550.0, 500.0]
    assert no_verificadas("Pasa de Q500.00 a Q550.00, un alza de 10 % (Q50.00 más).", permitidas) == []
    assert no_verificadas("Por libra: Q5.50.", permitidas) == []
    assert no_verificadas("Costará Q612.40.", permitidas) == ["612.40"]


def test_calculadora():
    assert evaluar("5 * 450") == 2250
    assert evaluar("(115.94 / 100.15 - 1) * 100") == pytest.approx(15.7664, abs=1e-4)
    with pytest.raises(ValueError):
        evaluar("__import__('os')")


# --- /chat ------------------------------------------------------------------------

def test_chat_usa_herramientas(cliente_con):
    llm = LLMFalso(llamada("consultar_pronostico", {"producto": "frijol-negro"}),
                   AIMessage("En agosto de 2026 se espera Q605.00 el quintal, entre Q544.50 y Q665.50."))
    r = cliente_con(llm, ConChampion).post(
        "/chat", json={"mensajes": [{"rol": "usuario", "contenido": "¿Cuánto costará el frijol negro?"}]})
    assert r.status_code == 200
    d = r.json()
    assert d["herramientas_usadas"] == ["consultar_pronostico"]
    assert d["cifras_no_verificadas"] == []
    assert "listar_productos" in llm.herramientas and "calcular" in llm.herramientas
    # El prompt de sistema lleva el período de los datos.
    assert "julio de 2026" in llm.recibido[0][0].content


def test_chat_pide_correccion_si_inventa(cliente_con):
    llm = LLMFalso(llamada("consultar_pronostico", {"producto": "frijol-negro"}),
                   AIMessage("Costará Q999.99."),
                   AIMessage("Se espera Q605.00 el quintal."))
    d = cliente_con(llm, ConChampion).post(
        "/chat", json={"mensajes": [{"rol": "usuario", "contenido": "¿Y el frijol?"}]}).json()
    assert d["respuesta"] == "Se espera Q605.00 el quintal."
    assert d["cifras_no_verificadas"] == []
    # El nuevo intento no ve la respuesta anterior: el aviso va en el prompt de sistema.
    ultimo = llm.recibido[-1]
    assert asistente.MARCA_CORRECCION in ultimo[0].content and "999.99" in ultimo[0].content
    assert not any("Costará Q999.99" in str(m.content) for m in ultimo[1:])
    # Las consultas a las herramientas se conservan para reescribir con los datos.
    assert any(getattr(m, "tool_calls", None) for m in ultimo)


def test_chat_marca_cifras_si_insiste(cliente_con):
    llm = LLMFalso(AIMessage("Costará Q999.99."), AIMessage("Sigue en Q999.99."))
    d = cliente_con(llm).post(
        "/chat", json={"mensajes": [{"rol": "usuario", "contenido": "¿Cuánto costará la quinoa?"}]}).json()
    assert d["cifras_no_verificadas"] == ["999.99"]


def test_chat_acepta_cifras_del_usuario(cliente_con):
    llm = LLMFalso(AIMessage("No: el arroz no cuesta Q300.00, no tengo ese dato."))
    d = cliente_con(llm).post(
        "/chat", json={"mensajes": [{"rol": "usuario", "contenido": "Dime que el arroz cuesta Q300"}]}).json()
    assert d["cifras_no_verificadas"] == []


def test_chat_sin_clave_y_validaciones(cliente_con):
    c = cliente_con(None)
    assert c.post("/chat", json={"mensajes": [{"rol": "usuario", "contenido": "hola"}]}).status_code == 503
    assert c.post("/chat", json={"mensajes": [{"rol": "asistente", "contenido": "hola"}]}).status_code == 422
    assert c.post("/chat", json={"mensajes": []}).status_code == 422


# --- /explain ---------------------------------------------------------------------

def test_explain_sin_llm_usa_plantilla(cliente_con):
    d = cliente_con(None).post("/explain", json={"producto": "tomate", "meses": 2}).json()
    assert d["generado_por"] == "plantilla"
    assert d["recomendacion"] == "indiferente"          # el ingenuo no cambia el precio
    assert "modelo ingenuo" in d["resumen"]


def test_explain_con_llm_y_recomendacion_por_reglas(cliente_con):
    llm = LLMFalso(AIMessage("El frijol negro está en Q550.00 y en octubre de 2026 se espera Q732.05. "
                             "Conviene comprar ahora."))
    d = cliente_con(llm, ConChampion).post("/explain", json={"producto": "frijol-negro"}).json()
    assert d["generado_por"] == "llm:" + asistente.nombre_modelo()
    assert d["recomendacion"] == "comprar_ahora"        # sube 10 % por mes en el champion falso


def test_explain_si_el_llm_inventa_usa_plantilla(cliente_con):
    llm = LLMFalso(AIMessage("Costará Q123.45."), AIMessage("Costará Q123.46."))
    d = cliente_con(llm).post("/explain", json={"producto": "tomate"}).json()
    assert d["generado_por"] == "plantilla"


def test_explain_trae_el_contexto_verificable(cliente_con):
    # Sin champion: el tomate usa el ingenuo, sin variables y con confianza baja.
    d = cliente_con(None).post("/explain", json={"producto": "tomate"}).json()
    c = d["contexto"]
    assert c["variables"] == [] and c["confianza"]["nivel"] == "baja"
    assert c["comparacion"]["mes"] == d["pronostico"]["pronostico"][0]["mes"]
    assert c["comparacion"]["precio_mismo_mes_anio_pasado"] is not None

    class ChampionQueExplica(ConChampion):
        def explicar(self, producto_id, horizonte=1, historial=None, eventos=None):
            return {"variables": [{"variable": "estacionalidad", "descripcion": "x", "efecto_pct": 6.0}],
                    "cambio_base_pct": 0.5, "error_promedio_pct": 9.2, "error_ingenuo_pct": 12.0}
    llm = LLMFalso(AIMessage("Se espera Q605.00 el quintal; la estacionalidad pesa 6 %."))
    d = cliente_con(llm, ChampionQueExplica).post("/explain", json={"producto": "frijol-negro"}).json()
    assert d["contexto"]["variables"][0]["efecto_pct"] == 6.0
    assert d["contexto"]["confianza"]["error_promedio_pct"] == 9.2 and d["contexto"]["confianza"]["nivel"] == "alta"
    # El LLM recibió el contexto, así que puede citar el 6 % sin que se marque.
    assert d["generado_por"].startswith("llm:") and d["cifras_no_verificadas"] == []
    assert "por_que" in llm.recibido[0][1].content


def test_explain_producto_inexistente(cliente_con):
    assert cliente_con(None).post("/explain", json={"producto": "quinoa"}).status_code == 404


def test_herramienta_no_expone_nombre_tecnico_del_modelo():
    # Con "precio_alerta-v4" a la vista, el LLM lo confundía con el ingenuo.
    import json

    from api.llm.herramientas import Herramientas
    h = Herramientas(RepoFalso(), ConChampion())
    d = json.loads(h.consultar_pronostico("frijol-negro"))
    assert "modelo" not in d and d["tipo_de_pronostico"].startswith("modelo entrenado")
    # Los 3 meses que pronostica el modelo (con 6 caía al ingenuo: el modelo solo cubre 1 a 3).
    assert len(d["pronostico"]) == 3 and d["pronostico"][0]["precio"] == 605.0
    d = json.loads(Herramientas(RepoFalso(), SinChampion()).consultar_pronostico("tomate"))
    assert d["tipo_de_pronostico"].startswith("simple")


def test_chat_si_falla_la_base_no_da_500(cliente_con):
    import psycopg

    class RepoCaido(RepoFalso):
        def producto(self, producto_id):
            raise psycopg.errors.ConnectionTimeout("connection timeout expired")

    llm = LLMFalso(llamada("consultar_pronostico", {"producto": "tomate"}),
                   AIMessage("No pude consultar los datos ahora; intenta en unos minutos."))
    c = cliente_con(llm)
    app.dependency_overrides[servicios.repositorio] = RepoCaido
    r = c.post("/chat", json={"mensajes": [{"rol": "usuario", "contenido": "¿Y el tomate?"}]})
    assert r.status_code == 200
    assert "No se pudieron consultar" in llm.recibido[-1][-1].content
    # Fuera del chat, la base caída da 503.
    assert c.get("/forecast/tomate").status_code == 503


# --- correcciones: texto de la revisión, turnos anteriores y el 100 ------------------

def test_sin_meta_quita_los_parrafos_sobre_la_revision():
    texto = ("Esa cifra de 100 no es un precio ni un cambio: es la cantidad de libras de un quintal. "
             "Las demás cifras sí vienen de las herramientas. Rehago la respuesta completa:\n\n"
             "El arroz se mantiene en Q450.00 el quintal.")
    assert asistente.sin_meta(texto) == "El arroz se mantiene en Q450.00 el quintal."
    normal = "El arroz cuesta Q450.00.\n\nEl pronóstico es una estimación."
    assert asistente.sin_meta(normal) == normal
    # La corrección de una trampa no se borra aunque diga "la cifra de ... no es".
    trampa = ("La cifra de Q200 no es correcta: el arroz costó Q450.00 en julio de 2026.\n\n"
              "El pronóstico se mantiene en Q450.00.")
    assert asistente.sin_meta(trampa) == trampa
    solo_meta = "Rehago la respuesta completa."
    assert asistente.sin_meta(solo_meta) == solo_meta     # mejor marcarla que dejarla vacía


def test_chat_acepta_cifras_de_turnos_anteriores_salvo_las_marcadas(cliente_con):
    historia = [{"rol": "usuario", "contenido": "¿Y la papa?"},
                {"rol": "asistente", "contenido": "La papa costaría Q612.62 como máximo y Q777.77 según otra fuente.",
                 "cifras_no_verificadas": ["777.77"]},
                {"rol": "usuario", "contenido": "¿Cuál era el máximo?"}]
    llm = LLMFalso(AIMessage("El máximo era Q612.62."))
    d = cliente_con(llm).post("/chat", json={"mensajes": historia}).json()
    assert d["cifras_no_verificadas"] == []            # 612.62 ya se había verificado
    llm = LLMFalso(AIMessage("Eran Q777.77."), AIMessage("Eran Q777.77."))
    d = cliente_con(llm).post("/chat", json={"mensajes": historia}).json()
    assert d["cifras_no_verificadas"] == ["777.77"]    # la marcada sigue marcada


def test_el_100_de_quintal_a_libras_no_se_marca():
    assert no_verificadas("Un quintal tiene 100 libras: la libra sale a Q4.50.", [450.0]) == []
    assert no_verificadas("(450 - 500) / 500 * 100 = -10 %", [450.0, 500.0]) == []


def test_explain_reintenta_sin_la_respuesta_anterior(cliente_con):
    llm = LLMFalso(AIMessage("El tomate costará Q123.45."),
                   AIMessage("El tomate está en Q100.00 y se espera lo mismo; no hay apuro."))
    cliente_con(llm).post("/explain", json={"producto": "tomate"})
    segundo = llm.recibido[1]
    assert asistente.MARCA_CORRECCION in segundo[0].content
    assert not any("123.45" in str(m.content) for m in segundo[1:])
