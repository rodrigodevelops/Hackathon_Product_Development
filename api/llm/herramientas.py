"""Herramientas que puede usar el LLM. Llaman a api/servicios.py, así el chat da
los mismos números que los endpoints. Cada resultado queda registrado para
verificar después las cifras de la respuesta."""

from __future__ import annotations

import ast
import json
import operator
from datetime import date

from langchain_core.tools import StructuredTool

from contracts.esquemas import SolicitudEscenario

from api import escenarios, servicios
from api.db import Repositorio
from api.modelo import HORIZONTE_MAX, Pronosticador

_OPERADORES = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
               ast.Div: operator.truediv, ast.USub: operator.neg, ast.UAdd: operator.pos}


def evaluar(expresion: str) -> float:
    """Aritmética básica (+ - * / y paréntesis), sin eval()."""
    def _nodo(n):
        if isinstance(n, ast.Expression):
            return _nodo(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _OPERADORES:
            return _OPERADORES[type(n.op)](_nodo(n.left), _nodo(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPERADORES:
            return _OPERADORES[type(n.op)](_nodo(n.operand))
        raise ValueError("Solo se permiten números, + - * / y paréntesis")
    if len(expresion) > 200:
        raise ValueError("Expresión demasiado larga")
    return round(_nodo(ast.parse(expresion.replace(",", ""), mode="eval")), 4)


def tipo_de_pronostico(modelo: str) -> str:
    """El LLM no ve el nombre técnico del modelo (lo confundía): ve qué significa."""
    if modelo == "ingenuo":
        return "simple: repite el último precio real; el rango muestra cuánto suele variar"
    return "modelo entrenado con la historia de precios; el rango es su intervalo de confianza"


def _fuera_de_rango(**valores: tuple[float, float, float]) -> str:
    """Mensaje corto en español con los parámetros fuera de rango ('' si todo está bien),
    para que el LLM corrija la llamada en el siguiente paso."""
    return "; ".join(f"{nombre} debe estar entre {minimo:g} y {maximo:g} (recibí {valor:g})"
                     for nombre, (valor, minimo, maximo) in valores.items()
                     if not minimo <= valor <= maximo)


class Herramientas:
    """Crea las herramientas para una conversación y guarda lo que devolvieron."""

    def __init__(self, repo: Repositorio, modelo: Pronosticador) -> None:
        self.repo = repo
        self.modelo = modelo
        self.usadas: list[str] = []
        self.resultados: list = []

    def _registrar(self, nombre: str, resultado) -> str:
        self.usadas.append(nombre)
        self.resultados.append(resultado)
        return json.dumps(resultado, ensure_ascii=False)

    def listar_productos(self) -> str:
        """Lista los productos con datos: id, nombre, unidad y último mes con precio real.
        Úsala para saber qué id usar en las demás herramientas."""
        datos = [p.model_dump(include={"id", "nombre", "unidad", "ultimo_dato"})
                 for p in servicios.listar_productos(self.repo)]
        return self._registrar("listar_productos", datos)

    def consultar_historial(self, producto: str, desde: str | None = None,
                            hasta: str | None = None) -> str:
        """Precios reales mensuales de un producto (quetzales, al mayorista).
        producto: id de listar_productos. desde/hasta: meses AAAA-MM (opcionales;
        sin 'desde' devuelve los últimos 12 meses)."""
        try:
            inicio = date(int(desde[:4]), int(desde[5:7]), 1) if desde else None
            h = servicios.historial(self.repo, producto, inicio)
        except (servicios.NoEncontrado, ValueError) as e:
            return self._registrar("consultar_historial", {"error": str(e)})
        precios = [p.model_dump() for p in h.precios if not hasta or p.mes <= hasta]
        if not desde:
            precios = precios[-12:]
        return self._registrar("consultar_historial",
                               {"producto": producto, "unidad": h.unidad, "precios": precios})

    def consultar_pronostico(self, producto: str) -> str:
        """Pronóstico mensual completo de un producto (los 3 meses siguientes al último dato
        real), con su rango probable (lim_inf, lim_sup)."""
        # Siempre todo el horizonte: si el LLM pedía menos, concluía que no había más pronóstico.
        try:
            p = servicios.pronostico(self.repo, self.modelo, producto, HORIZONTE_MAX)
        except (servicios.NoEncontrado, servicios.SinDatosRecientes) as e:
            return self._registrar("consultar_pronostico", {"error": str(e)})
        datos = p.model_dump(exclude={"modelo"})
        datos["tipo_de_pronostico"] = tipo_de_pronostico(p.modelo)
        return self._registrar("consultar_pronostico", datos)

    def consultar_alertas(self, umbral_porcentaje: float = 10, meses: int = 3) -> str:
        """Alertas para el mes siguiente al último dato real: productos cuyo precio esperado sube al
        menos 'umbral_porcentaje' (con nivel 'alta' desde 20 %), y oportunidades de compra (bajas).
        Los productos de baja confianza nunca se alertan. umbral_porcentaje: en porcentaje, de 1 a 100
        (10 = alza de 10 % o más). meses: de 1 a 3 (la regla mira el primer mes)."""
        # En porcentaje porque así habla el usuario. Antes era una fracción (0.10) y un
        # "10" se recortaba en silencio a 100 %: respondía que no había alzas.
        errores = _fuera_de_rango(umbral_porcentaje=(umbral_porcentaje, 1, 100), meses=(meses, 1, HORIZONTE_MAX))
        if errores:
            return self._registrar("consultar_alertas", {"error": errores})
        a = servicios.alertas(self.repo, self.modelo, umbral_porcentaje / 100, int(meses))
        def limpia(x):
            return {**x.model_dump(exclude={"cambio", "modelo", "confianza", "tipo"}),
                    "cambio_porcentaje": round(x.cambio * 100, 1)}
        return self._registrar("consultar_alertas", {
            "umbral_porcentaje": umbral_porcentaje, "meses": a.meses, "regla": a.regla.descripcion,
            "alertas": [limpia(x) for x in a.alertas],
            "oportunidades_de_compra": [limpia(x) for x in a.oportunidades]})

    def listar_escenarios(self) -> str:
        """Eventos pasados que se pueden simular (bloqueos, tormentas, COVID...), con su id.
        Además existe el escenario 'personalizado' (un ajuste de precio que da el usuario)."""
        return self._registrar("listar_escenarios",
                               [e.model_dump(include={"id", "nombre", "inicio", "fin"})
                                for e in escenarios.listar(self.repo)])

    def simular_escenario(self, producto: str, escenario: str, ajuste_porcentaje: float | None = None,
                          duracion: int = 2, desde: int = 1) -> str:
        """Pronóstico de un producto si se repitiera un evento pasado, junto al normal.
        escenario: id de listar_escenarios, o 'personalizado'. Solo para 'personalizado':
        ajuste_porcentaje en porcentaje, de -90 a 300 (20 = 20 % más caro, -10 = 10 % más
        barato) y duracion en meses (1 a 3). desde: mes del pronóstico en que empieza (1 a 3)."""
        if escenario == escenarios.PERSONALIZADO and ajuste_porcentaje is None:
            return self._registrar("simular_escenario", {
                "error": "El escenario 'personalizado' necesita ajuste_porcentaje, por ejemplo 20 "
                         "para 20 % más caro"})
        errores = _fuera_de_rango(
            duracion=(duracion, 1, HORIZONTE_MAX), desde=(desde, 1, HORIZONTE_MAX),
            **({"ajuste_porcentaje": (ajuste_porcentaje, -90, 300)} if ajuste_porcentaje is not None else {}))
        if errores:
            return self._registrar("simular_escenario", {"error": errores})
        try:
            r = escenarios.simular(self.repo, self.modelo, SolicitudEscenario(
                escenario=escenario, productos=[producto], duracion=int(duracion), desde=int(desde),
                ajuste=ajuste_porcentaje / 100 if ajuste_porcentaje is not None else None))
        except (servicios.NoEncontrado, servicios.SinDatosRecientes) as e:
            return self._registrar("simular_escenario", {"error": str(e)})
        p = r.productos[0]
        datos = {"producto": p.producto, "unidad": p.unidad, "evento": r.escenario.nombre,
                 "metodo": r.metodo, "con_datos": p.con_datos,
                 "impacto_porcentaje": [round(i * 100, 1) for i in p.impacto],
                 "pronostico_normal": [x.model_dump() for x in p.base],
                 "pronostico_con_escenario": [x.model_dump() for x in p.escenario],
                 "tipo_de_pronostico": tipo_de_pronostico(p.modelo)}
        if r.advertencia:
            datos["advertencia"] = r.advertencia
        if p.revision is not None and not p.revision.mostrado:
            datos["no_se_aplica"] = p.revision.motivo
        elif p.revision is not None and p.revision.senal == "dentro de la variación normal":
            datos["nota"] = "el efecto del evento en este producto no se distingue de la variación de un año normal"
        return self._registrar("simular_escenario", datos)

    def calcular(self, expresion: str) -> str:
        """Calcula una operación aritmética, por ejemplo '5 * 450' o '(115.94 / 100.15 - 1) * 100'.
        Úsala para toda cuenta (totales, cambios porcentuales, presupuestos): no calcules de memoria."""
        try:
            return self._registrar("calcular", {"expresion": expresion, "resultado": evaluar(expresion)})
        except (ValueError, SyntaxError, ZeroDivisionError) as e:
            return self._registrar("calcular", {"error": str(e)})

    def como_langchain(self) -> list[StructuredTool]:
        return [StructuredTool.from_function(f) for f in (
            self.listar_productos, self.consultar_historial, self.consultar_pronostico,
            self.consultar_alertas, self.listar_escenarios, self.simular_escenario, self.calcular)]
