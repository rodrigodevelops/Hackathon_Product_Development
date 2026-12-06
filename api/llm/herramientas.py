"""Herramientas que puede usar el LLM. Llaman a api/servicios.py, así el chat da
los mismos números que los endpoints. Cada resultado queda registrado para
verificar después las cifras de la respuesta."""

from __future__ import annotations

import ast
import json
import operator
from datetime import date

from langchain_core.tools import StructuredTool

from api import servicios
from api.db import Repositorio
from api.modelo import Pronosticador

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
        """Pronóstico mensual completo de un producto (los 6 meses siguientes al último dato
        real), con su rango probable (lim_inf, lim_sup)."""
        # Siempre los 6 meses: si el LLM pedía menos, concluía que no había más pronóstico.
        try:
            p = servicios.pronostico(self.repo, self.modelo, producto, 6)
        except servicios.NoEncontrado as e:
            return self._registrar("consultar_pronostico", {"error": str(e)})
        datos = p.model_dump(exclude={"modelo"})
        datos["tipo_de_pronostico"] = tipo_de_pronostico(p.modelo)
        return self._registrar("consultar_pronostico", datos)

    def consultar_alertas(self, umbral: float = 0.10, meses: int = 3) -> str:
        """Productos cuyo precio esperado sube al menos 'umbral' (0.10 = 10 %) en los
        próximos 'meses' (1 a 6), ordenados de mayor a menor alza."""
        a = servicios.alertas(self.repo, self.modelo, max(0.01, min(1.0, umbral)),
                              max(1, min(6, meses)))
        return self._registrar("consultar_alertas", a.model_dump())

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
            self.consultar_alertas, self.calcular)]
