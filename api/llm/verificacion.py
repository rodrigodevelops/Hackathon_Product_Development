"""Verifica que cada cifra de una respuesta del LLM salga de los datos.

Se aceptan: los números que devolvieron las herramientas, los que escribió el
usuario, los resultados de la calculadora, las cifras ya verificadas de las
respuestas anteriores del asistente, el 100 (libras por quintal y porcentajes) y
lo que se deriva directamente de todo eso (cambios porcentuales y diferencias
entre dos precios, precio por libra).
Los años, los días del mes y los números pequeños (cantidades, meses) no se
revisan: no son cifras de precios.
"""

from __future__ import annotations

import json
import re
from itertools import permutations

# Cifras como Q1,234.56 · 1234.5 · 12.3 % · -10% · 12,5 % (coma decimal).
_NUMERO = re.compile(r"(?<![\w.,])[-−+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.,])[-−+]?\d+(?:[.,]\d+)?")
# "Q1,234.56": la Q de quetzal va pegada a la cifra; se separa antes de buscar.
_QUETZAL = re.compile(r"Q(?=[-−]?\d)")
# Por debajo de esto se considera cantidad, mes u horizonte, no un precio.
_PEQUENO = 31
_TOLERANCIA_ABS = 0.011
_TOLERANCIA_REL = 0.005
# Siempre permitidas: 1 quintal = 100 libras, y el "× 100" de los porcentajes.
CONSTANTES = (100.0,)


def _a_float(texto: str) -> float | None:
    t = texto.replace("−", "-").replace("+", "")
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", t):
        t = t.replace(",", "")
    else:
        t = t.replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return None


def cifras_en_texto(texto: str) -> list[tuple[str, float]]:
    """(texto original, valor) de cada número del texto, sin años ni números pequeños."""
    salida = []
    for m in _NUMERO.finditer(_QUETZAL.sub(" ", texto)):
        valor = _a_float(m.group())
        if valor is None:
            continue
        if abs(valor) <= _PEQUENO and float(valor).is_integer():
            continue
        if float(valor).is_integer() and 1990 <= valor <= 2100:
            continue  # año
        salida.append((m.group().strip(), valor))
    return salida


def numeros_en_json(obj) -> list[float]:
    """Todos los números de una respuesta de herramienta (dict, lista o texto JSON)."""
    if isinstance(obj, str):
        try:
            obj = json.loads(obj)
        except ValueError:
            return [v for _, v in cifras_en_texto(obj)]
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in numeros_en_json(v)]
    if isinstance(obj, list):
        return [n for v in obj for n in numeros_en_json(v)]
    return []


def _derivados(base: list[float]) -> set[float]:
    """Cifras que se obtienen directamente de las permitidas."""
    unicos = sorted({abs(x) for x in base if x})
    out = set(unicos)
    # Cambios y diferencias entre dos valores (pocos valores: el costo es bajo).
    precios = [x for x in unicos if x > _PEQUENO][:200]
    for a, b in permutations(precios, 2):
        out.add(abs(a - b))
        cambio = abs(a / b - 1)
        out.add(cambio * 100)   # 12.3 (%)
        out.add(cambio)         # 0.123
    for x in unicos:
        out.add(x / 100)        # precio por libra (1 quintal = 100 libras)
        out.add(x * 100)        # 0.123 -> 12.3 %
    return out


def no_verificadas(texto: str, permitidas: list[float]) -> list[str]:
    """Cifras del texto que no coinciden con ninguna permitida ni derivada."""
    candidatos = _derivados(list(permitidas) + list(CONSTANTES))
    faltan = []
    for original, valor in cifras_en_texto(texto):
        v = abs(valor)
        if not any(abs(v - c) <= max(_TOLERANCIA_ABS, c * _TOLERANCIA_REL) for c in candidatos):
            faltan.append(original)
    return faltan
