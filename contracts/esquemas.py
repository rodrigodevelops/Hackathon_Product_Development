"""Contrato 2: lo que devuelve la API (modelos de Pydantic compartidos).

La API los usa como response_model, así aparecen en /docs. Rutas en inglés,
campos en español. Los meses van como texto "AAAA-MM".
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MES = r"^\d{4}-(0[1-9]|1[0-2])$"


class Producto(BaseModel):
    id: str = Field(examples=["frijol-negro"])
    nombre: str = Field(description="Nombre tal como lo publica el MAGA",
                        examples=["Frijol negro, de primera"])
    grupo: str | None = Field(examples=["Granos básicos"])
    mercado: str = Field(examples=["La Terminal"])
    unidad: str = Field(examples=["Quintal"])
    ultimo_dato: str | None = Field(pattern=MES, description="Último mes con precio real")
    meses_con_dato: int


class PuntoPrecio(BaseModel):
    mes: str = Field(pattern=MES, examples=["2026-09"])
    precio: float = Field(description="Quetzales, precio al mayorista")


class Historial(BaseModel):
    producto: str
    unidad: str
    precios: list[PuntoPrecio]


class PuntoPronostico(BaseModel):
    mes: str = Field(pattern=MES, examples=["2026-10"])
    precio: float
    lim_inf: float = Field(description="Límite inferior del intervalo de confianza")
    lim_sup: float = Field(description="Límite superior del intervalo de confianza")


class Pronostico(BaseModel):
    producto: str = Field(examples=["frijol-negro"])
    unidad: str = Field(examples=["Quintal"])
    modelo: str = Field(description="'ingenuo' o el modelo de MLflow que lo generó",
                        examples=["precio_alerta-v3"])
    ultimo_dato_real: str = Field(pattern=MES, description="El pronóstico empieza el mes siguiente")
    ultimo_precio: float
    pronostico: list[PuntoPronostico]


class Alerta(BaseModel):
    producto: str
    nombre: str
    unidad: str
    mes: str = Field(pattern=MES, description="Mes con la mayor alza esperada")
    precio_actual: float = Field(description="Último precio real")
    precio_esperado: float
    cambio: float = Field(description="Cambio relativo: 0.12 = 12 % más caro")
    modelo: str


class Alertas(BaseModel):
    umbral: float
    meses: int
    alertas: list[Alerta] = Field(description="Ordenadas de mayor a menor alza")


# --- LLM: /explain y /chat ---------------------------------------------------

class SolicitudExplicacion(BaseModel):
    producto: str = Field(examples=["tomate"])
    meses: int = Field(default=3, ge=1, le=6)


class Explicacion(BaseModel):
    producto: str
    recomendacion: Literal["comprar_ahora", "esperar", "indiferente"] = Field(
        description="Calculada con reglas sobre el pronóstico, no por el LLM")
    resumen: str = Field(description="Explicación en lenguaje sencillo")
    cifras_no_verificadas: list[str] = Field(
        default_factory=list,
        description="Cifras del texto que no salen de los datos; vacío si todo cuadra")
    generado_por: str = Field(description="'llm:<modelo>' o 'plantilla' si el LLM no está disponible")
    pronostico: Pronostico


class MensajeChat(BaseModel):
    rol: Literal["usuario", "asistente"]
    contenido: str = Field(min_length=1, max_length=2000)


class SolicitudChat(BaseModel):
    mensajes: list[MensajeChat] = Field(min_length=1, max_length=30,
                                        description="Historial; el último es la pregunta")


class RespuestaChat(BaseModel):
    respuesta: str
    herramientas_usadas: list[str]
    cifras_no_verificadas: list[str] = Field(default_factory=list)
    modelo: str
