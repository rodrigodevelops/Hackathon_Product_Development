"""Contrato 2: lo que devuelve la API (modelos de Pydantic compartidos).

La API los usa como response_model, así aparecen en /docs. Rutas en inglés,
campos en español. Los meses van como texto "AAAA-MM".
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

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
    cifras_no_verificadas: list[str] = Field(
        default_factory=list,
        description="Solo en mensajes del asistente: las cifras que se marcaron al responder. "
                    "Las demás cifras de esa respuesta se aceptan en los turnos siguientes.")


class SolicitudChat(BaseModel):
    mensajes: list[MensajeChat] = Field(min_length=1, max_length=30,
                                        description="Historial; el último es la pregunta")


class RespuestaChat(BaseModel):
    respuesta: str
    herramientas_usadas: list[str]
    cifras_no_verificadas: list[str] = Field(default_factory=list)
    modelo: str


# --- Escenarios y menú: /scenarios, /scenario y /menu ---------------------------

class Escenario(BaseModel):
    id: str = Field(examples=["bloqueos-2023"], description="id del evento o 'personalizado'")
    nombre: str = Field(examples=["Paro nacional y bloqueos de carreteras"])
    tipo: str = Field(description="clima | social | sanitario | economico | personalizado")
    descripcion: str | None = None
    inicio: str | None = Field(default=None, pattern=MES, description="Primer mes del evento")
    fin: str | None = Field(default=None, pattern=MES, description="Último mes del evento")
    meses_afectados: int = Field(description="Meses en que el escenario cambia el pronóstico")


class ParametrosEscenario(BaseModel):
    """Qué escenario aplicar. Un evento repite el desvío que tuvo cada producto en
    ese evento; 'personalizado' aplica el mismo ajuste a todos."""
    escenario: str | None = Field(default=None, examples=["bloqueos-2023"],
                                  description="id de /scenarios o 'personalizado'")
    ajuste: float | None = Field(default=None, ge=-0.9, le=3.0,
                                 description="Solo 'personalizado': 0.20 = 20 % más caro")
    duracion: int = Field(default=2, ge=1, le=6,
                          description="Solo 'personalizado': meses que dura el ajuste")
    desde: int = Field(default=1, ge=1, le=6,
                       description="Mes del pronóstico en que empieza (1 = el primero)")

    @model_validator(mode="after")
    def _ajuste_si_personalizado(self):
        if self.escenario == "personalizado" and self.ajuste is None:
            raise ValueError("El escenario 'personalizado' necesita 'ajuste'")
        if self.desde > getattr(self, "meses", 6):
            raise ValueError("'desde' no puede ser mayor que 'meses'")
        return self


class SolicitudEscenario(ParametrosEscenario):
    escenario: str = Field(examples=["bloqueos-2023"], description="id de /scenarios o 'personalizado'")
    productos: list[str] | None = Field(default=None, max_length=30,
                                        description="Vacío = todos los productos")
    meses: int = Field(default=6, ge=1, le=6)


class ImpactoProducto(BaseModel):
    producto: str
    nombre: str
    unidad: str
    modelo: str
    con_datos: bool = Field(description="False si no hay precios del producto en el evento: "
                                        "el escenario no lo cambia")
    impacto: list[float] = Field(description="Cambio frente al pronóstico normal, mes a mes "
                                             "(0.2 = 20 % más caro)")
    base: list[PuntoPronostico] = Field(description="Pronóstico normal")
    escenario: list[PuntoPronostico] = Field(description="Pronóstico con el escenario")
    mes_mayor_impacto: str | None = Field(default=None, pattern=MES)
    cambio_maximo: float = Field(description="El impacto de mayor tamaño, con su signo")


class ResultadoEscenario(BaseModel):
    escenario: Escenario
    metodo: str = Field(description="Cómo se calculó, en lenguaje sencillo")
    productos: list[ImpactoProducto]


class ItemMenu(BaseModel):
    producto: str = Field(examples=["frijol-negro"])
    cantidad: float = Field(gt=0, le=100_000, description="En la unidad del producto (quintal, caja...)")


class SolicitudMenu(ParametrosEscenario):
    items: list[ItemMenu] = Field(min_length=1, max_length=30)
    meses: int = Field(default=3, ge=1, le=6)


class CostoMes(BaseModel):
    mes: str = Field(pattern=MES)
    costo: float
    lim_inf: float = Field(description="Si todo sale al mínimo del rango")
    lim_sup: float = Field(description="Si todo sale al máximo del rango")


class LineaMenu(BaseModel):
    producto: str
    nombre: str
    unidad: str
    cantidad: float
    precio_actual: float = Field(description="Último precio real")
    costo_actual: float
    costos: list[CostoMes]


class CostoMenu(BaseModel):
    ultimo_dato_real: str = Field(pattern=MES)
    costo_actual: float = Field(description="Con los últimos precios reales")
    meses: list[CostoMes] = Field(description="Costo total esperado por mes")
    lineas: list[LineaMenu]
    escenario: Escenario | None = None


# --- Ingesta: /ingest ---------------------------------------------------------

EstadoIngesta = Literal["en_cola", "en_curso", "exitosa", "fallida"]


class TareaIngesta(BaseModel):
    tarea: str = Field(examples=["cargar_precios_maga"])
    estado: Literal["pendiente", "en_curso", "exitosa", "fallida", "omitida", "reintentando"]


class Ingesta(BaseModel):
    dag: str = Field(examples=["actualizar_datos"])
    ejecucion: str = Field(description="id de la ejecución en Airflow", examples=["api__20261206T150000"])
    estado: EstadoIngesta
    inicio: str | None = Field(default=None, description="Fecha y hora ISO en que empezó")
    fin: str | None = Field(default=None, description="Fecha y hora ISO en que terminó")
    ya_en_curso: bool = Field(default=False, description="True si ya había una ejecución activa "
                                                        "y no se lanzó otra")
    tareas: list[TareaIngesta] = Field(default_factory=list, description="En el orden del DAG")
