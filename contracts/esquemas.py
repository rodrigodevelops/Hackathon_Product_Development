"""Contrato 2: lo que devuelve la API (modelos de Pydantic compartidos).

La API los usa como response_model, así aparecen en /docs. Rutas en inglés,
campos en español. Los meses van como texto "AAAA-MM" (ISO 8601 de mes: los datos
son mensuales). Los precios van en quetzales por la unidad del producto (`unidad`).
El pronóstico llega hasta 3 meses (HORIZONTE_MAX): el modelo se evaluó a 1, 2 y 3.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

MES = r"^\d{4}-(0[1-9]|1[0-2])$"
HORIZONTE_MAX = 3
Confianza = Literal["normal", "baja"]
DESCRIPCION_CONFIANZA = ("'baja' si el modelo no le gana al ingenuo en este producto (se usa el ingenuo: "
                         "el último precio) o si no hay modelo; 'normal' si no")


class Producto(BaseModel):
    id: str = Field(examples=["frijol-negro"])
    nombre: str = Field(description="Nombre tal como lo publica el MAGA",
                        examples=["Frijol negro, de primera"])
    grupo: str | None = Field(examples=["Granos básicos"])
    mercado: str = Field(examples=["La Terminal"])
    unidad: str = Field(examples=["Quintal"])
    ultimo_dato: str | None = Field(pattern=MES, description="Último mes con precio real")
    meses_con_dato: int
    confianza: Confianza | None = Field(default=None, description=DESCRIPCION_CONFIANZA)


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
    confianza: Confianza | None = Field(default=None, description=DESCRIPCION_CONFIANZA)


class Alerta(BaseModel):
    producto: str
    nombre: str
    unidad: str
    mes: str = Field(pattern=MES, description="Mes pronosticado (el siguiente al último dato real)")
    precio_actual: float = Field(description="Último precio real")
    precio_esperado: float
    cambio: float = Field(description="Cambio relativo: 0.12 = 12 % más caro")
    modelo: str
    tipo: Literal["alza", "baja"] = Field(default="alza", description="'baja' = oportunidad de compra")
    nivel: Literal["alta", "media"] = Field(default="media",
                                            description="alta: cambio de 20 % o más; media: entre el umbral y 20 %")
    horizonte: int = Field(default=1, description="Meses después del último dato real")
    lim_inf: float | None = Field(default=None, description="Intervalo del pronóstico en ese mes")
    lim_sup: float | None = None
    confianza: Literal["normal", "baja"] = "normal"


class ReglaAlerta(BaseModel):
    """La regla con que se emiten las alertas y cómo le fue en el backtesting (modelado/alertas.json)."""
    umbral: float = Field(description="Alza (o baja) esperada mínima a 1 mes: 0.10 = 10 %")
    margen: float | None = Field(description="El intervalo no puede prever una baja (o alza) mayor que esto; "
                                             "None = sin esta condición")
    nivel_alto: float = Field(description="Desde este cambio, el nivel es 'alta'")
    horizonte: int
    descripcion: str
    precision: float | None = Field(default=None, description="De las alertas del backtesting, las que "
                                                              "subieron 10 % o más")
    sensibilidad: float | None = Field(default=None, description="De las alzas reales de 10 % o más, las "
                                                                 "que se alertaron")
    alertas_mes_promedio: float | None = None


class Alertas(BaseModel):
    umbral: float
    meses: int
    alertas: list[Alerta] = Field(description="Alzas, ordenadas de mayor a menor; vacía si no hay")
    oportunidades: list[Alerta] = Field(default_factory=list,
                                        description="Bajas (oportunidad de compra), de mayor a menor baja")
    regla: ReglaAlerta | None = None


# --- LLM: /explain y /chat ---------------------------------------------------

class SolicitudExplicacion(BaseModel):
    producto: str = Field(examples=["tomate"])
    meses: int = Field(default=3, ge=1, le=HORIZONTE_MAX)


class InfluenciaVariable(BaseModel):
    variable: str = Field(examples=["estacionalidad"])
    descripcion: str
    efecto_pct: float = Field(description="Cuánto movió el precio esperado, en %: importancia SHAP de "
                                          "LightGBM (6.0 = +6 %)")


class ComparacionHistorica(BaseModel):
    mes: str = Field(pattern=MES, description="Mes pronosticado")
    mes_anio_pasado: str = Field(pattern=MES)
    precio_mismo_mes_anio_pasado: float | None
    promedio_mismo_mes_3_anios: float | None
    anios_promedio: list[int]


class ConfianzaPronostico(BaseModel):
    nivel: Literal["alta", "media", "baja"]
    horizonte: int
    error_promedio_pct: float | None = Field(description="MAPE del backtesting en este producto y horizonte")
    error_ingenuo_pct: float | None = Field(description="El de repetir el último precio, como referencia")
    texto: str


class ContextoExplicacion(BaseModel):
    """Datos verificables para que el LLM explique el pronóstico del primer mes sin inventar."""
    horizonte: int
    variables: list[InfluenciaVariable] = Field(
        description="Las que más influyeron; vacía si se usa el modelo ingenuo")
    cambio_base_pct: float | None = Field(default=None, description="Cambio típico del modelo antes de "
                                                                    "ver las variables (SHAP)")
    comparacion: ComparacionHistorica
    confianza: ConfianzaPronostico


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
    contexto: ContextoExplicacion | None = Field(default=None, description="None si no se pudo armar")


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
    duracion: int = Field(default=2, ge=1, le=HORIZONTE_MAX,
                          description="Solo 'personalizado': meses que dura el ajuste")
    desde: int = Field(default=1, ge=1, le=HORIZONTE_MAX,
                       description="Mes del pronóstico en que empieza (1 = el primero)")

    @model_validator(mode="after")
    def _ajuste_si_personalizado(self):
        if self.escenario == "personalizado" and self.ajuste is None:
            raise ValueError("El escenario 'personalizado' necesita 'ajuste'")
        if self.desde > getattr(self, "meses", HORIZONTE_MAX):
            raise ValueError("'desde' no puede ser mayor que 'meses'")
        return self


class SolicitudEscenario(ParametrosEscenario):
    escenario: str = Field(examples=["bloqueos-2023"], description="id de /scenarios o 'personalizado'")
    productos: list[str] | None = Field(default=None, max_length=30,
                                        description="Vacío = todos los productos")
    meses: int = Field(default=HORIZONTE_MAX, ge=1, le=HORIZONTE_MAX)


class RevisionEscenario(BaseModel):
    """La revisión del efecto del evento en un producto antes de mostrarlo (modelado/escenarios.py)."""
    direccion_ok: bool | None = Field(description="None si el evento no tiene dirección esperada")
    senal: Literal["clara", "dentro de la variación normal"] | None = Field(
        description="Si el desvío del evento es mayor que el de los años normales")
    efecto_maximo_pct: float | None = None
    cambio_real_pct: float | None = Field(default=None, description="Cambio real del precio en el evento")
    razon_vs_historia: float | None = None
    mostrado: bool = Field(description="False si no pasó la revisión: se muestra el pronóstico normal")
    motivo: str | None = None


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
    revision: RevisionEscenario | None = Field(default=None, description="Solo en eventos")


class ResultadoEscenario(BaseModel):
    escenario: Escenario
    metodo: str = Field(description="Cómo se calculó, en lenguaje sencillo")
    productos: list[ImpactoProducto]
    confianza: Literal["baja"] | None = Field(default=None, description="'baja' en los eventos; None en "
                                                                       "'personalizado'")
    advertencia: str | None = Field(default=None, description="Para que la interfaz y el LLM lo digan")


class ItemMenu(BaseModel):
    producto: str = Field(examples=["frijol-negro"])
    cantidad: float = Field(gt=0, le=100_000, description="En la unidad del producto (quintal, caja...)")


class SolicitudMenu(ParametrosEscenario):
    items: list[ItemMenu] = Field(min_length=1, max_length=30)
    meses: int = Field(default=3, ge=1, le=HORIZONTE_MAX)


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


class EstadoModelo(BaseModel):
    """El modelo que está usando la API (GET /model y POST /model/reload)."""
    modelo: str = Field(description="Nombre y versión del modelo en MLflow, o 'ingenuo' si no hay",
                        examples=["precio_alerta-v3"])
    version: str | None = Field(default=None, description="Versión en el Model Registry", examples=["3"])
    origen: Literal["mlflow", "respaldo"] | None = Field(
        default=None, description="'respaldo' si MLflow no respondió y se cargó la copia local")
    cambio: bool = Field(default=False, description="True si la recarga cambió de versión")
