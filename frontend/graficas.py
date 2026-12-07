"""Gráficas: historial y pronóstico, escenario frente al pronóstico normal y costo del menú."""

from __future__ import annotations

import plotly.graph_objects as go

from formato import mes_corto

# Paleta categórica validada: espacio 1 (azul) para lo observado, espacio 2
# (naranja) para lo pronosticado y espacio 3 (aqua) para el escenario. Los
# rangos usan el color de su serie al 12 %.
AZUL = "#257de0"
NARANJA = "#f47230"
AQUA = "#00b894"
BANDA = "rgba(244, 114, 48, 0.12)"
BANDA_AQUA = "rgba(0, 184, 148, 0.12)"
GRIS = "rgba(128, 128, 128, 0.6)"
# Misma fuente que el resto de la app (frontend/.streamlit/config.toml).
FUENTE = {"family": "Nunito Sans, sans-serif"}


def _fecha(mes: str) -> str:
    return f"{mes}-01"


def marcas_eje(primero: str, ultimo: str) -> tuple[list[str], list[str]]:
    """Marcas del eje x en español (plotly las pone en inglés): trimestres si
    el rango es corto, años si es largo."""
    a0, m0 = map(int, primero.split("-"))
    a1, m1 = map(int, ultimo.split("-"))
    total = (a1 - a0) * 12 + m1 - m0
    if total <= 40:
        cada = range(1, 13) if total <= 8 else (1, 4, 7, 10)   # pocos meses: todos
        marcas = [f"{a}-{m:02d}" for a in range(a0, a1 + 1) for m in cada
                  if primero <= f"{a}-{m:02d}" <= ultimo]
        return [_fecha(x) for x in marcas], [mes_corto(x) for x in marcas]
    paso = 1 if total <= 12 * 12 else 5
    anios = [a for a in range(a0 + 1, a1 + 1) if a % paso == 0]
    return [f"{a}-01-01" for a in anios], [str(a) for a in anios]


def historial_y_pronostico(historial: dict, pronostico: dict) -> go.Figure:
    precios = historial["precios"]
    puntos = pronostico["pronostico"]
    unidad = historial["unidad"]
    ultimo = precios[-1]

    x_hist = [_fecha(p["mes"]) for p in precios]
    # El pronóstico arranca en el último dato real para que la línea no quede cortada.
    x_pron = [_fecha(ultimo["mes"])] + [_fecha(p["mes"]) for p in puntos]
    y_pron = [ultimo["precio"]] + [p["precio"] for p in puntos]
    inf = [ultimo["precio"]] + [p["lim_inf"] for p in puntos]
    sup = [ultimo["precio"]] + [p["lim_sup"] for p in puntos]

    marcas = marcas_eje(precios[0]["mes"], puntos[-1]["mes"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_pron + x_pron[::-1], y=sup + inf[::-1], fill="toself", fillcolor=BANDA,
        mode="none", hoverinfo="skip", name="Rango probable", showlegend=True))
    fig.add_trace(go.Scatter(
        x=x_hist, y=[p["precio"] for p in precios], name="Precio real",
        mode="lines", line={"color": AZUL, "width": 2},
        customdata=[mes_corto(p["mes"]) for p in precios],
        hovertemplate="%{customdata}: Q%{y:,.2f}<extra>Real</extra>"))
    fig.add_trace(go.Scatter(
        x=x_pron[1:], y=y_pron[1:], name="Pronóstico", mode="lines+markers",
        line={"color": NARANJA, "width": 2}, marker={"size": 8},
        customdata=[[mes_corto(p["mes"]), p["lim_inf"], p["lim_sup"]] for p in puntos],
        hovertemplate=("%{customdata[0]}: Q%{y:,.2f}<br>"
                       "rango Q%{customdata[1]:,.2f} – Q%{customdata[2]:,.2f}"
                       "<extra>Pronóstico</extra>")))
    # Tramo de unión (último real -> primer pronóstico), sin leyenda ni hover propio.
    fig.add_trace(go.Scatter(
        x=x_pron[:2], y=y_pron[:2], mode="lines", line={"color": NARANJA, "width": 2},
        hoverinfo="skip", showlegend=False))

    fig.add_vline(x=_fecha(ultimo["mes"]), line={"color": GRIS, "width": 1})
    fig.add_annotation(x=_fecha(ultimo["mes"]), y=1, yref="paper", yanchor="bottom",
                       text="Último dato real", showarrow=False, font={"size": 11})
    fig.update_layout(
        height=420, margin={"l": 10, "r": 10, "t": 30, "b": 10}, font=FUENTE,
        hoverlabel={"font": FUENTE},
        hovermode="closest",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.06, "x": 0},
        yaxis={"title": f"Quetzales por {unidad.lower()}", "tickprefix": "Q",
               "separatethousands": True, "rangemode": "tozero"},
        xaxis={"showgrid": False, "tickvals": marcas[0], "ticktext": marcas[1]},
    )
    return fig


def _diseno(fig: go.Figure, titulo_y: str, primero: str, ultimo: str, altura: int = 420) -> go.Figure:
    marcas = marcas_eje(primero, ultimo)
    fig.update_layout(
        height=altura, margin={"l": 10, "r": 10, "t": 30, "b": 10}, hovermode="closest",
        font=FUENTE, hoverlabel={"font": FUENTE},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.06, "x": 0},
        yaxis={"title": titulo_y, "tickprefix": "Q", "separatethousands": True, "rangemode": "tozero"},
        xaxis={"showgrid": False, "tickvals": marcas[0], "ticktext": marcas[1]},
    )
    return fig


def _tramo(fig: go.Figure, inicio: tuple[str, float], puntos: list[dict], campo: str, nombre: str,
           color: str, banda: str | None, etiqueta: str) -> None:
    """Línea que sale del último dato real, con marcadores y (opcional) su rango."""
    x = [_fecha(inicio[0])] + [_fecha(p["mes"]) for p in puntos]
    y = [inicio[1]] + [p[campo] for p in puntos]
    if banda:
        inf = [inicio[1]] + [p["lim_inf"] for p in puntos]
        sup = [inicio[1]] + [p["lim_sup"] for p in puntos]
        fig.add_trace(go.Scatter(x=x + x[::-1], y=sup + inf[::-1], fill="toself", fillcolor=banda,
                                 mode="none", hoverinfo="skip", name=f"Rango {etiqueta}"))
    fig.add_trace(go.Scatter(
        x=x[1:], y=y[1:], name=nombre, mode="lines+markers",
        line={"color": color, "width": 2}, marker={"size": 8},
        customdata=[[mes_corto(p["mes"]), p["lim_inf"], p["lim_sup"]] for p in puntos],
        hovertemplate=("%{customdata[0]}: Q%{y:,.2f}<br>rango Q%{customdata[1]:,.2f} – "
                       f"Q%{{customdata[2]:,.2f}}<extra>{nombre}</extra>")))
    fig.add_trace(go.Scatter(x=x[:2], y=y[:2], mode="lines", line={"color": color, "width": 2},
                             hoverinfo="skip", showlegend=False))


def escenario_vs_normal(historial: dict, impacto: dict) -> go.Figure:
    """Últimos precios reales, pronóstico normal y pronóstico con el escenario (con su rango)."""
    precios = historial["precios"]
    ultimo = (precios[-1]["mes"], precios[-1]["precio"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[_fecha(p["mes"]) for p in precios], y=[p["precio"] for p in precios], name="Precio real",
        mode="lines", line={"color": AZUL, "width": 2},
        customdata=[mes_corto(p["mes"]) for p in precios],
        hovertemplate="%{customdata}: Q%{y:,.2f}<extra>Real</extra>"))
    _tramo(fig, ultimo, impacto["escenario"], "precio", "Con el escenario", AQUA, BANDA_AQUA,
           "con el escenario")
    _tramo(fig, ultimo, impacto["base"], "precio", "Pronóstico normal", NARANJA, None, "")
    fig.add_vline(x=_fecha(ultimo[0]), line={"color": GRIS, "width": 1})
    return _diseno(fig, f"Quetzales por {historial['unidad'].lower()}", precios[0]["mes"],
                   impacto["base"][-1]["mes"])


def costo_menu(datos: dict) -> go.Figure:
    """Costo total del menú: hoy (precios reales) y en cada mes pronosticado, con su rango."""
    hoy = (datos["ultimo_dato_real"], datos["costo_actual"])
    fig = go.Figure()
    _tramo(fig, hoy, datos["meses"], "costo", "Costo esperado", NARANJA, BANDA, "probable")
    fig.add_trace(go.Scatter(
        x=[_fecha(hoy[0])], y=[hoy[1]], name="Con los últimos precios reales", mode="markers",
        marker={"color": AZUL, "size": 10},
        hovertemplate=f"{mes_corto(hoy[0])}: Q%{{y:,.2f}}<extra>Precios reales</extra>"))
    return _diseno(fig, "Quetzales", hoy[0], datos["meses"][-1]["mes"], altura=360)
