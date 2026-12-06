"""Gráfica de historial y pronóstico de un producto."""

from __future__ import annotations

import plotly.graph_objects as go

from formato import mes_corto

# Paleta categórica validada: espacio 1 (azul) para lo observado y espacio 2
# (naranja) para lo pronosticado; el rango usa el naranja al 10 %.
AZUL = "#257de0"
NARANJA = "#f47230"
BANDA = "rgba(244, 114, 48, 0.12)"
GRIS = "rgba(128, 128, 128, 0.6)"


def _fecha(mes: str) -> str:
    return f"{mes}-01"


def marcas_eje(primero: str, ultimo: str) -> tuple[list[str], list[str]]:
    """Marcas del eje x en español (plotly las pone en inglés): trimestres si
    el rango es corto, años si es largo."""
    a0, m0 = map(int, primero.split("-"))
    a1, m1 = map(int, ultimo.split("-"))
    total = (a1 - a0) * 12 + m1 - m0
    if total <= 40:
        marcas = [f"{a}-{m:02d}" for a in range(a0, a1 + 1) for m in (1, 4, 7, 10)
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
        height=420, margin={"l": 10, "r": 10, "t": 30, "b": 10},
        hovermode="closest",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.06, "x": 0},
        yaxis={"title": f"Quetzales por {unidad.lower()}", "tickprefix": "Q",
               "separatethousands": True, "rangemode": "tozero"},
        xaxis={"showgrid": False, "tickvals": marcas[0], "ticktext": marcas[1]},
    )
    return fig
