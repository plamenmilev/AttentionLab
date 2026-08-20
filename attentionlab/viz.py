"""Фигури с единен вид.

Всички графики минават оттук, за да излизат еднакви в интерфейса и при
изнасяне за текста на дисертацията (един стил, четими шрифтове, без излишни
рамки и решетки).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Палитра, различима и в черно-бял печат (различна светлота, не само тон).
PALETTE = ["#2A6F97", "#C1502E", "#4F8A4A", "#8A6BBE", "#B8860B", "#5C6B73"]

_LAYOUT = dict(
    template="simple_white",
    font=dict(family="Georgia, serif", size=13),
    margin=dict(l=60, r=20, t=50, b=50),
    colorway=PALETTE,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
)


def style(figure: go.Figure, *, title: str = "", x: str = "", y: str = "") -> go.Figure:
    figure.update_layout(**_LAYOUT)
    if title:
        figure.update_layout(title=dict(text=title, x=0, xanchor="left"))
    if x:
        figure.update_xaxes(title_text=x)
    if y:
        figure.update_yaxes(title_text=y)
    return figure


def bar(
    frame: pd.DataFrame, x: str, y: str, *, title: str = "", error: str | None = None
) -> go.Figure:
    figure = px.bar(frame, x=x, y=y, error_y=error)
    return style(figure, title=title, x=x, y=y)


def horizontal_bar(series: pd.Series, *, title: str = "", x_label: str = "") -> go.Figure:
    ordered = series.sort_values()
    figure = go.Figure(go.Bar(x=ordered.to_numpy(), y=list(ordered.index), orientation="h"))
    figure.update_layout(height=max(320, 22 * len(ordered)))
    return style(figure, title=title, x=x_label, y="")


def scatter_with_trend(
    frame: pd.DataFrame,
    x: str,
    y: str,
    *,
    color: str | None = None,
    title: str = "",
    max_points: int = 4000,
) -> go.Figure:
    """Разсейване с LOWESS тренд; при много точки се показва случайна извадка."""
    plot_frame = frame[[x, y] + ([color] if color else [])].dropna()
    if len(plot_frame) > max_points:
        plot_frame = plot_frame.sample(max_points, random_state=42)
    figure = px.scatter(
        plot_frame, x=x, y=y, color=color, opacity=0.35, trendline="lowess",
        trendline_color_override="#C1502E",
    )
    figure.update_traces(marker=dict(size=5))
    return style(figure, title=title, x=x, y=y)


def binned_means(
    frame: pd.DataFrame,
    x: str,
    y: str,
    *,
    bins: int = 10,
    title: str = "",
) -> go.Figure:
    """Средна стойност на y по децили на x, със стандартна грешка.

    По-честно от разсейването при силно изкривени разпределения: показва
    формата на връзката, без да я скрива зад облак от точки.
    """
    work = frame[[x, y]].dropna()
    if work.empty:
        return style(go.Figure(), title=title)

    work = work.assign(_bin=pd.qcut(work[x], bins, duplicates="drop"))
    grouped = work.groupby("_bin", observed=True)[y].agg(["mean", "sem", "count"])
    centers = [interval.mid for interval in grouped.index]

    figure = go.Figure(
        go.Scatter(
            x=centers,
            y=grouped["mean"],
            error_y=dict(type="data", array=grouped["sem"].fillna(0)),
            mode="lines+markers",
        )
    )
    return style(figure, title=title, x=x, y=f"средно {y}")


def heatmap(matrix: pd.DataFrame, *, title: str = "", zmid: float | None = 0.0) -> go.Figure:
    figure = go.Figure(
        go.Heatmap(
            z=matrix.to_numpy(),
            x=list(matrix.columns),
            y=list(matrix.index),
            colorscale="RdBu_r",
            zmid=zmid,
        )
    )
    figure.update_layout(height=max(340, 24 * len(matrix)))
    return style(figure, title=title)


def line(
    frame: pd.DataFrame, x: str, y: str, *, color: str | None = None, title: str = ""
) -> go.Figure:
    figure = px.line(frame, x=x, y=y, color=color, markers=True)
    return style(figure, title=title, x=x, y=y)


def distribution(series: pd.Series, *, title: str = "", bins: int = 50) -> go.Figure:
    values = pd.to_numeric(series, errors="coerce").dropna()
    figure = go.Figure(go.Histogram(x=values, nbinsx=bins))
    return style(figure, title=title, x=series.name or "", y="брой")


def calibration(truth: np.ndarray, predictions: np.ndarray, *, title: str = "") -> go.Figure:
    """Предсказано срещу наблюдавано, с диагонала на идеалното съответствие."""
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(x=predictions, y=truth, mode="markers", marker=dict(size=5, opacity=0.4),
                   name="наблюдения")
    )
    if predictions.size:
        low = float(min(predictions.min(), truth.min()))
        high = float(max(predictions.max(), truth.max()))
        figure.add_trace(
            go.Scatter(x=[low, high], y=[low, high], mode="lines",
                       line=dict(dash="dash", color="#5C6B73"), name="идеално")
        )
    return style(figure, title=title, x="предсказано", y="наблюдавано")


def save(figure: go.Figure, path: Path, *, scale: int = 2) -> Path | None:
    """Записва фигурата като PNG. Изисква `kaleido`; при липса връща None."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.write_image(str(path), scale=scale)
        return path
    except Exception:
        html_path = path.with_suffix(".html")
        figure.write_html(str(html_path), include_plotlyjs="cdn")
        return html_path
