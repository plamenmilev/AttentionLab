"""Изнасяне на резултати във формат, годен за текста на дисертацията.

Всеки пуснат експеримент оставя следа на диска: таблици (CSV + LaTeX), фигури
и JSON с параметрите. Така всяка цифра в текста може да се проследи до
конкретното пускане.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import viz
from .config import Config, get_config
from .experiments.base import ExperimentResult


def export_result(
    result: ExperimentResult, config: Config | None = None, *, stamp: bool = True
) -> Path:
    """Записва всичко от един експеримент и връща папката с резултатите."""
    config = config or get_config()
    suffix = f"_{datetime.now(timezone.utc):%Y%m%d-%H%M%S}" if stamp else ""
    # Обединеното пускане запазва простото име, за да не се чупи нищо, което
    # търси `E3_*`; разрезите получават наставка и се различават.
    вариант = getattr(result, "variant", "") or ""
    белег = f"·{вариант}" if вариант and вариант != "всички" else ""
    folder = config.paths.resolved("tables") / f"{result.experiment_id}{белег}{suffix}"
    folder.mkdir(parents=True, exist_ok=True)

    manifest = {
        "експеримент": result.experiment_id,
        # Без това поле всички разрези на един експеримент имат еднакъв ключ и
        # се презаписват мълчаливо. Веднъж вече стана: и петте E-експеримента в
        # експорта бяха разрезът „youtube“, защото „·“ сортира след „_“.
        "вариант": getattr(result, "variant", "") or "",
        "заглавие": result.title,
        "изпълнен": datetime.now(timezone.utc).isoformat(),
        "обобщение": result.summary,
        "параметри": _jsonable(result.params),
        "метрики": _jsonable(result.metrics),
        "бележки": result.notes,
        "таблици": list(result.tables),
        "фигури": list(result.figures),
    }
    (folder / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for name, table in result.tables.items():
        base = folder / _slug(name)
        table.to_csv(base.with_suffix(".csv"), index=False, encoding="utf-8-sig")
        try:
            base.with_suffix(".tex").write_text(
                to_latex(table, caption=name, label=f"tab:{result.experiment_id}-{_slug(name)}"),
                encoding="utf-8",
            )
        except Exception:
            # LaTeX е удобство, не изискване — CSV вече е записан.
            pass

    # Същото име като папката с таблиците, включително варианта. Без белега
    # `collect_latest` търсеше `E5·facebook_…` във figures/, намираше само
    # `E5_…` и фигурите на всеки разрез оставаха извън консолидацията — тихо.
    figure_folder = config.paths.resolved("figures") / f"{result.experiment_id}{белег}{suffix}"
    for name, figure in result.figures.items():
        viz.save(figure, figure_folder / f"{_slug(name)}.png")

    return folder


def to_latex(table: pd.DataFrame, *, caption: str = "", label: str = "") -> str:
    """LaTeX таблица с booktabs — готова за вмъкване в текста."""
    body = table.to_latex(
        index=False,
        escape=True,
        na_rep="—",
        float_format=lambda v: f"{v:.3f}",
    )
    lines = ["\\begin{table}[htbp]", "\\centering"]
    if caption:
        lines.append(f"\\caption{{{_escape(caption)}}}")
    if label:
        lines.append(f"\\label{{{label}}}")
    lines.append(body.strip())
    lines.append("\\end{table}")
    return "\n".join(lines)


def summary_report(results: list[ExperimentResult], config: Config | None = None) -> Path:
    """Един Markdown файл с обобщение на всички пуснати експерименти."""
    config = config or get_config()
    path = config.paths.resolved("tables") / "обобщение.md"

    lines = [
        f"# Резултати — {config.project.name}",
        "",
        f"Генерирано: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC",
        "",
    ]
    for result in results:
        lines += [
            f"## {result.experiment_id} — {result.title}",
            "",
            result.summary or "_няма обобщение_",
            "",
        ]
        if result.metrics:
            lines.append("| метрика | стойност |")
            lines.append("|:--|--:|")
            for key, value in result.metrics.items():
                formatted = f"{value:.4f}" if isinstance(value, float) else str(value)
                # Вертикална черта в името би разцепила клетката на таблицата.
                safe_key = key.replace("|", "\\|")
                lines.append(f"| {safe_key} | {formatted} |")
            lines.append("")
        for note in result.notes:
            lines.append(f"> {note}")
        if result.notes:
            lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _slug(text: str) -> str:
    keep = [ch if ch.isalnum() or ch in " -_" else "" for ch in text]
    return "".join(keep).strip().replace(" ", "_").lower()[:60] or "table"


def _escape(text: str) -> str:
    for char, replacement in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        text = text.replace(char, replacement)
    return text


def _jsonable(mapping: dict) -> dict:
    result = {}
    for key, value in mapping.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            result[key] = value
        else:
            result[key] = str(value)
    return result
