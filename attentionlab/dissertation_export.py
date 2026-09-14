"""Консолидиран експорт на всички резултати за текста на дисертацията.

Събира последното пускане на всеки експеримент и произвежда:

    outputs/дисертация/
        Резултати.docx            — пълен отчет с таблици и фигури
        метрики.csv               — всички числа на едно място
        ограничения.md            — методологичните бележки, събрани заедно
        провенанс.csv             — кое пускане, кога, с какви параметри
        таблици/<ID>/…            — CSV и LaTeX за всяка таблица
        фигури/<ID>/…             — PNG на всяка фигура

Смисълът е един: всяко число в текста трябва да е проследимо до пускането,
което го е произвело. Затова експортът винаги носи и провенанса, а не само
резултатите.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import Config, get_config
from .experiments import ENGAGEMENT_BASED, ROADMAP, SUPPLY_SIDE

GROUP_TITLES = {
    "roadmap": "Част I. Експерименти по пътната карта",
    "supply": "Част II. Предлагане на внимание",
    "engagement": "Част III. Получено внимание",
    "external": "Част IV. Facebook през Meta Content Library",
}


@dataclass
class RunArtifacts:
    """Едно пускане на един експеримент, както е на диска."""

    experiment_id: str
    tables_dir: Path
    manifest: dict
    figures_dir: Path | None = None

    @property
    def title(self) -> str:
        return self.manifest.get("заглавие", self.experiment_id)

    @property
    def summary(self) -> str:
        return self.manifest.get("обобщение", "")

    @property
    def notes(self) -> list[str]:
        return list(self.manifest.get("бележки", []))

    @property
    def metrics(self) -> dict:
        return dict(self.manifest.get("метрики", {}))

    @property
    def params(self) -> dict:
        return dict(self.manifest.get("параметри", {}))

    @property
    def executed(self) -> str:
        return self.manifest.get("изпълнен", "")

    def tables(self) -> list[tuple[str, pd.DataFrame]]:
        names = self.manifest.get("таблици", [])
        result = []
        for name in names:
            path = self.tables_dir / f"{_slug(name)}.csv"
            if path.exists():
                result.append((name, pd.read_csv(path)))
        return result

    def figures(self) -> list[tuple[str, Path]]:
        if not self.figures_dir or not self.figures_dir.exists():
            return []
        result = []
        for name in self.manifest.get("фигури", []):
            path = self.figures_dir / f"{_slug(name)}.png"
            if path.exists():
                result.append((name, path))
        return result


@dataclass
class ExportReport:
    experiments: int = 0
    tables: int = 0
    figures: int = 0
    missing: list[str] = field(default_factory=list)
    output: Path | None = None

    def to_frame(self) -> pd.DataFrame:
        rows = [
            ("експерименти", str(self.experiments)),
            ("таблици", str(self.tables)),
            ("фигури", str(self.figures)),
        ]
        if self.missing:
            rows.append(("без резултати", ", ".join(self.missing)))
        if self.output:
            rows.append(("папка", str(self.output)))
        return pd.DataFrame(rows, columns=["показател", "стойност"])


def collect_latest(config: Config | None = None) -> dict[str, RunArtifacts]:
    """Последното пускане на всеки експеримент, с манифеста и фигурите му."""
    config = config or get_config()
    tables_root = config.paths.resolved("tables")
    figures_root = config.paths.resolved("figures")

    found: dict[str, RunArtifacts] = {}
    for folder in sorted(tables_root.iterdir()):
        if not folder.is_dir() or folder.name.startswith("архив"):
            continue
        manifest_path = folder / "manifest.json"
        if not manifest_path.exists():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue

        experiment_id = manifest.get("експеримент") or folder.name.split("_")[0]

        # Разрезите са отделни записи, не състезатели за едно място. Ключът
        # включва варианта; иначе по-новото по име печели, а имената се
        # подреждат по знак („·“ след „_“), не по смисъл — и обединеното
        # пускане губи винаги.
        вариант = manifest.get("вариант") or ""
        if not вариант and "·" in folder.name.split("_")[0]:
            вариант = folder.name.split("_")[0].split("·", 1)[1]
        ключ = f"{experiment_id} · {вариант}" if вариант and вариант != "всички" else experiment_id

        current = found.get(ключ)
        # Папките носят времеви печат в името — по-новата побеждава.
        if current is None or folder.name > current.tables_dir.name:
            figures_dir = figures_root / folder.name
            found[ключ] = RunArtifacts(
                experiment_id=ключ,
                tables_dir=folder,
                manifest=manifest,
                figures_dir=figures_dir if figures_dir.exists() else None,
            )
    return found


def export(config: Config | None = None) -> ExportReport:
    """Изгражда цялата папка за дисертацията."""
    config = config or get_config()
    runs = collect_latest(config)

    root = config.paths.resolved("tables").parent / "дисертация"
    if root.exists():
        shutil.rmtree(root)
    (root / "таблици").mkdir(parents=True)
    (root / "фигури").mkdir(parents=True)

    report = ExportReport(output=root)
    order = _ordered_ids()

    metric_rows: list[dict] = []
    provenance_rows: list[dict] = []
    note_lines: list[str] = [
        "# Методологични ограничения",
        "",
        "Събрани от всички експерименти. Всяко от тях трябва да намери място в",
        "текста — те са разликата между резултат и твърдение с покритие.",
        "",
    ]

    for group_key, experiment_id, _cls in order:
        run = runs.get(experiment_id)
        if run is None:
            report.missing.append(experiment_id)
            continue

        report.experiments += 1

        table_dir = root / "таблици" / experiment_id
        table_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(run.tables_dir.glob("*.csv")):
            shutil.copy2(path, table_dir / path.name)
            report.tables += 1
        for path in sorted(run.tables_dir.glob("*.tex")):
            shutil.copy2(path, table_dir / path.name)

        figures = run.figures()
        if figures:
            figure_dir = root / "фигури" / experiment_id
            figure_dir.mkdir(parents=True, exist_ok=True)
            for _name, path in figures:
                shutil.copy2(path, figure_dir / path.name)
                report.figures += 1

        for name, value in run.metrics.items():
            metric_rows.append(
                {
                    "експеримент": experiment_id,
                    "заглавие": run.title,
                    "метрика": name,
                    "стойност": value,
                }
            )

        provenance_rows.append(
            {
                "експеримент": experiment_id,
                "заглавие": run.title,
                "пускане": run.tables_dir.name,
                "изпълнен": run.executed,
                "параметри": json.dumps(run.params, ensure_ascii=False),
            }
        )

        if run.notes:
            note_lines.append(f"## {experiment_id} — {run.title}")
            note_lines.append("")
            for note in run.notes:
                note_lines.append(f"- {note}")
            note_lines.append("")

    pd.DataFrame(metric_rows).to_csv(
        root / "метрики.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(provenance_rows).to_csv(
        root / "провенанс.csv", index=False, encoding="utf-8-sig"
    )
    (root / "ограничения.md").write_text("\n".join(note_lines), encoding="utf-8")

    # Обобщаващата таблица за платформената хетерогенност се сглобява от вече
    # събраните пускания. Тук, а не на ръка в текста: иначе твърдението, че
    # ефектите се различават по платформи, няма файл, към който да препраща.
    from .heterogeneity import write as _хетерогенност

    _хетерогенност(config)

    _build_document(root / "Резултати.docx", runs, order, config)
    return report


def _ordered_ids() -> list[tuple[str, str, object]]:
    """Експериментите в реда, в който трябва да се четат.

    Накрая идват внесените отвън резултати. Те нямат клас, който да ги
    преизчисли — средата на Meta не позволява данните да напуснат — затова се
    представят с лек заместител, който носи само заглавието и въпроса.
    """
    # Разрезите по платформа се вмъкват веднага след родителя си. Без това те
    # изобщо не влизат в консолидираната папка — а при петте обединени
    # експеримента именно те носят защитимото твърдение: обединеното число е
    # под двете поотделно при E3 и E5, при E4 е с противоположен знак, а при E1
    # и E2 е между тях. Кое от трите важи, се вижда само с разбивката до него.
    налични = set(collect_latest().keys())

    order: list[tuple[str, str, object]] = []
    for group_key, classes in (
        ("roadmap", ROADMAP),
        ("supply", SUPPLY_SIDE),
        ("engagement", ENGAGEMENT_BASED),
    ):
        for cls in classes:
            # При „по платформи“ няма пускане без вариант — само разрезите.
            # Иначе родителят би излязъл като „липсващ“, а старо пускане без
            # вариант (отпреди обхвата) би се влачило като актуално.
            if getattr(cls, "platform_scope", "") != "по платформи":
                order.append((group_key, cls.id, cls))
            for ключ in sorted(k for k in налични if k.startswith(f"{cls.id} · ")):
                order.append((group_key, ключ, cls))

    for stub in _external_stubs():
        order.append(("external", stub.id, stub))
    return order


@dataclass(frozen=True)
class _ExternalStub:
    """Заместител на клас за резултат, донесен от друга среда."""

    id: str
    title: str
    question: str


def _external_stubs() -> list[_ExternalStub]:
    from .facebook_import import EXPERIMENT_ID, QUESTION, TITLE

    return [_ExternalStub(EXPERIMENT_ID, TITLE, QUESTION)]


def _build_document(path: Path, runs: dict, order: list, config: Config) -> None:
    """Съставя Word документа с всички резултати."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt

    document = Document()

    for style_name, size in (("Normal", 11), ("Heading 1", 16), ("Heading 2", 13)):
        try:
            style = document.styles[style_name]
            style.font.name = "Georgia"
            style.font.size = Pt(size)
        except KeyError:
            pass

    title = document.add_heading("Резултати от емпиричните експерименти", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    subtitle = document.add_paragraph(config.project.name)
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER

    stamp = document.add_paragraph(
        f"Генерирано автоматично на {datetime.now(timezone.utc):%d.%m.%Y}. "
        f"Всяко число е проследимо през `провенанс.csv` до пускането, което го е произвело."
    )
    stamp.alignment = WD_ALIGN_PARAGRAPH.CENTER

    document.add_page_break()

    # --- обобщена таблица -------------------------------------------
    document.add_heading("Обзор", level=1)
    overview = document.add_table(rows=1, cols=3)
    overview.style = "Light Grid Accent 1"
    for index, header in enumerate(["№", "Експеримент", "Основен резултат"]):
        overview.rows[0].cells[index].text = header

    for _group, experiment_id, _cls in order:
        run = runs.get(experiment_id)
        if run is None:
            continue
        cells = overview.add_row().cells
        cells[0].text = experiment_id
        cells[1].text = run.title
        cells[2].text = run.summary

    document.add_page_break()

    # --- по експерименти ---------------------------------------------
    current_group = None
    for group_key, experiment_id, cls in order:
        run = runs.get(experiment_id)
        if run is None:
            continue

        if group_key != current_group:
            current_group = group_key
            document.add_heading(GROUP_TITLES[group_key], level=1)

        document.add_heading(f"{experiment_id} — {run.title}", level=2)

        question = document.add_paragraph()
        question.add_run("Изследователски въпрос. ").bold = True
        question.add_run(getattr(cls, "question", ""))

        if run.summary:
            result = document.add_paragraph()
            result.add_run("Резултат. ").bold = True
            result.add_run(run.summary)

        if run.metrics:
            document.add_paragraph("Ключови показатели:")
            table = document.add_table(rows=1, cols=2)
            table.style = "Light List Accent 1"
            table.rows[0].cells[0].text = "показател"
            table.rows[0].cells[1].text = "стойност"
            for name, value in run.metrics.items():
                cells = table.add_row().cells
                cells[0].text = str(name)
                cells[1].text = (
                    f"{value:.4f}" if isinstance(value, float) else str(value)
                )

        for name, frame in run.tables():
            document.add_paragraph()
            caption = document.add_paragraph()
            caption.add_run(f"Таблица. {name}").italic = True
            _add_table(document, frame)

        for name, figure_path in run.figures():
            document.add_paragraph()
            try:
                document.add_picture(str(figure_path), width=Cm(15.5))
                document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            except Exception:
                continue
            caption = document.add_paragraph()
            caption.add_run(f"Фигура. {name}").italic = True
            caption.alignment = WD_ALIGN_PARAGRAPH.CENTER

        if run.notes:
            document.add_paragraph()
            heading = document.add_paragraph()
            heading.add_run("Ограничения и бележки:").bold = True
            for note in run.notes:
                document.add_paragraph(note, style="List Bullet")

        document.add_page_break()

    document.save(str(path))


def _add_table(document, frame: pd.DataFrame, max_rows: int = 25) -> None:
    """Вмъква DataFrame като таблица; дългите се отрязват с явна бележка."""
    truncated = len(frame) > max_rows
    body = frame.head(max_rows)

    table = document.add_table(rows=1, cols=len(body.columns))
    table.style = "Light Grid Accent 1"
    for index, column in enumerate(body.columns):
        table.rows[0].cells[index].text = str(column)

    for _, row in body.iterrows():
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = _format(value)

    if truncated:
        note = document.add_paragraph()
        note.add_run(
            f"Показани са първите {max_rows} от {len(frame)} реда; "
            "пълната таблица е в приложения CSV."
        ).italic = True


def _format(value) -> str:
    if isinstance(value, float):
        if abs(value) < 0.001 and value != 0:
            return f"{value:.2e}"
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def _slug(text: str) -> str:
    keep = [ch if ch.isalnum() or ch in " -_" else "" for ch in text]
    return "".join(keep).strip().replace(" ", "_").lower()[:60] or "table"
