"""Превръщане на суровите `.ods` файлове в parquet.

Правим го веднъж, защото `.ods` е zip-нат XML: най-големият файл в корпуса е
127 MB и pandas го зарежда целия в паметта. Тук вместо това се стриймва
`content.xml` ред по ред, така че паметта не зависи от размера на файла.

Резултатът е по един parquet на платформа в `data/interim/`, който всичко
останало чете за части от секундата.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import pandas as pd
import yaml

from . import facebook_mcl
from .config import ROOT, Config, get_config

NS_TABLE = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
NS_OFFICE = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"
NS_TEXT = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"

_ROW = NS_TABLE + "table-row"
_CELL = NS_TABLE + "table-cell"
_COVERED = NS_TABLE + "covered-table-cell"

# Твърде дълга серия еднакви редове/клетки е форматиране на празен лист,
# а не данни — ODS кодира десетки хиляди празни клетки с един атрибут.
_MAX_REPEAT = 1024

_YOUTUBE_ID = re.compile(r"(?:watch\?v=|youtu\.be/|/vi/|/shorts/)([A-Za-z0-9_-]{6,})")


@dataclass
class IngestReport:
    """Отчет за една обработена платформа."""

    platform: str
    files: int = 0
    rows: int = 0
    dropped_no_date: int = 0
    dropped_no_text: int = 0
    unknown_sources: list[str] = field(default_factory=list)
    thumbnails_matched: int = 0
    thumbnails_missing: int = 0
    excluded: list[str] = field(default_factory=list)
    excluded_ids: list[str] = field(default_factory=list)
    metrics_matched: int = 0
    output: Path | None = None

    def to_frame(self) -> pd.DataFrame:
        rows = [
            ("платформа", self.platform),
            ("файлове", str(self.files)),
            ("записи", f"{self.rows:,}".replace(",", " ")),
            ("отпаднали · без дата", str(self.dropped_no_date)),
            ("отпаднали · без текст", str(self.dropped_no_text)),
            ("изключени източници", ", ".join(self.excluded) or "—"),
            ("видеа с метрики", str(self.metrics_matched) if self.metrics_matched else "—"),
        ]
        if self.thumbnails_matched or self.thumbnails_missing:
            total = self.thumbnails_matched + self.thumbnails_missing
            rows.append(
                ("намерени thumbnails", f"{self.thumbnails_matched} от {total}")
            )
        if self.unknown_sources:
            rows.append(("непознати сорсове", ", ".join(self.unknown_sources)))
        if self.output:
            rows.append(("файл", str(self.output.name)))
        return pd.DataFrame(rows, columns=["показател", "стойност"])


# --------------------------------------------------------------------------
#  Регистър на източниците
# --------------------------------------------------------------------------


def load_sources(path: Path | None = None) -> pd.DataFrame:
    """Чете `sources.yaml` и връща таблица с един ред на източник."""
    path = path or ROOT / "sources.yaml"
    if not path.exists():
        raise FileNotFoundError(f"липсва регистър на източниците: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    frame = pd.DataFrame(payload.get("outlets", []))
    if frame.empty:
        raise ValueError(f"{path} не съдържа `outlets`")
    frame["id"] = frame["id"].astype(str)
    return frame


# --------------------------------------------------------------------------
#  Стрийминг четене на ODS
# --------------------------------------------------------------------------


def read_ods(path: Path, *, sheet_index: int = 0) -> pd.DataFrame:
    """Чете първия лист на `.ods` файл, без да го зарежда целия в паметта."""
    rows = list(_iter_rows(path, sheet_index=sheet_index))
    if not rows:
        return pd.DataFrame()

    header = [str(c).strip() for c in rows[0]]
    width = len(header)
    body = [row[:width] + [""] * (width - len(row)) for row in rows[1:]]
    return pd.DataFrame(body, columns=header)


def _iter_rows(path: Path, *, sheet_index: int = 0) -> Iterator[list[str]]:
    with zipfile.ZipFile(path) as archive, archive.open("content.xml") as handle:
        context = ET.iterparse(handle, events=("start", "end"))
        _, root = next(context)

        sheet = -1
        processed = 0

        for event, element in context:
            if event == "start" and element.tag == NS_TABLE + "table":
                sheet += 1
                continue
            if event != "end" or element.tag != _ROW:
                continue

            if sheet == sheet_index:
                cells = _row_cells(element)
                if cells:
                    repeat = _repeat(element, NS_TABLE + "number-rows-repeated")
                    for _ in range(repeat):
                        yield cells

            element.clear()
            processed += 1
            # Периодично изчистване на вече обработеното дърво — иначе паметта
            # расте с размера на файла, което е точно това, което избягваме.
            if processed % 2000 == 0:
                root.clear()


def _row_cells(element: ET.Element) -> list[str]:
    cells: list[str] = []
    pending_empty = 0

    for cell in element:
        if cell.tag not in (_CELL, _COVERED):
            continue
        repeat = _repeat(cell, NS_TABLE + "number-columns-repeated")
        value = _cell_value(cell)
        if value == "":
            pending_empty += repeat
            continue
        # Празните клетки се материализират само ако след тях следва стойност;
        # иначе опашката от хиляди празни клетки би раздула всеки ред.
        cells.extend([""] * pending_empty)
        pending_empty = 0
        cells.extend([value] * repeat)

    return cells


def _cell_value(cell: ET.Element) -> str:
    """Стойността на клетката — числата се четат от атрибута, не от форматирането."""
    value_type = cell.get(NS_OFFICE + "value-type")
    if value_type in ("float", "percentage", "currency"):
        return cell.get(NS_OFFICE + "value", "")
    if value_type == "date":
        return cell.get(NS_OFFICE + "date-value", "")
    if value_type == "boolean":
        return cell.get(NS_OFFICE + "boolean-value", "")

    paragraphs = [
        "".join(paragraph.itertext())
        for paragraph in cell.findall(NS_TEXT + "p")
    ]
    if paragraphs:
        return "\n".join(paragraphs).strip()
    return ("".join(cell.itertext())).strip()


def _repeat(element: ET.Element, attribute: str) -> int:
    try:
        return max(1, min(int(element.get(attribute, 1)), _MAX_REPEAT))
    except (TypeError, ValueError):
        return 1


# --------------------------------------------------------------------------
#  Обработка на платформа
# --------------------------------------------------------------------------


def ingest_platform(
    platform: str,
    config: Config | None = None,
    *,
    sources: pd.DataFrame | None = None,
    progress: Callable[[str], None] | None = None,
) -> IngestReport:
    """Слепва всички `.ods` файлове на една платформа в един parquet."""
    config = config or get_config()
    sources = load_sources() if sources is None else sources
    say = progress or (lambda _message: None)

    # Facebook има два пътя на получаване. Изнесените от Content Library
    # таблици са надмножество на онова, което даваше извличането през API-то:
    # тринайсет медии вместо шест, 465 хиляди публикации вместо 185 хиляди, и
    # метрики, каквито собственото събиране изобщо няма. Щом ги има, минава се
    # през тях, а `.ods` файловете от собственото събиране остават на диска.
    if platform == "facebook" and facebook_mcl.available(config):
        mcl = facebook_mcl.build(config, progress=say)
        report = IngestReport(platform=platform)
        report.files, report.rows, report.output = mcl.files, mcl.rows, mcl.output
        report.dropped_no_text = mcl.dropped_no_text
        report.unknown_sources = mcl.dropped_unknown
        report.excluded = ["собствено събиране (.ods) — заместено от Content Library"]
        return report

    folder = config.paths.resolved("raw") / platform
    if not folder.exists():
        raise FileNotFoundError(f"липсва папка {folder}")

    registry = sources[sources["platform"] == platform].set_index("id")
    report = IngestReport(platform=platform)

    # Източник с `include: false` остава в регистъра, но не влиза в анализа.
    # Редът се запазва нарочно: изтритият ред заличава следата и следващия път
    # никой не помни, че този канал е бил проверен и отхвърлен. Така грешката
    # се помни заедно с поправката си.
    if "include" in registry.columns:
        изключени = registry[registry["include"] == False]  # noqa: E712
        report.excluded = [f"{i} ({r['name']})" for i, r in изключени.iterrows()]
        report.excluded_ids = [str(i) for i in изключени.index]
        registry = registry[registry["include"] != False]  # noqa: E712
    frames: list[pd.DataFrame] = []

    изключени_номера = set(report.excluded_ids)
    for path in sorted(folder.glob("*.ods")):
        source_id = path.stem
        # Филтърът върху регистъра не стига: файлът все пак се чете и редовете
        # му влизат като „непознат сорс“. Пропускането трябва да е тук.
        if source_id in изключени_номера:
            continue
        say(f"{platform}/{path.name}")

        raw = read_ods(path)
        if raw.empty:
            continue

        report.files += 1
        frame = _normalize(raw, platform, source_id, registry, report)
        if not frame.empty:
            frames.append(frame)

    if not frames:
        raise ValueError(f"платформа {platform}: не бяха прочетени никакви записи")

    combined = pd.concat(frames, ignore_index=True)

    if platform == "youtube":
        combined = _attach_thumbnails(combined, config, report)

    combined = combined.sort_values("published_at", kind="stable").reset_index(drop=True)
    report.rows = len(combined)

    output = config.paths.resolved("interim") / f"{platform}.parquet"
    combined.to_parquet(output, index=False)
    report.output = output

    # Гледанията се събират отделно (квота към Data API) и досега се слепваха
    # ръчно. Пропуснатата стъпка оставяше `view_count` липсваща и зареждането
    # падаше чак при първия експеримент — далеч от причината.
    if platform == "youtube":
        from .youtube_stats import attach_to_youtube, read_stats

        if read_stats(config) is not None:
            _, покритие = attach_to_youtube(config)
            report.metrics_matched = покритие
            say(f"{platform}: слепени метрики за {покритие} видеа")
        else:
            say(f"{platform}: ⚠ няма събрана статистика — метриките ще липсват")

    say(f"{platform}: {report.rows} записа → {output.name}")
    return report


def ingest_all(
    config: Config | None = None,
    *,
    platforms: list[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[IngestReport]:
    config = config or get_config()
    sources = load_sources()
    targets = platforms or ["web", "facebook", "youtube"]
    return [
        ingest_platform(platform, config, sources=sources, progress=progress)
        for platform in targets
    ]


def _normalize(
    raw: pd.DataFrame,
    platform: str,
    source_id: str,
    registry: pd.DataFrame,
    report: IngestReport,
) -> pd.DataFrame:
    """Привежда суровия лист към общите колони на платформения parquet."""
    columns = {str(c).strip().lower(): c for c in raw.columns}

    def column(*candidates: str) -> pd.Series:
        for candidate in candidates:
            if candidate in columns:
                return raw[columns[candidate]]
        return pd.Series("", index=raw.index, dtype="object")

    frame = pd.DataFrame(index=raw.index)
    frame["source_id"] = source_id
    frame["title"] = column("title").astype(str).str.strip()
    frame["text"] = column("text", "description", "body").astype(str).str.strip()
    frame["url"] = column("url", "link").astype(str).str.strip()
    frame["thumbnail_url"] = column("thumbnail", "image").astype(str).str.strip()

    # Датите са Unix секунди; неразчетените редове се броят и отпадат.
    timestamps = pd.to_numeric(column("date", "timestamp"), errors="coerce")
    frame["published_at"] = pd.to_datetime(timestamps, unit="s", utc=True, errors="coerce")

    if source_id in registry.index:
        entry = registry.loc[source_id]
        frame["outlet"] = entry["outlet"]
        frame["source_name"] = entry["name"]
    else:
        if source_id not in report.unknown_sources:
            report.unknown_sources.append(source_id)
        frame["outlet"] = f"сорс {source_id}"
        frame["source_name"] = f"сорс {source_id}"

    before = len(frame)
    frame = frame[frame["published_at"].notna()]
    report.dropped_no_date += before - len(frame)

    # Facebook няма заглавие — там текстът на публикацията играе тази роля.
    #
    # Последица, която трябва да се помни при всяко междуплатформено сравнение:
    # „заглавието“ във Facebook е системно по-дълго от истинско заглавие, затова
    # всички дължинни мерки (LIX, брой думи, натоварване) не са сравними между
    # Facebook и останалите платформи. Лексикалните дялове остават сравними.
    if platform == "facebook":
        frame["title"] = frame["text"]

    before = len(frame)
    frame = frame[(frame["title"].str.len() > 0) | (frame["text"].str.len() > 0)]
    report.dropped_no_text += before - len(frame)

    if platform == "youtube":
        frame["video_id"] = frame.apply(_extract_video_id, axis=1)

    frame["item_id"] = f"{platform}-" + frame["source_id"] + "-" + (
        frame.get("video_id", pd.Series(dtype=str)).fillna("")
        if platform == "youtube"
        else pd.Series("", index=frame.index)
    )
    # Ако видео идентификатор липсва, редът получава пореден номер, за да остане уникален.
    blanks = frame["item_id"].str.endswith("-")
    frame.loc[blanks, "item_id"] = (
        frame.loc[blanks, "item_id"] + pd.Series(range(int(blanks.sum())), index=frame.index[blanks]).astype(str)
    )
    return frame.reset_index(drop=True)


def _extract_video_id(row: pd.Series) -> str:
    for candidate in (row.get("url", ""), row.get("thumbnail_url", "")):
        if not isinstance(candidate, str):
            continue
        match = _YOUTUBE_ID.search(candidate)
        if match:
            return match.group(1)
    return ""


def _attach_thumbnails(
    frame: pd.DataFrame, config: Config, report: IngestReport
) -> pd.DataFrame:
    """Свързва всеки запис с локалния файл на неговия thumbnail.

    Файловете са подредени `thumbnails/<сорс>/<video_id>.jpg`, затова наличието
    се проверява по индекс на папката, а не с обръщение към диска за всеки ред.
    """
    root = config.paths.resolved("raw") / "youtube" / "thumbnails"
    if not root.exists():
        frame["image_path"] = ""
        return frame

    index: dict[tuple[str, str], str] = {}
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        for file in folder.iterdir():
            if file.is_file():
                index[(folder.name, file.stem)] = str(
                    file.relative_to(config.paths.resolved("raw"))
                )

    paths = [
        index.get((source_id, video_id), "")
        for source_id, video_id in zip(frame["source_id"], frame["video_id"])
    ]
    frame = frame.assign(image_path=paths)

    report.thumbnails_matched = int((frame["image_path"] != "").sum())
    report.thumbnails_missing = int((frame["image_path"] == "").sum())
    return frame
