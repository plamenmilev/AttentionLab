"""Проверка дали пътната карта е в крак с резултатите.

Документът `docs/Experimental Roadmap.md` съдържа числа, преписани от пусканията
на експериментите. Те остаряват тихо: пуска се експеримент, резултатът се
променя, а документът продължава да твърди старото.

Този модул не пренаписва текста. Прозата в пътната карта е нейната стойност и
автоматичното ѝ съчиняване би я развалило. Вместо това той отговаря на три
въпроса:

* има ли експеримент, който липсва в документа;
* има ли описан експеримент, който вече не съществува;
* има ли резултат, произведен **след** последната промяна на документа.

Третото е същинската проверка. Останалите две са евтини и хващат разминавания
при добавяне или преименуване.

    python -m attentionlab.roadmap
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import Config, get_config
from .console import writable_console

ROADMAP = Path("docs") / "Experimental Roadmap.md"

#: Заглавие на експеримент в документа: „## S9 — Състав или поведение“.
HEADING = re.compile(r"^##\s+([A-ZА-Я]\d+)\s+—\s+(.+?)\s*(?:\*\(.*\)\*)?$", re.MULTILINE)

#: Формата на номер в пътната карта: буква и цифри. Същата, която HEADING
#: разпознава — оттам и смисълът ѝ тук. Пускане с идентификатор, който не може
#: да е номер (профилът на описанията), не е експеримент от картата и липсата му
#: в документа не е разминаване. Отчита се отделно, вместо да се премълчи:
#: тихото изключване би било точно провалът, който тази проверка предотвратява.
КОД = re.compile(r"^[A-ZА-Я]\d+$")


@dataclass
class RoadmapReport:
    stale: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    obsolete: list[str] = field(default_factory=list)
    #: Пускания извън пътната карта — виждат се, но не я обявяват за изостанала.
    outside: list[str] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)
    document: Path | None = None
    modified: datetime | None = None

    @property
    def ok(self) -> bool:
        return not (self.stale or self.missing or self.obsolete)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def summary(self) -> str:
        извън = (
            f" Извън картата: {', '.join(self.outside)}." if self.outside else ""
        )
        if self.ok:
            return "Пътната карта е в крак с резултатите." + извън
        parts = []
        if self.stale:
            parts.append(f"{len(self.stale)} с по-нови резултати: {', '.join(self.stale)}")
        if self.missing:
            parts.append(f"{len(self.missing)} липсват в документа: {', '.join(self.missing)}")
        if self.obsolete:
            parts.append(f"{len(self.obsolete)} описани, но вече ги няма: {', '.join(self.obsolete)}")
        return "; ".join(parts) + "." + извън


def check(config: Config | None = None, document: Path | None = None) -> RoadmapReport:
    """Сравнява описаните експерименти с последните им пускания."""
    from .dissertation_export import collect_latest

    config = config or get_config()
    document = document or (config.paths.resolved("tables").parent.parent / ROADMAP)
    if not document.exists():
        raise FileNotFoundError(f"няма такъв документ: {document}")

    text = document.read_text(encoding="utf-8")
    described = {match.group(1): match.group(2) for match in HEADING.finditer(text)}
    modified = datetime.fromtimestamp(document.stat().st_mtime, tz=timezone.utc)

    # Разрезите по платформа („E3 · facebook“) са пускания на един и същ
    # експеримент, не отделни експерименти: те се описват ВЪТРЕ в раздела на
    # родителя си, а не със свой. Без това свиване проверката ги обявява за
    # липсващи в документа и десет фалшиви тревоги заглушават истинските.
    #
    # Датата обаче се взима от най-новото пускане между родителя и разрезите:
    # ако разрез е пуснат след последната промяна на документа, разделът е
    # изостанал, дори обединеното пускане да е старо.
    свити: dict[str, object] = {}
    for ключ, run in collect_latest(config).items():
        родител = ключ.split(" · ")[0]
        предишен = свити.get(родител)
        if предишен is None or _executed(run) > _executed(предишен):
            свити[родител] = run
    runs = свити

    report = RoadmapReport(document=document, modified=modified)

    for experiment_id in sorted(set(described) | set(runs), key=_order):
        run = runs.get(experiment_id)
        executed = _executed(run)
        newer = bool(executed and executed > modified)

        if not КОД.match(experiment_id):
            report.outside.append(experiment_id)
            state = "извън пътната карта"
        elif experiment_id not in described:
            report.missing.append(experiment_id)
            state = "липсва в документа"
        elif run is None:
            report.obsolete.append(experiment_id)
            state = "описан, но няма пускане"
        elif newer:
            report.stale.append(experiment_id)
            state = "резултатът е по-нов"
        else:
            state = "в крак"

        report.rows.append(
            {
                "№": experiment_id,
                "заглавие": (run.title if run else described.get(experiment_id, ""))[:52],
                "последно пускане": executed.strftime("%Y-%m-%d %H:%M") if executed else "—",
                "състояние": state,
            }
        )

    return report


def _executed(run) -> datetime | None:
    if run is None:
        return None
    stamp = run.executed
    if not stamp:
        # Липсва запис за времето — папката носи времевия печат в името си.
        match = re.search(r"_(\d{8})-(\d{6})$", run.tables_dir.name)
        if not match:
            return None
        stamp = f"{match.group(1)}T{match.group(2)}"
        return datetime.strptime(stamp, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
    try:
        parsed = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _order(experiment_id: str) -> tuple[int, int]:
    """Подредба по група, после по номер — както се четат в документа."""
    groups = {"A": 0, "B": 1, "C": 2, "S": 3, "E": 4, "F": 5}
    prefix, number = experiment_id[0], experiment_id[1:]
    return groups.get(prefix, 9), int(number) if number.isdigit() else 0


def main(argv: list[str] | None = None) -> int:
    writable_console()
    argv = list(sys.argv[1:] if argv is None else argv)
    document = Path(argv[0]) if argv else None

    report = check(document=document)
    print(f"документ: {report.document}")
    print(f"променен: {report.modified:%Y-%m-%d %H:%M} UTC\n")
    print(report.to_frame().to_string(index=False))
    print(f"\n{report.summary()}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
