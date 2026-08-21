"""Внасяне на резултатите от Meta Content Library в общия експорт.

Facebook частта не се смята тук. Тя се изпълнява в изследователската среда на
Meta (VRE), откъдето навън излиза единствено ноутбук с агрегати — markdown
таблици и вградени фигури. Данни на ниво публикация не напускат средата и не
могат да бъдат преизчислени локално.

Затова този модул не анализира нищо: той разопакова изнесения ноутбук и го
записва в същия вид, в който всеки локален експеримент оставя следа — таблици,
фигури и манифест. Оттам нататък `dissertation_export` не прави разлика между
резултат, смятан тук, и резултат, донесен отвън.

Провенансът се пази явно: манифестът записва името и датата на ноутбука, от
който идват числата, защото те не са възпроизводими с локалния код.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import Config, get_config

#: Идентификатор на групата в експорта. Отделен от S/E номерата, защото тези
#: резултати идват от друга среда и не се преизчисляват с `run_experiments.py`.
EXPERIMENT_ID = "F1"

TITLE = "Facebook: предлагане и получено внимание (Meta Content Library)"
QUESTION = (
    "Какви езикови характеристики съпътстват вниманието във Facebook и "
    "различават ли се медиите по стратегия?"
)

#: Заглавия, които носят числа за текста. Останалите markdown клетки (уводът,
#: разделителят „Фигури“) не стават таблици.
SKIP_HEADINGS = {"Фигури"}


@dataclass
class ImportReport:
    tables: int = 0
    figures: int = 0
    rows: int = 0
    source: str = ""
    folder: Path | None = None

    def to_frame(self) -> pd.DataFrame:
        rows = [
            ("таблици", str(self.tables)),
            ("фигури", str(self.figures)),
            ("публикации в основата", f"{self.rows:,}".replace(",", " ")),
            ("източник", self.source),
        ]
        if self.folder:
            rows.append(("папка", str(self.folder)))
        return pd.DataFrame(rows, columns=["показател", "стойност"])


def find_notebook(config: Config | None = None) -> Path | None:
    """Последният изнесен ноутбук с резултати, ако има такъв."""
    config = config or get_config()
    # `data/raw` → корен на проекта → `vre`.
    folder = config.paths.resolved("raw").parent.parent / "vre"
    candidates = sorted(
        folder.glob("*РЕЗУЛТАТИ*.ipynb"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    return candidates[0] if candidates else None


def parse_notebook(path: Path) -> tuple[list[tuple[str, pd.DataFrame]], list[tuple[str, bytes]], dict]:
    """Разделя ноутбука на таблици, фигури и данни за извадката."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]

    tables: list[tuple[str, pd.DataFrame]] = []
    figures: list[tuple[str, bytes]] = []
    meta: dict[str, str] = {}

    for cell in cells:
        body = "".join(cell["source"])

        if "data:image/png;base64," in body:
            title = _heading(body) or f"фигура {len(figures) + 1}"
            payload = body.split("base64,", 1)[1].split(")", 1)[0]
            try:
                figures.append((title, base64.b64decode(payload)))
            except Exception:
                continue
            continue

        # Уводната клетка носи периода и обема — те стават метрики.
        for key in ("Публикации в основата", "Страници", "Период", "Изпълнено"):
            match = re.search(rf"^-\s*{key}:\s*(.+)$", body, flags=re.MULTILINE)
            if match:
                meta[key.lower()] = match.group(1).strip()

        heading = _heading(body)
        if heading is None or heading in SKIP_HEADINGS:
            continue
        table = _markdown_table(body)
        if table is not None and not table.empty:
            tables.append((heading, table))

    return tables, figures, meta


def import_results(
    path: Path | None = None, config: Config | None = None
) -> ImportReport:
    """Записва резултатите от ноутбука като пускане в `outputs/`."""
    config = config or get_config()
    path = path or find_notebook(config)
    if path is None or not path.exists():
        raise FileNotFoundError(
            "няма изнесен ноутбук с резултати в `vre/` — изнеси "
            "`AttentionLab_Facebook_РЕЗУЛТАТИ.ipynb` от средата на Meta"
        )

    tables, figures, meta = parse_notebook(path)
    if not tables:
        raise ValueError(f"{path.name} не съдържа нито една markdown таблица")

    stamp = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    table_folder = config.paths.resolved("tables") / f"{EXPERIMENT_ID}_{stamp}"
    figure_folder = config.paths.resolved("figures") / f"{EXPERIMENT_ID}_{stamp}"
    table_folder.mkdir(parents=True, exist_ok=True)
    if figures:
        figure_folder.mkdir(parents=True, exist_ok=True)

    from .export import to_latex

    for name, table in tables:
        base = table_folder / _slug(name)
        table.to_csv(base.with_suffix(".csv"), index=False, encoding="utf-8-sig")
        try:
            base.with_suffix(".tex").write_text(
                to_latex(table, caption=name, label=f"tab:{EXPERIMENT_ID}-{_slug(name)}"),
                encoding="utf-8",
            )
        except Exception:
            pass  # LaTeX е удобство; CSV вече е записан

    for name, payload in figures:
        (figure_folder / f"{_slug(name)}.png").write_bytes(payload)

    rows = _int_or_zero(meta.get("публикации в основата", ""))
    manifest = {
        "експеримент": EXPERIMENT_ID,
        "заглавие": TITLE,
        "изпълнен": datetime.now(timezone.utc).isoformat(),
        "обобщение": _summary(tables, meta),
        "параметри": {
            "източник": path.name,
            "изпълнен в средата на Meta": meta.get("изпълнено", "неизвестно"),
            "период": meta.get("период", "неизвестен"),
        },
        "метрики": _metrics(tables, meta),
        "бележки": _notes(path, meta),
        "таблици": [name for name, _ in tables],
        "фигури": [name for name, _ in figures],
    }
    (table_folder / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return ImportReport(
        tables=len(tables),
        figures=len(figures),
        rows=rows,
        source=path.name,
        folder=table_folder,
    )


# --- разбор ---------------------------------------------------------------


def _heading(body: str) -> str | None:
    match = re.search(r"^#{1,4}\s+(.+)$", body, flags=re.MULTILINE)
    return match.group(1).strip() if match else None


def _markdown_table(body: str) -> pd.DataFrame | None:
    """Първата markdown таблица в клетката."""
    rows = [line.strip() for line in body.splitlines() if line.strip().startswith("|")]
    rows = [r for r in rows if not re.fullmatch(r"\|[\s:|-]+\|", r)]
    if len(rows) < 2:
        return None

    parsed = [[cell.strip() for cell in row.strip("|").split("|")] for row in rows]
    width = len(parsed[0])
    parsed = [r for r in parsed if len(r) == width]
    if len(parsed) < 2:
        return None

    frame = pd.DataFrame(parsed[1:], columns=parsed[0])
    for column in frame.columns:
        numeric = pd.to_numeric(frame[column], errors="coerce")
        # Колона се приема за числова само ако почти всичко в нея е число;
        # иначе „2023-07“ и подобни се превръщат в NaN и таблицата се разпада.
        if numeric.notna().mean() > 0.9:
            frame[column] = numeric
    return frame


def _summary(tables: list[tuple[str, pd.DataFrame]], meta: dict) -> str:
    parts = []
    if meta.get("публикации в основата") and meta.get("страници"):
        parts.append(
            f"{meta['публикации в основата']} публикации от "
            f"{meta['страници']} страници"
        )
    if meta.get("период"):
        parts.append(f"период {meta['период']}")

    for name, table in tables:
        if "Обобщение" in name and {"показател", "стойност"} <= set(table.columns):
            lookup = dict(zip(table["показател"].astype(str), table["стойност"]))
            if "R² пълен модел" in lookup:
                parts.append(f"R² на пълния модел {lookup['R² пълен модел']}")
            break

    return "; ".join(parts) + "." if parts else "Резултати от Meta Content Library."


def _metrics(tables: list[tuple[str, pd.DataFrame]], meta: dict) -> dict[str, float]:
    metrics: dict[str, float] = {}
    rows = _int_or_zero(meta.get("публикации в основата", ""))
    if rows:
        metrics["публикации"] = float(rows)
    pages = _int_or_zero(meta.get("страници", ""))
    if pages:
        metrics["страници"] = float(pages)

    for name, table in tables:
        if "Обобщение" in name and {"показател", "стойност"} <= set(table.columns):
            for key, value in zip(table["показател"].astype(str), table["стойност"]):
                number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
                if pd.notna(number) and key not in ("публикации", "страници"):
                    metrics[key] = float(number)
    return metrics


def _notes(path: Path, meta: dict) -> list[str]:
    return [
        "Числата идват от изследователската среда на Meta (VRE) и не са "
        f"възпроизводими локално: източник `{path.name}`, изпълнен "
        f"{meta.get('изпълнено', 'на неизвестна дата')}.",
        "Изнасят се само агрегати. Средата премахва изхода на клетките при "
        "изнасяне, затова резултатите пътуват като markdown и изображения.",
        "Съответствието между страниците тук и медиите в останалия корпус е "
        "установено по потребителско име и адрес — двата източника нямат общ "
        "идентификатор.",
        "Facebook няма поле заглавие: публикацията е текст. Затова числата за "
        "когнитивно натоварване и дължина тук са сравними **между медиите вътре "
        "във Facebook**, но не и с уеб или YouTube, където се мери заглавие.",
    ]


def _int_or_zero(text: str) -> int:
    digits = re.sub(r"[^\d]", "", text)
    return int(digits) if digits else 0


def _slug(text: str) -> str:
    keep = [ch if ch.isalnum() or ch in " -_" else "" for ch in text]
    return "".join(keep).strip().replace(" ", "_").lower()[:60] or "table"
