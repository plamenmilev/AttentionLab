"""Събиране на описанията и етикетите на YouTube видеата.

Корпусът, събран от `.ods` файловете, съдържа само `title`, `date`, `url`,
`source` и `thumbnail`. Полето `text` в `youtube.parquet` е празно за всичките
88 494 записа, защото описание никога не е било извличано. Този модул го
попълва от `videos.list?part=snippet` — същата заявка, която `youtube_stats`
вече прави за статистиката, но там от snippet-а се пазят само `channelId` и
`categoryId`.

Защо отделен файл, а не разширяване на `youtube_stats`
------------------------------------------------------
`collect()` в `youtube_stats` пропуска вече изтеглените идентификатори, тъй че
добавянето на едно поле там няма да го попълни със задна дата — трябва да се
изтегли наново. А повторното изтегляне би презаписало `view_count` с днешната
стойност и всички публикувани резултати от групи Д и Е биха престанали да
съответстват на числата, с които са произведени. Затова описанията отиват в
собствен файл: `youtube_descriptions.parquet`. Снимката на гледанията остава
недокосната.

Квота
-----
`videos.list` струва 1 единица за до 50 идентификатора. Четирите канала от
доклада (БТА, Bulgaria ON AIR, БНТ Новини, Новините на NOVA) са 52 741 видеа,
тоест около 1 055 заявки при дневна квота 10 000. Целият корпус от 88 494
видеа е 1 770 заявки — също в рамките на един ден.

Етикетите (`snippet.tags`) се пазят отделно от описанието
---------------------------------------------------------
API-то връща `tags` публично, макар интерфейсът да не ги показва. Това е
буквално „наборът от ключови думи“, за който пита хипотезата — но е отделно
поле, а не част от описанието. Смесването им би направило хипотезата
невярна по устройство: ако описанието се изпразва, а етикетите поемат
ключовите думи, това е пренос между полета, не опростяване на текста.
Двете се мерят поотделно именно за да е различимо кое от двете става.

⚠️ Описанието е текущото, не онова при публикуване. YouTube не пази история на
редакциите и няма как да се възстанови. За напречен срез това е без значение;
за твърдение за промяна във времето е ограничение, което се обявява — затова
`fetched_at` се записва на всеки ред.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

from .config import Config, get_config
from .console import writable_console
from .youtube_stats import api_key

API_URL = "https://www.googleapis.com/youtube/v3/videos"
BATCH_SIZE = 50           # максимумът, който API-то приема в една заявка
FLUSH_EVERY = 20          # заявки между два записа на диска
NAME = "youtube_descriptions"

# Четирите канала на доклада. Подборът е за максимален вътрешен контраст, не
# за представителност: БТА е най-големият обем, Bulgaria ON AIR копира
# заглавието в 74.8% от двойките, БНТ — в 4.3%, а Новините на NOVA е с
# медианна продължителност 104 секунди срещу 1 451 при БНТ. Тоест разрезът
# държи едновременно двата вида канал (къси материали срещу цели емисии) и
# двата вида кросплатформена практика (пренасяне срещу преформулиране).
REPORT_OUTLETS = ("БТА", "Bulgaria ON AIR", "БНТ Новини", "Новините на NOVA")


@dataclass
class DescriptionReport:
    """Отчет за едно пускане на събирането."""

    requested: int = 0
    already_known: int = 0
    fetched: int = 0
    missing: int = 0          # изтрити, скрити или частни видеа
    api_calls: int = 0
    empty_descriptions: int = 0
    without_tags: int = 0
    errors: list[str] = field(default_factory=list)
    output: Path | None = None

    def to_frame(self) -> pd.DataFrame:
        def number(value: int) -> str:
            return f"{value:,}".replace(",", " ")

        rows = [
            ("заявени видеа", number(self.requested)),
            ("вече събрани", number(self.already_known)),
            ("нови", number(self.fetched)),
            ("липсващи (изтрити/скрити)", number(self.missing)),
            ("заявки към API", number(self.api_calls)),
            ("празно описание", number(self.empty_descriptions)),
            ("без етикети", number(self.without_tags)),
        ]
        if self.errors:
            rows.append(("грешки", "; ".join(self.errors[:3])))
        if self.output:
            rows.append(("файл", self.output.name))
        return pd.DataFrame(rows, columns=["показател", "стойност"])


def collect(
    config: Config | None = None,
    *,
    outlets: Sequence[str] | None = REPORT_OUTLETS,
    video_ids: Sequence[str] | None = None,
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
    pause_seconds: float = 0.0,
) -> DescriptionReport:
    """Изтегля описанията и етикетите за подадените (или за избрани) медии.

    Събирането е възобновимо: вече изтеглените идентификатори се пропускат и
    диска се записва на всеки `FLUSH_EVERY` заявки, тъй че прекъснато пускане
    се продължава без загуба.
    """
    config = config or get_config()
    say = progress or (lambda _message: None)
    report = DescriptionReport()

    key = api_key()
    if not key:
        raise RuntimeError(
            "липсва YOUTUBE_API_KEY в .env — вземи ключ от Google Cloud Console "
            "(активирай „YouTube Data API v3“ за проекта си)"
        )

    if video_ids is None:
        video_ids = _video_ids(config, outlets)
    wanted = [v for v in dict.fromkeys(video_ids) if isinstance(v, str) and v.strip()]
    report.requested = len(wanted)

    existing = read_descriptions(config)
    known = set(existing["video_id"]) if existing is not None else set()
    pending = [v for v in wanted if v not in known]
    report.already_known = report.requested - len(pending)

    if limit is not None:
        pending = pending[:limit]

    if not pending:
        say("няма нови видеа за събиране")
        report.output = _path(config)
        return report

    calls = (len(pending) + BATCH_SIZE - 1) // BATCH_SIZE
    say(f"остават {len(pending)} видеа ({calls} заявки, {calls} квотни единици)")

    import requests

    collected: list[dict] = []
    session = requests.Session()
    flushed = 0

    for start in range(0, len(pending), BATCH_SIZE):
        chunk = pending[start : start + BATCH_SIZE]
        params = {"part": "snippet", "id": ",".join(chunk), "key": key}
        try:
            response = session.get(API_URL, params=params, timeout=30)
            report.api_calls += 1
            if response.status_code != 200:
                message = f"HTTP {response.status_code}: {response.text[:200]}"
                report.errors.append(message)
                say(f"грешка: {message}")
                # 403 обикновено значи изчерпана квота — няма смисъл да се продължава.
                if response.status_code in (400, 403):
                    break
                continue
            payload = response.json()
        except Exception as exc:  # мрежов проблем — записваме събраното дотук
            report.errors.append(f"{type(exc).__name__}: {exc}")
            break

        returned = {item["id"] for item in payload.get("items", [])}
        report.missing += len(set(chunk) - returned)

        for item in payload.get("items", []):
            collected.append(_parse_item(item))

        done = start + len(chunk)
        if (start // BATCH_SIZE) % 10 == 0:
            say(f"  {done}/{len(pending)}")

        # Записът на всеки FLUSH_EVERY заявки е разликата между „прекъснато“
        # и „загубено“: при изчерпана квота или паднала мрежа събраното дотук
        # остава на диска и следващото пускане продължава оттам.
        if collected and (start // BATCH_SIZE) % FLUSH_EVERY == FLUSH_EVERY - 1:
            existing = _merge_and_write(existing, collected[flushed:], config)
            flushed = len(collected)

        if pause_seconds:
            time.sleep(pause_seconds)

    report.fetched = len(collected)

    if collected:
        if flushed < len(collected):
            existing = _merge_and_write(existing, collected[flushed:], config)
        report.output = _path(config)
        fresh = pd.DataFrame(collected)
        report.empty_descriptions = int((fresh["description"].str.strip() == "").sum())
        report.without_tags = int((fresh["tag_count"] == 0).sum())

    return report


def read_descriptions(config: Config | None = None) -> pd.DataFrame | None:
    config = config or get_config()
    path = _path(config)
    return pd.read_parquet(path) if path.exists() else None


def coverage(config: Config | None = None) -> pd.DataFrame:
    """Покритие по медии — колко от видеата на всяка медия имат описание.

    Тази таблица се чете преди всяко твърдение: разрезът е четири канала, а
    `youtube.parquet` е единайсет. Число, смятано върху обединението, би
    описвало покритието на събирането, не поведението на медиите.
    """
    config = config or get_config()
    frame = pd.read_parquet(
        config.paths.resolved("interim") / "youtube.parquet",
        columns=["video_id", "outlet"],
    )
    descriptions = read_descriptions(config)
    if descriptions is None:
        frame["описание"] = False
    else:
        have = set(descriptions.loc[descriptions["description"].str.strip() != "", "video_id"])
        frame["описание"] = frame["video_id"].isin(have)

    table = (
        frame.groupby("outlet")
        .agg(видеа=("video_id", "size"), с_описание=("описание", "sum"))
        .reset_index()
    )
    table["покритие"] = (table["с_описание"] / table["видеа"]).round(4)
    return table.sort_values("с_описание", ascending=False).reset_index(drop=True)


def attach_to_youtube(config: Config | None = None) -> tuple[pd.DataFrame, int]:
    """Слива описанията в `youtube.parquet` като собствени колони.

    Полето `text` нарочно **не** се пипа. То е празно за целия корпус, а
    описанията покриват само разреза от четири канала; попълването на `text`
    за част от редовете би направило празнотата двусмислена — „медията не е
    написала описание“ и „ние не сме го извлекли“ биха изглеждали еднакво.
    Колоната `description_fetched_at` държи разликата видима.
    """
    config = config or get_config()
    descriptions = read_descriptions(config)
    if descriptions is None or descriptions.empty:
        raise RuntimeError("още няма събрани описания — пусни `collect()` първо")

    path = config.paths.resolved("interim") / "youtube.parquet"
    frame = pd.read_parquet(path)

    # Старите колони се махат, за да е сливането идемпотентно.
    drop = [c for c in descriptions.columns if c != "video_id" and c in frame.columns]
    frame = frame.drop(columns=drop)

    merged = frame.merge(descriptions, on="video_id", how="left")
    merged.to_parquet(path, index=False)
    filled = int(merged["description_fetched_at"].notna().sum())
    return merged, filled


def _parse_item(item: dict) -> dict:
    snippet = item.get("snippet", {})
    tags = snippet.get("tags") or []
    description = snippet.get("description") or ""

    return {
        "video_id": item["id"],
        "description": description,
        "description_chars": len(description),
        # Заглавието от API-то се пази отделно от онова в `.ods` файла: двете
        # се разминават, когато редакцията е преименувала видеото след
        # събирането, и разминаването само по себе си е измеримо.
        "api_title": snippet.get("title") or "",
        "tags": tags,
        "tag_count": len(tags),
        "default_audio_language": snippet.get("defaultAudioLanguage"),
        "live_broadcast_content": snippet.get("liveBroadcastContent"),
        "api_published_at": snippet.get("publishedAt"),
        "description_fetched_at": datetime.now(timezone.utc).isoformat(),
    }


def _video_ids(config: Config, outlets: Sequence[str] | None) -> list[str]:
    path = config.paths.resolved("interim") / "youtube.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"липсва {path} — пусни обработката на `.ods` файловете първо"
        )
    frame = pd.read_parquet(path, columns=["video_id", "outlet"])
    if outlets:
        unknown = set(outlets) - set(frame["outlet"].unique())
        if unknown:
            raise ValueError(
                "непознати медии: " + ", ".join(sorted(unknown))
                + "; налични: " + ", ".join(sorted(frame['outlet'].dropna().unique()))
            )
        frame = frame[frame["outlet"].isin(outlets)]
    return [v for v in frame["video_id"].dropna().unique().tolist() if v]


def _path(config: Config) -> Path:
    return config.paths.resolved("interim") / f"{NAME}.parquet"


def _merge_and_write(
    existing: pd.DataFrame | None, fresh_rows: list[dict], config: Config
) -> pd.DataFrame:
    if not fresh_rows:
        return existing if existing is not None else pd.DataFrame()
    fresh = pd.DataFrame(fresh_rows)
    combined = (
        pd.concat([existing, fresh], ignore_index=True)
        if existing is not None and not existing.empty
        else fresh
    )
    combined = combined.drop_duplicates("video_id", keep="last")
    combined.to_parquet(_path(config), index=False)
    return combined


def main(argv: list[str] | None = None) -> int:
    writable_console()
    parser = argparse.ArgumentParser(
        description="Сваля описанията и етикетите на YouTube видеата.",
    )
    parser.add_argument(
        "--outlets", nargs="*", default=list(REPORT_OUTLETS),
        help="медии по канонично име; без стойност = всички единайсет",
    )
    parser.add_argument("--all", action="store_true",
                        help="целият YouTube корпус (88 494 видеа, 1 770 заявки)")
    parser.add_argument("--limit", type=int, default=None,
                        help="само първите N видеа — за пробно пускане")
    parser.add_argument("--pause", type=float, default=0.0,
                        help="пауза между заявките, сек")
    parser.add_argument("--attach", action="store_true",
                        help="слива събраното в youtube.parquet след събирането")
    parser.add_argument("--coverage", action="store_true",
                        help="само отпечатва покритието по медии и излиза")
    args = parser.parse_args(argv)

    config = get_config()

    if args.coverage:
        print(coverage(config).to_string(index=False))
        return 0

    outlets = None if args.all else (args.outlets or None)
    report = collect(config, outlets=outlets, limit=args.limit,
                     pause_seconds=args.pause, progress=print)
    print()
    print(report.to_frame().to_string(index=False))

    if report.errors:
        print()
        for message in report.errors[:5]:
            print(f"  ⚠ {message}")

    if args.attach and report.output is not None:
        _, filled = attach_to_youtube(config)
        print(f"\nслети в youtube.parquet: {filled} реда с описание")

    print()
    print(coverage(config).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
