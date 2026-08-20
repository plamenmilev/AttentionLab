"""Събиране на публичната статистика за YouTube видеата.

Корпусът съдържа само заглавия и дати. Гледанията, харесванията и коментарите
се вземат от YouTube Data API v3 по `video_id`, който вече е извлечен при
обработката на `.ods` файловете.

Квота: `videos.list` струва 1 единица и приема до 50 идентификатора наведнъж,
а дневната квота по подразбиране е 10 000 единици. 65 500 видеа излизат около
1 310 заявки — тоест целият корпус се събира в рамките на един ден квота.

Събирането е **възобновимо**: вече изтеглените идентификатори се пропускат, така
че прекъснато пускане се продължава без загуба.

⚠️ Стойностите са моментна снимка към момента на изтегляне, не към момента на
публикуване. Видео от 2024 г. е трупало гледания две години — това трябва да
се контролира при анализа (виж `age_days` в резултата).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

import pandas as pd

from .config import Config, get_config

API_URL = "https://www.googleapis.com/youtube/v3/videos"
BATCH_SIZE = 50  # максимумът, който API-то приема в една заявка
STATS_NAME = "youtube_stats"


@dataclass
class CollectionReport:
    """Отчет за едно пускане на събирането."""

    requested: int = 0
    already_known: int = 0
    fetched: int = 0
    missing: int = 0          # изтрити или скрити видеа
    api_calls: int = 0
    errors: list[str] = field(default_factory=list)
    output: Path | None = None

    def to_frame(self) -> pd.DataFrame:
        rows = [
            ("заявени видеа", f"{self.requested:,}".replace(",", " ")),
            ("вече събрани", f"{self.already_known:,}".replace(",", " ")),
            ("нови", f"{self.fetched:,}".replace(",", " ")),
            ("липсващи (изтрити/скрити)", str(self.missing)),
            ("заявки към API", str(self.api_calls)),
        ]
        if self.errors:
            rows.append(("грешки", "; ".join(self.errors[:3])))
        if self.output:
            rows.append(("файл", self.output.name))
        return pd.DataFrame(rows, columns=["показател", "стойност"])


def api_key() -> str | None:
    return os.environ.get("YOUTUBE_API_KEY") or None


def collect(
    config: Config | None = None,
    *,
    video_ids: Sequence[str] | None = None,
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
    pause_seconds: float = 0.0,
) -> CollectionReport:
    """Изтегля статистиката за подадените (или за всички налични) видеа."""
    config = config or get_config()
    say = progress or (lambda _message: None)
    report = CollectionReport()

    key = api_key()
    if not key:
        raise RuntimeError(
            "липсва YOUTUBE_API_KEY в .env — вземи ключ от Google Cloud Console "
            "(активирай „YouTube Data API v3“ за проекта си)"
        )

    if video_ids is None:
        video_ids = _all_video_ids(config)
    wanted = [v for v in dict.fromkeys(video_ids) if isinstance(v, str) and v.strip()]
    report.requested = len(wanted)

    existing = read_stats(config)
    known = set(existing["video_id"]) if existing is not None else set()
    pending = [v for v in wanted if v not in known]
    report.already_known = report.requested - len(pending)

    if limit is not None:
        pending = pending[:limit]

    if not pending:
        say("няма нови видеа за събиране")
        report.output = _stats_path(config)
        return report

    say(f"остават {len(pending)} видеа ({len(pending) // BATCH_SIZE + 1} заявки)")

    import requests

    collected: list[dict] = []
    session = requests.Session()

    for start in range(0, len(pending), BATCH_SIZE):
        chunk = pending[start : start + BATCH_SIZE]
        params = {
            "part": "statistics,contentDetails,snippet",
            "id": ",".join(chunk),
            "key": key,
        }
        try:
            response = session.get(API_URL, params=params, timeout=30)
            report.api_calls += 1
            if response.status_code != 200:
                message = f"HTTP {response.status_code}: {response.text[:200]}"
                report.errors.append(message)
                say(f"грешка: {message}")
                # 403 обикновено значи изчерпана квота — няма смисъл да продължаваме.
                if response.status_code in (403, 400):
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

        if (start // BATCH_SIZE) % 10 == 0:
            say(f"  {start + len(chunk)}/{len(pending)}")
        if pause_seconds:
            time.sleep(pause_seconds)

    report.fetched = len(collected)

    if collected:
        fresh = pd.DataFrame(collected)
        combined = (
            pd.concat([existing, fresh], ignore_index=True)
            if existing is not None
            else fresh
        )
        combined = combined.drop_duplicates("video_id", keep="last")
        report.output = _write_stats(combined, config)

    return report


def read_stats(config: Config | None = None) -> pd.DataFrame | None:
    config = config or get_config()
    path = _stats_path(config)
    return pd.read_parquet(path) if path.exists() else None


def attach_to_youtube(config: Config | None = None) -> tuple[pd.DataFrame, int]:
    """Слива събраната статистика в `youtube.parquet` и връща покритието.

    След това `config.yaml` може да сочи метриките като обикновени колони и
    експериментите A1–A4 (получено внимание) оживяват.
    """
    config = config or get_config()
    stats = read_stats(config)
    if stats is None or stats.empty:
        raise RuntimeError("още няма събрана статистика — пусни `collect()` първо")

    path = config.paths.resolved("interim") / "youtube.parquet"
    frame = pd.read_parquet(path)

    # Старите колони се махат, за да е сливането идемпотентно.
    drop = [c for c in stats.columns if c != "video_id" and c in frame.columns]
    frame = frame.drop(columns=drop)

    merged = frame.merge(stats, on="video_id", how="left")

    # Възрастта на видеото към момента на изтеглянето — задължителен контрол:
    # без нея по-старите видеа изглеждат по-успешни само защото са трупали
    # гледания по-дълго.
    if "fetched_at" in merged.columns:
        fetched = pd.to_datetime(merged["fetched_at"], utc=True, errors="coerce")
        published = pd.to_datetime(merged["published_at"], utc=True, errors="coerce")
        merged["age_days"] = (fetched - published).dt.total_seconds() / 86400.0

    merged.to_parquet(path, index=False)
    coverage = int(merged["view_count"].notna().sum()) if "view_count" in merged else 0
    return merged, coverage


def _parse_item(item: dict) -> dict:
    statistics = item.get("statistics", {})
    details = item.get("contentDetails", {})
    snippet = item.get("snippet", {})

    return {
        "video_id": item["id"],
        "view_count": _to_int(statistics.get("viewCount")),
        "like_count": _to_int(statistics.get("likeCount")),
        "comment_count": _to_int(statistics.get("commentCount")),
        "duration_s": _parse_duration(details.get("duration")),
        "channel_id": snippet.get("channelId"),
        "category_id": snippet.get("categoryId"),
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }


def _to_int(value) -> int | None:
    # Харесванията липсват, когато каналът ги е скрил — това е валидно състояние,
    # а не грешка, затова се пази като NaN вместо да се замества с нула.
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_duration(value: str | None) -> float | None:
    """ISO 8601 продължителност (`PT4M13S`) в секунди."""
    if not isinstance(value, str) or not value.startswith("PT"):
        return None
    total, number = 0.0, ""
    for char in value[2:]:
        if char.isdigit():
            number += char
        else:
            if not number:
                continue
            multiplier = {"H": 3600.0, "M": 60.0, "S": 1.0}.get(char, 0.0)
            total += float(number) * multiplier
            number = ""
    return total or None


def _all_video_ids(config: Config) -> list[str]:
    path = config.paths.resolved("interim") / "youtube.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"липсва {path} — пусни обработката на `.ods` файловете първо"
        )
    frame = pd.read_parquet(path, columns=["video_id"])
    return [v for v in frame["video_id"].dropna().unique().tolist() if v]


def _stats_path(config: Config) -> Path:
    return config.paths.resolved("interim") / f"{STATS_NAME}.parquet"


def _write_stats(frame: pd.DataFrame, config: Config) -> Path:
    path = _stats_path(config)
    frame.to_parquet(path, index=False)
    return path
