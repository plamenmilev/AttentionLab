"""Изброяване на видеата от един YouTube канал през Data API v3.

`youtube_stats.py` взима статистика за **вече известни** видеа. Тук е обратното:
каналът е известен, а видеата — не. Нужно е, когато източник липсва от корпуса
или когато се окаже, че е събран грешният канал.

Пътят е три извиквания вместо търсене:

1. `channels.list` по псевдоним → идентификатор на плейлиста с качванията;
2. `playlistItems.list` по този плейлист → всички видеа, 50 на страница;
3. `videos.list` за точното време на публикуване, 50 на заявка.

Третата стъпка не е излишна: `playlistItems` дава времето на **добавяне** в
плейлиста, което при пренаредени или възстановени видеа се разминава с времето
на публикуване. Периодът трябва да се реже по второто.

**Квота.** И трите извиквания струват по 1 единица на заявка при дневна квота
10 000. Канал с 5 000 видеа излиза около 200 единици — два процента от деня.
Затова тук няма кеш и възобновяване, каквито има при Meta: цената не ги налага.

Плейлистът с качванията е подреден **обратно хронологично**, тъй че обхождането
спира веднага щом слезе под началото на периода, вместо да чете целия канал.

    python -m attentionlab.youtube_channel --handle @novinitenanova_official \\
        --source-id 400048 --since 2024-07-01 --until 2026-06-30
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .config import Config, get_config
from .console import writable_console
from .youtube_stats import api_key

CHANNELS_URL = "https://www.googleapis.com/youtube/v3/channels"
PLAYLIST_URL = "https://www.googleapis.com/youtube/v3/playlistItems"
VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"
PAGE_SIZE = 50  # максимумът, който API-то приема


@dataclass
class ChannelReport:
    """Отчет за едно изброяване."""

    handle: str = ""
    channel_id: str = ""
    channel_title: str = ""
    seen: int = 0
    in_period: int = 0
    quota_units: int = 0
    output: Path | None = None
    warnings: list[str] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        rows = [
            ("канал", f"{self.channel_title} ({self.handle})"),
            ("идентификатор", self.channel_id),
            ("прегледани видеа", f"{self.seen:,}".replace(",", " ")),
            ("в периода", f"{self.in_period:,}".replace(",", " ")),
            ("изразходвана квота", f"{self.quota_units} единици от 10 000"),
            ("записано в", str(self.output) if self.output else "—"),
        ]
        for warning in self.warnings:
            rows.append(("⚠", warning))
        return pd.DataFrame(rows, columns=["показател", "стойност"])


def _get(session, url: str, params: dict, report: ChannelReport, retries: int = 3):
    """GET с повторения при преходни грешки; всяка заявка се брои към квотата."""
    for attempt in range(retries + 1):
        response = session.get(url, params=params, timeout=30)
        report.quota_units += 1
        if response.status_code == 200:
            return response.json()
        if response.status_code in (403, 429):
            # 403 е и „изчерпана квота“, и „забранен ключ“ — текстът ги разделя.
            body = response.text[:200]
            if "quota" in body.lower():
                raise RuntimeError(f"изчерпана квота: {body}")
            raise RuntimeError(f"отказан достъп ({response.status_code}): {body}")
        if response.status_code >= 500 and attempt < retries:
            time.sleep(2 * (attempt + 1))
            continue
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
    raise RuntimeError("изчерпани опити")


def resolve_channel(session, handle: str, key: str, report: ChannelReport) -> str:
    """Псевдоним (`@име`) → идентификатор на плейлиста с качванията."""
    handle = handle if handle.startswith("@") else f"@{handle}"
    payload = _get(
        session,
        CHANNELS_URL,
        {"part": "contentDetails,snippet", "forHandle": handle, "key": key},
        report,
    )
    items = payload.get("items") or []
    if not items:
        raise RuntimeError(
            f"няма канал с псевдоним {handle} — провери го в адреса на канала"
        )
    item = items[0]
    report.channel_id = item["id"]
    report.channel_title = item.get("snippet", {}).get("title", "")
    report.handle = handle
    uploads = item["contentDetails"]["relatedPlaylists"]["uploads"]
    return uploads


def enumerate_ids(
    handle: str,
    *,
    since: str,
    until: str,
    config: Config | None = None,
    key: str | None = None,
    progress=None,
) -> tuple[dict[str, pd.Timestamp], ChannelReport]:
    """Само идентификаторите и времената им — без `videos.list`.

    За сверка това стига и е двойно по-евтино: `contentDetails.videoPublishedAt`
    в плейлиста вече е времето на публикуване, не на добавяне.
    """
    import requests

    config = config or get_config()
    key = key or api_key()
    if not key:
        raise RuntimeError("липсва YOUTUBE_API_KEY в `.env`")

    say = progress or (lambda message: None)
    report = ChannelReport()
    start = pd.Timestamp(since, tz="UTC")
    end = pd.Timestamp(until, tz="UTC") + pd.Timedelta(days=1)
    found: dict[str, pd.Timestamp] = {}

    with requests.Session() as session:
        uploads = resolve_channel(session, handle, key, report)
        say(f"канал: {report.channel_title} ({report.channel_id})")

        token, изчерпан = None, False
        while not изчерпан:
            payload = _get(
                session,
                PLAYLIST_URL,
                {"part": "contentDetails", "playlistId": uploads,
                 "maxResults": PAGE_SIZE, "pageToken": token, "key": key},
                report,
            )
            items = payload.get("items") or []
            report.seen += len(items)
            for item in items:
                details = item.get("contentDetails", {})
                stamp = pd.to_datetime(
                    details.get("videoPublishedAt"), utc=True, errors="coerce"
                )
                if pd.isna(stamp) or not (start <= stamp < end):
                    continue
                found[details["videoId"]] = stamp

            последно = pd.to_datetime(
                (items[-1].get("contentDetails", {}) if items else {}).get("videoPublishedAt"),
                utc=True, errors="coerce",
            )
            if items and pd.notna(последно) and последно < start:
                изчерпан = True
            token = payload.get("nextPageToken")
            if not token:
                изчерпан = True
            say(f"  прегледани {report.seen}, в периода {len(found)}")

    report.in_period = len(found)
    return found, report


def compare_channel(
    handle: str,
    source_id: int | str,
    *,
    since: str,
    until: str,
    config: Config | None = None,
) -> pd.DataFrame:
    """Сверява какво API-то вижда срещу вече събрания `.ods`, без да го пипа."""
    config = config or get_config()
    found, report = enumerate_ids(handle, since=since, until=until, config=config)

    path = config.paths.resolved("raw") / "youtube" / f"{source_id}.ods"
    ours: set[str] = set()
    if path.exists():
        table = pd.read_excel(path, engine="odf", usecols=["url"])
        ours = set(
            table["url"].astype(str).str.extract(r"v=([A-Za-z0-9_-]{11})")[0].dropna()
        )

    theirs = set(found)
    липсват, излишни = theirs - ours, ours - theirs
    return pd.DataFrame([{
        "медия": report.channel_title,
        "източник": source_id,
        "у нас": len(ours),
        "в API": len(theirs),
        "липсват у нас": len(липсват),
        "у нас, но не в API": len(излишни),
        "покритие": round(len(ours & theirs) / max(len(theirs), 1), 3),
        "квота": report.quota_units,
    }])


def collect_channel(
    handle: str,
    source_id: int | str,
    *,
    since: str,
    until: str,
    config: Config | None = None,
    key: str | None = None,
    merge: bool = True,
    progress=None,
) -> ChannelReport:
    """Изброява канала и записва `.ods` във вида, който поглъщането очаква."""
    import requests

    config = config or get_config()
    key = key or api_key()
    if not key:
        raise RuntimeError("липсва YOUTUBE_API_KEY в `.env`")

    say = progress or (lambda message: None)
    report = ChannelReport()
    start = pd.Timestamp(since, tz="UTC")
    end = pd.Timestamp(until, tz="UTC") + pd.Timedelta(days=1)

    with requests.Session() as session:
        uploads = resolve_channel(session, handle, key, report)
        say(f"канал: {report.channel_title} ({report.channel_id})")

        # --- 1. изброяване на плейлиста -----------------------------------
        video_ids: list[str] = []
        token, изчерпан = None, False
        while not изчерпан:
            payload = _get(
                session,
                PLAYLIST_URL,
                {
                    "part": "contentDetails",
                    "playlistId": uploads,
                    "maxResults": PAGE_SIZE,
                    "pageToken": token,
                    "key": key,
                },
                report,
            )
            items = payload.get("items") or []
            report.seen += len(items)
            for item in items:
                details = item.get("contentDetails", {})
                stamp = pd.to_datetime(details.get("videoPublishedAt"), utc=True, errors="coerce")
                if pd.isna(stamp):
                    continue  # частни или изтрити видеа нямат време
                video_ids.append(details["videoId"])

            # Плейлистът е обратно хронологичен: щом страницата свърши преди
            # началото на периода, по-нататък има само по-стари видеа.
            последно = pd.to_datetime(
                (items[-1].get("contentDetails", {}) if items else {}).get("videoPublishedAt"),
                utc=True, errors="coerce",
            )
            if items and pd.notna(последно) and последно < start:
                изчерпан = True
            token = payload.get("nextPageToken")
            if not token:
                изчерпан = True
            say(f"  прегледани {report.seen} видеа")

        # --- 2. точни времена и заглавия -----------------------------------
        rows: list[dict] = []
        for index in range(0, len(video_ids), PAGE_SIZE):
            chunk = video_ids[index : index + PAGE_SIZE]
            payload = _get(
                session,
                VIDEOS_URL,
                {"part": "snippet", "id": ",".join(chunk), "key": key},
                report,
            )
            for item in payload.get("items") or []:
                snippet = item.get("snippet", {})
                stamp = pd.to_datetime(snippet.get("publishedAt"), utc=True, errors="coerce")
                if pd.isna(stamp) or not (start <= stamp < end):
                    continue
                thumbnails = snippet.get("thumbnails", {})
                best = (
                    thumbnails.get("medium")
                    or thumbnails.get("high")
                    or thumbnails.get("default")
                    or {}
                )
                rows.append(
                    {
                        "title": snippet.get("title", ""),
                        "date": int(stamp.timestamp()),
                        "url": f"https://www.youtube.com/watch?v={item['id']}",
                        "source": str(source_id),
                        "thumbnail": best.get("url", ""),
                    }
                )

    frame = pd.DataFrame(rows, columns=["title", "date", "url", "source", "thumbnail"])

    # Вече събраните записи, които API-то вече не връща, се ЗАПАЗВАТ. Те са
    # изтрити или скрити след първоначалното събиране, но са били публикувани в
    # периода: изхвърлянето им би оставило само оцелелите и би изкривило всяка
    # мярка за това какво медиите са публикували.
    target = config.paths.resolved("raw") / "youtube" / f"{source_id}.ods"
    if merge and target.exists():
        старо = pd.read_excel(target, engine="odf")
        нови = set(frame["url"])
        само_старо = старо[~старо["url"].astype(str).isin(нови)]
        if not само_старо.empty:
            report.warnings.append(
                f"запазени {len(само_старо)} записа, които API-то вече не връща "
                "(изтрити или скрити след първото събиране)"
            )
            frame = pd.concat([frame, само_старо], ignore_index=True)

    frame = frame.drop_duplicates(subset="url").sort_values("date").reset_index(drop=True)
    report.in_period = len(frame)

    if frame.empty:
        report.warnings.append("нито едно видео в периода — провери канала и датите")
    else:
        обхват = pd.to_datetime(frame["date"], unit="s", utc=True)
        if обхват.min() > start + pd.Timedelta(days=31):
            report.warnings.append(
                f"първото видео е чак {обхват.min():%Y-%m}, а периодът започва "
                f"{start:%Y-%m} — каналът може да е по-млад от корпуса"
            )

    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_excel(target, engine="odf", index=False)
    report.output = target
    return report


def main(argv: list[str] | None = None) -> int:
    writable_console()
    parser = argparse.ArgumentParser(description="изброяване на YouTube канал")
    parser.add_argument("--handle", required=True, help="псевдоним, напр. @novinitenanova_official")
    parser.add_argument("--source-id", required=True, help="номер на източника от sources.yaml")
    parser.add_argument("--since", default="2024-07-01")
    parser.add_argument("--until", default="2026-06-30")
    args = parser.parse_args(argv)

    try:
        report = collect_channel(
            args.handle,
            args.source_id,
            since=args.since,
            until=args.until,
            progress=lambda message: print(message, flush=True),
        )
    except RuntimeError as error:
        print(f"провал: {error}", file=sys.stderr)
        return 1

    print()
    print(report.to_frame().to_string(index=False))
    print(
        "\nСледва: `python run_experiments.py --ingest` за поглъщане, после "
        "`python -m attentionlab.youtube_thumbs --all` за миниатюрите и "
        "събиране на гледанията."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
