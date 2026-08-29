"""Сваляне на YouTube миниатюрите, с които се захранва визуалната модалност.

Суровите таблици носят линк към миниатюрата, но не и самото изображение. Без
него C1, S7, S8 и визуалната част на E2 нямат вход — затова този модул е първата
стъпка след поглъщането на данните, а не помощен скрипт.

Идентификаторът на видеото се извлича от самия линк
(`.../vi/<video_id>/mqdefault.jpg`) и става име на файла. Така подредбата съвпада
с очакваната от `ingest._attach_thumbnails`:

    data/raw/youtube/thumbnails/<сорс>/<video_id>.jpg

и свързването после е просто търсене в индекс, без нито едно обръщение към
мрежата.

Свалянето е бавно нарочно. Между заявките има пауза със случайна добавка, а при
429 или 5xx изчакването се удвоява — 65 500 бързи заявки към `i.ytimg.com` биха
изглеждали като злоупотреба и биха довели до блокиране на адреса.

Пуска се така:

    python -m attentionlab.youtube_thumbs --all
    python -m attentionlab.youtube_thumbs data/raw/youtube/400002.ods

Прекъсването е безопасно: логът се дописва ред по ред и следващото пускане
прескача вече свалените.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import requests

from .config import Config, get_config
from .console import writable_console

#: `.../vi/<video_id>/mqdefault.jpg` → video_id. Вариантът `vi_webp` се среща
#: при по-нови записи и сочи същото видео.
VIDEO_ID = re.compile(r"/vi(?:_webp)?/([A-Za-z0-9_-]{6,})/")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

LOG_FIELDS = ["timestamp", "video_id", "status", "http_code", "bytes", "file", "url", "error"]


class PermanentError(Exception):
    """Грешка без смисъл от повторен опит — например 404 при изтрито видео."""

    def __init__(self, message: str, status_code: int | str = ""):
        super().__init__(message)
        self.status_code = status_code


def short_error(error: BaseException, limit: int = 140) -> str:
    """Съкратен текст на грешката — иначе конзолата се задръства."""
    message = " ".join(str(error).split())
    return message if len(message) <= limit else message[: limit - 1] + "…"


# --------------------------------------------------------------------------
#  Вход
# --------------------------------------------------------------------------


def extract_video_id(url: str) -> str | None:
    match = VIDEO_ID.search(url)
    return match.group(1) if match else None


def load_links(path: Path, column: str) -> list[tuple[str, str]]:
    """Двойки (video_id, url) без повторения, в реда от файла."""
    suffix = path.suffix.lower()

    if suffix in (".csv", ".tsv"):
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter=delimiter))
        if not rows or column not in rows[0]:
            raise KeyError(f"няма колона „{column}“; налични: {list(rows[0]) if rows else '—'}")
        values = [row[column] for row in rows]
    else:
        import pandas as pd

        frame = pd.read_excel(path, engine="odf" if suffix == ".ods" else None)
        if column not in frame.columns:
            raise KeyError(f"няма колона „{column}“; налични: {list(frame.columns)}")
        values = frame[column].dropna().astype(str).tolist()

    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    unparsed = 0

    for raw in values:
        url = str(raw).strip()
        if not url or url.lower() == "nan":
            continue
        video_id = extract_video_id(url)
        if not video_id:
            unparsed += 1
            continue
        if video_id in seen:
            continue
        seen.add(video_id)
        pairs.append((video_id, url))

    if unparsed:
        print(f"    [!] {unparsed} реда с непознат формат на линка")
    return pairs


# --------------------------------------------------------------------------
#  Лог
# --------------------------------------------------------------------------


class DownloadLog:
    """CSV лог, по един ред на изображение.

    Дописва се, за да оцелее между пусканията, и се изпразва след всеки ред —
    при прекъсване с Ctrl+C логът остава пълен и следващото пускане знае докъде
    е стигнало.
    """

    def __init__(self, path: Path):
        self.path = path
        fresh = not path.exists() or path.stat().st_size == 0
        self._handle = path.open("a", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._handle, fieldnames=LOG_FIELDS)
        if fresh:
            self._writer.writeheader()
            self._handle.flush()

    def write(self, video_id, status, url, http_code="", size="", file="", error=""):
        self._writer.writerow(
            {
                "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                "video_id": video_id,
                "status": status,
                "http_code": http_code,
                "bytes": size,
                "file": file,
                "url": url,
                "error": error,
            }
        )
        self._handle.flush()

    def completed(self) -> set[str]:
        if not self.path.exists():
            return set()
        with self.path.open(encoding="utf-8", newline="") as handle:
            return {
                row.get("video_id", "")
                for row in csv.DictReader(handle)
                if row.get("status") == "OK"
            }

    def close(self) -> None:
        self._handle.close()


# --------------------------------------------------------------------------
#  Сваляне
# --------------------------------------------------------------------------


def download_one(session, url, destination, *, timeout, retries, backoff, max_sleep):
    """Сваля едно изображение. Връща (код, байтове) или хвърля грешка."""
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            response = session.get(url, timeout=timeout, stream=True)

            if response.status_code == 429 or 500 <= response.status_code < 600:
                response.close()
                wait = backoff * (2 ** (attempt - 1))
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    wait = max(wait, int(retry_after))
                wait = min(wait, max_sleep)
                if attempt < retries:
                    print(f"    HTTP {response.status_code} — чакам {wait:.0f}s "
                          f"({attempt}/{retries})")
                    time.sleep(wait)
                    continue
                raise requests.HTTPError(f"HTTP {response.status_code}", response=response)

            if response.status_code != 200:
                code = response.status_code
                response.close()
                # 404 значи изтрито или скрито видео — повторният опит е загубено време.
                raise PermanentError(f"HTTP {code}", code)

            content_type = response.headers.get("Content-Type", "")
            if content_type and not content_type.startswith("image/"):
                response.close()
                raise ValueError(f"неочакван Content-Type: {content_type}")

            # Пише се в `.part` и се преименува — така на диска никога не остава
            # недосвален файл, който следващото пускане би сметнало за готов.
            partial = destination.with_suffix(destination.suffix + ".part")
            size = 0
            with partial.open("wb") as handle:
                for chunk in response.iter_content(8192):
                    handle.write(chunk)
                    size += len(chunk)
            response.close()

            if size == 0:
                partial.unlink(missing_ok=True)
                raise ValueError("празен отговор (0 байта)")

            partial.replace(destination)
            return response.status_code, size

        except PermanentError:
            raise
        except (requests.RequestException, ValueError, OSError) as error:
            last_error = error
            if attempt < retries:
                wait = min(backoff * (2 ** (attempt - 1)), max_sleep)
                print(f"    {short_error(error)} — чакам {wait:.0f}s ({attempt}/{retries})")
                time.sleep(wait)

    raise last_error or RuntimeError("неуспешно сваляне")


def fetch_source(
    source: Path,
    destination: Path,
    *,
    column: str = "thumbnail",
    delay: float = 1.5,
    jitter: float = 0.7,
    retries: int = 3,
    backoff: float = 5.0,
    max_sleep: float = 120.0,
    timeout: float = 20.0,
    limit: int = 0,
    force: bool = False,
) -> dict[str, int]:
    """Сваля миниатюрите за един източник и връща броевете."""
    links = load_links(source, column)
    if limit:
        links = links[:limit]
    if not links:
        return {"ok": 0, "прескочени": 0, "неуспешни": 0}

    destination.mkdir(parents=True, exist_ok=True)
    log = DownloadLog(destination / "download_log.csv")
    done = set() if force else log.completed()

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "image/*,*/*"})

    counts = {"ok": 0, "прескочени": 0, "неуспешни": 0}
    try:
        for position, (video_id, url) in enumerate(links, 1):
            suffix = Path(urlparse(url).path).suffix or ".jpg"
            target = destination / f"{video_id}{suffix}"

            if not force and (video_id in done or target.exists()):
                counts["прескочени"] += 1
                continue

            try:
                code, size = download_one(
                    session, url, target,
                    timeout=timeout, retries=retries,
                    backoff=backoff, max_sleep=max_sleep,
                )
                counts["ok"] += 1
                log.write(video_id, "OK", url, code, size, target.name)
            except Exception as error:  # noqa: BLE001 — логваме всичко и продължаваме
                counts["неуспешни"] += 1
                code = getattr(error, "status_code", "") or getattr(
                    getattr(error, "response", None), "status_code", ""
                )
                log.write(video_id, "FAILED", url, code, error=short_error(error, 400))

            if position % 100 == 0 or position == len(links):
                print(f"    {position}/{len(links)}  ok={counts['ok']} "
                      f"прескочени={counts['прескочени']} неуспешни={counts['неуспешни']}")

            # Паузата е спрямо сървъра, не спрямо нас: без нея хиляди заявки в
            # минута към един адрес водят до ограничаване.
            if position < len(links):
                time.sleep(delay + random.uniform(0, jitter))
    finally:
        log.close()

    return counts


def thumbnails_root(config: Config | None = None) -> Path:
    config = config or get_config()
    return config.paths.resolved("raw") / "youtube" / "thumbnails"


def sources(config: Config | None = None) -> list[Path]:
    """Суровите таблици на YouTube източниците."""
    config = config or get_config()
    folder = config.paths.resolved("raw") / "youtube"
    return sorted(p for p in folder.glob("*.ods") if p.is_file())


def main(argv: list[str] | None = None) -> int:
    writable_console()
    parser = argparse.ArgumentParser(
        description="Сваля YouTube миниатюрите и ги подрежда за поглъщането.",
    )
    parser.add_argument("input", type=Path, nargs="?",
                        help="таблица на един източник; без нея ползвай --all")
    parser.add_argument("--all", action="store_true",
                        help="обхожда всички източници в data/raw/youtube")
    parser.add_argument("-c", "--column", default="thumbnail", help="колоната с линка")
    parser.add_argument("-o", "--out", type=Path, default=None,
                        help="папка за изображенията (по подразбиране thumbnails/<сорс>)")
    parser.add_argument("--delay", type=float, default=1.5, help="пауза между заявките, сек")
    parser.add_argument("--jitter", type=float, default=0.7, help="случайна добавка към паузата")
    parser.add_argument("--retries", type=int, default=3, help="опити на изображение")
    parser.add_argument("--backoff", type=float, default=5.0, help="базово изчакване при грешка")
    parser.add_argument("--max-sleep", type=float, default=120.0, help="таван на изчакването")
    parser.add_argument("--timeout", type=float, default=20.0, help="timeout на заявка")
    parser.add_argument("--limit", type=int, default=0, help="само първите N (0 = всички)")
    parser.add_argument("--force", action="store_true", help="презаписва вече свалените")
    parser.add_argument("--dry-run", action="store_true", help="само показва какво би направил")
    options = parser.parse_args(argv)

    config = get_config()
    if options.all:
        targets = sources(config)
        if not targets:
            print("няма таблици в data/raw/youtube")
            return 1
    elif options.input:
        if not options.input.exists():
            print(f"няма такъв файл: {options.input}")
            return 1
        targets = [options.input]
    else:
        parser.print_help()
        return 2

    total = {"ok": 0, "прескочени": 0, "неуспешни": 0}
    started = time.time()

    for source in targets:
        destination = options.out or thumbnails_root(config) / source.stem
        print(f"\n{source.name} → {destination}")

        if options.dry_run:
            links = load_links(source, options.column)
            print(f"    {len(links)} линка; първите три:")
            for video_id, url in links[:3]:
                print(f"      {video_id}  ←  {url}")
            continue

        try:
            counts = fetch_source(
                source, destination,
                column=options.column, delay=options.delay, jitter=options.jitter,
                retries=options.retries, backoff=options.backoff,
                max_sleep=options.max_sleep, timeout=options.timeout,
                limit=options.limit, force=options.force,
            )
        except KeyboardInterrupt:
            print("\nпрекъснато — свалените дотук са запазени")
            return 130
        except KeyError as error:
            print(f"    [!] {error}")
            continue

        for key in total:
            total[key] += counts[key]

    if not options.dry_run:
        print(f"\n{'=' * 46}")
        for key, value in total.items():
            print(f"{key + ':':<14}{value}")
        print(f"{'време:':<14}{(time.time() - started) / 60:.1f} мин")

    return 1 if total["неуспешни"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
