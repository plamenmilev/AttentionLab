"""Четене на изнесените от Meta Content Library таблици.

Content Library позволява изнасяне на публикациите като CSV през интерфейса.
Тези файлове са **надмножество** на онова, което даваше извличането през API-то
в изследователската среда: същите дванайсет метрики (реакции по вид, коментари,
споделяния, показвания и датата на измерването им), плюс полета, каквито
извличането изобщо не искаше — най-важното от тях `content_type`.

Затова тук се строи основната Facebook таблица, а анализът в средата на Meta
(F1) остава като независима проверка по друг път на получаване.

**Какво носи всяко поле и защо се пази**

* `statistics.*` → каноничните колони за ангажираност. Facebook е единствената
  платформа с разбивка по вид реакция, тъй че гневът и тъгата стават измерими
  от страната на публиката, а не само от текста.
* `content_type` → снимка, връзка, видео, албум. Форматът мести медианния дял от
  показванията двойно (връзки 0.62%, снимки 0.96%), а съставът му се различава
  крайно между медиите — Труд е 67% снимки, bTV е 96% връзки. Без този контрол
  всяко сравнение между медиите смесва формат с редакционен стил.
* `link_attachment.name` → заглавието от прегледа на връзката. Държи се отделно
  от надписа: при гол линк потребителят вижда него, но то е писано за сайта, а
  не за Facebook, и признаци като второ лице или повелително наклонение мерят
  различно поведение в двата случая.

**Определяне на медията.** По `surface.username`, не по име на файл и не по име
на страница. Имената се повтарят между организации — веднъж търсене по име върна
канадска телевизия „BTV News" и 64 855 чужди публикации влязоха незабелязано.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config, get_config

FOLDER = "mcl"

#: Потребителско име в Content Library → медия в регистъра. Единственият
#: надежден ключ: идентификаторите на Content Library нямат нищо общо с тези от
#: Graph API, а имената на страниците не са уникални.
USERNAME_TO_OUTLET = {
    "novinite.bnt": "БНТ Новини",
    "novinite.nova": "Новините на NOVA",
    "btvnews": "bTV Новините",
    "24chasa": "24 Часа",
    "trud.bg": "Труд",
    "BulgarianNewsAgency": "БТА",
    "BloombergTVBG": "Bloomberg",
    "BulgariaONAIR": "Bulgaria ON AIR",
    "bg.euronews": "Euronews Bulgaria",
    "bnradio": "БНР Новини",
    "dw.bulgarian": "DW",
    "NewsBGNES": "БГНЕС",
    "blitz.bg": "Блиц",
    "EurocomNews": "Евроком",
}

METRICS = {
    "statistics.reaction_count": "reactions",
    "statistics.comment_count": "comments",
    "statistics.share_count": "shares",
    "statistics.views": "views",
}

REACTIONS = {
    "statistics.like_count": "fb_like",
    "statistics.love_count": "fb_love",
    "statistics.haha_count": "fb_haha",
    "statistics.wow_count": "fb_wow",
    "statistics.sad_count": "fb_sad",
    "statistics.angry_count": "fb_angry",
    "statistics.care_count": "fb_care",
}

NEEDED = (
    ["id", "creation_time", "text", "surface.username", "content_type", "lang",
     "link_attachment.name", "statistics.views_date_last_refreshed"]
    + list(METRICS) + list(REACTIONS)
)


@dataclass
class MclReport:
    """Отчет за едно четене на изнесените таблици."""

    files: int = 0
    rows: int = 0
    outlets: int = 0
    dropped_no_text: int = 0
    dropped_unknown: list[str] = field(default_factory=list)
    output: Path | None = None

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                ("файлове", str(self.files)),
                ("записи", f"{self.rows:,}".replace(",", " ")),
                ("медии", str(self.outlets)),
                ("без никакъв текст", str(self.dropped_no_text)),
                ("непознати потребителски имена", ", ".join(self.dropped_unknown) or "—"),
                ("записано в", str(self.output) if self.output else "—"),
            ],
            columns=["показател", "стойност"],
        )


def available(config: Config | None = None) -> bool:
    """Има ли изнесени таблици — от това зависи кой път ползва поглъщането."""
    config = config or get_config()
    folder = config.paths.resolved("raw") / "facebook" / FOLDER
    return folder.exists() and any(folder.glob("*.csv"))


def build(config: Config | None = None, *, progress=None) -> MclReport:
    """Сглобява `data/interim/facebook.parquet` от изнесените таблици."""
    config = config or get_config()
    say = progress or (lambda _message: None)
    folder = config.paths.resolved("raw") / "facebook" / FOLDER
    report = MclReport()

    frames: list[pd.DataFrame] = []
    for path in sorted(folder.glob("*.csv")):
        say(f"facebook/{FOLDER}/{path.name}")
        raw = pd.read_csv(
            path, usecols=lambda c: c in NEEDED, low_memory=False, encoding="utf-8-sig"
        )
        report.files += 1

        username = ""
        if "surface.username" in raw.columns and raw["surface.username"].notna().any():
            username = str(raw["surface.username"].dropna().iloc[0])
        outlet = USERNAME_TO_OUTLET.get(username)
        if outlet is None:
            report.dropped_unknown.append(f"{path.stem} ({username or 'без име'})")
            continue

        frame = pd.DataFrame({
            "item_id": raw["id"].astype(str),
            "outlet": outlet,
            "published_at": pd.to_datetime(raw["creation_time"], utc=True, errors="coerce"),
        })

        # Надписът е основният текст; заглавието на връзката се пази отделно,
        # защото е писано за сайта, не за Facebook.
        caption = raw.get("text", pd.Series("", index=raw.index)).fillna("").astype(str)
        link = raw.get("link_attachment.name", pd.Series("", index=raw.index)).fillna("").astype(str)
        frame["text"] = caption
        frame["title"] = np.where(caption.str.strip() != "", caption, link)
        frame["link_title"] = link
        frame["text_source"] = np.where(
            caption.str.strip() != "", "надпис",
            np.where(link.str.strip() != "", "заглавие на връзката", "няма"),
        )

        frame["url"] = "https://www.facebook.com/" + username + "/posts/" + raw["id"].astype(str)
        frame["content_type"] = raw.get("content_type", pd.Series(pd.NA, index=raw.index))
        frame["lang"] = raw.get("lang", pd.Series(pd.NA, index=raw.index))
        # Възрастта към момента на измерване е задължителна за целевата
        # променлива: без нея по-старите публикации изглеждат по-успешни само
        # защото са трупали реакции по-дълго. Content Library дава точния момент
        # на измерване, тъй че тук не се допуска — изчислява се.
        измерено = pd.to_datetime(
            raw.get("statistics.views_date_last_refreshed"), utc=True, errors="coerce"
        )
        frame["views_measured_at"] = измерено
        frame["age_days"] = (
            измерено - frame["published_at"]
        ).dt.total_seconds() / 86400.0

        for source, target in {**METRICS, **REACTIONS}.items():
            frame[target] = pd.to_numeric(raw.get(source), errors="coerce")

        # Публикация без никакъв текст не може да влезе в текстовия анализ, но
        # съществува като издателско действие. Изключва се тук и се брои, за да
        # не изчезне тихо от отчета.
        празни = frame["title"].str.strip().str.len() == 0
        report.dropped_no_text += int(празни.sum())
        frames.append(frame[~празни])

    if not frames:
        raise ValueError(f"няма годни таблици в {folder}")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["published_at"])
    combined = combined.drop_duplicates(subset="item_id")
    combined["source_name"] = combined["outlet"]
    combined = combined.sort_values("published_at", kind="stable").reset_index(drop=True)

    report.rows = len(combined)
    report.outlets = combined["outlet"].nunique()
    output = config.paths.resolved("interim") / "facebook.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(output, index=False)
    report.output = output
    say(f"facebook: {report.rows} записа от {report.outlets} медии → {output.name}")
    return report
