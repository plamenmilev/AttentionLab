"""Проверка дали корпусът е пълен: качванията на канала срещу нашите редове.

Месечните серии на YouTube показват месеци, в които обемът на някои медии пада
до 1–15% от собствената им медиана и се възстановява по плавна рампа за три
месеца. Вътрешните данни показват сигнатура на непълно събиране — броят активни
дни остава нормален, а видеата на активен ден се сриват, — но не могат да
докажат, че липсващите видеа изобщо съществуват. Този модул го проверява срещу
единствения източник, който знае: списъка с качвания на самия канал.

Отговорът (08.09.2026): корпусът е пълен
----------------------------------------
96 месеца при четири канала, 703 заявки, **нула липсващи**. Каналите показват
същите провали в собствените си качвания: Bloomberg 35 и 36 за август и
септември 2025, Bulgaria ON AIR 71, Euronews 4 за ноември 2024. В 63 от 96
месеца корпусът има с 1 до 10 записа ПОВЕЧЕ от канала — видеа, изтрити или
скрити след събирането, което е очакваната посока на разликата.

Тоест сигнатурата, която изглеждаше като непълно събиране — нормален брой
активни дни, срутена интензивност на ден, плавно възстановяване за три месеца —
е истинско поведение на каналите. Съвпадението ѝ при три несвързани медии точно
през август–септември 2025 остава необяснено, но каквото и да го е причинило, то
се е случило при източника, не при нас.

Как
---
Всеки канал `UC…` има плейлист с качванията `UU…` (същият идентификатор с
различен префикс). `playlistItems.list` го страницира по 50 записа за **1**
квотна единица и връща `contentDetails.videoPublishedAt` — датата на
публикуване, не датата на добавяне в плейлиста. Двете се разминават при видео,
което е било скрито и после отворено, и втората би сгрешила точно в месеците,
които проверяваме.

Какво доказва и какво не
------------------------
Плейлистът съдържа само видеата, които са публични **днес**. Изтрито или скрито
видео не е в него, но може да е в корпуса ни — затова разлика в едната посока
(API < корпус) е очаквана и не е находка. Находка е обратното: месец, в който
каналът има качвания, а ние ги нямаме.

Шортовете влизат в плейлиста с качванията. Ако събирането на `.ods` ги е
изключвало, разликата ще е системна през целия период — затова се гледа не само
дефицитът в подозрителните месеци, а и базата в нормалните.

Пуска се самостоятелно:

    python -m attentionlab.youtube_upload_audit --outlets Bloomberg "Bulgaria ON AIR"
"""

from __future__ import annotations

import argparse
from typing import Callable, Sequence

import pandas as pd

from .config import Config, get_config
from .console import writable_console
from .youtube_stats import api_key

API_URL = "https://www.googleapis.com/youtube/v3/playlistItems"
PAGE_SIZE = 50
NAME = "youtube_upload_audit"

#: Медиите с месеци под 50% от собствената им медиана. БНТ и 24 Часа нарочно ги
#: няма: августът на БНТ е сезонен (346 през 2024 срещу 352 през 2025), а
#: шестте видеа на 24 Часа са шум при медиана 17.
ПОДОЗРИТЕЛНИ = ("Euronews Bulgaria", "Bulgaria ON AIR", "Bloomberg", "Блиц")


def uploads_playlist(channel_id: str) -> str:
    """`UC…` → `UU…`. Плейлистът с качванията е същият идентификатор."""
    if not channel_id.startswith("UC"):
        raise ValueError(f"неочакван идентификатор на канал: {channel_id!r}")
    return "UU" + channel_id[2:]


def канали(config: Config, outlets: Sequence[str] | None = None) -> dict[str, str]:
    """Кой канал стои зад коя медия — от собствения ни корпус.

    Взима се най-честият `channel_id`, а не първият: един ред с чужд канал би
    пренасочил цялата проверка към друг канал и числата пак биха изглеждали
    правдоподобни. Това вече се е случвало при Facebook.
    """
    frame = pd.read_parquet(
        config.paths.resolved("interim") / "youtube.parquet",
        columns=["outlet", "channel_id"],
    ).dropna(subset=["channel_id"])
    ако = frame[frame["outlet"].isin(outlets)] if outlets else frame
    return {
        outlet: част["channel_id"].mode().iloc[0]
        for outlet, част in ако.groupby("outlet")
        if not част["channel_id"].mode().empty
    }


def качвания(
    channel_id: str,
    *,
    от_дата: str,
    key: str,
    progress: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, int, list[str]]:
    """Изброява качванията на канала назад до `от_дата`. Връща и броя заявки."""
    import requests

    say = progress or (lambda _m: None)
    session = requests.Session()
    записи: list[dict[str, str]] = []
    грешки: list[str] = []
    token: str | None = None
    заявки = 0

    while True:
        params = {
            "part": "contentDetails",
            "playlistId": uploads_playlist(channel_id),
            "maxResults": PAGE_SIZE,
            "key": key,
        }
        if token:
            params["pageToken"] = token
        response = session.get(API_URL, params=params, timeout=30)
        заявки += 1
        if response.status_code != 200:
            грешки.append(f"HTTP {response.status_code}: {response.text[:200]}")
            break
        payload = response.json()

        for item in payload.get("items", []):
            детайли = item.get("contentDetails", {})
            публикувано = детайли.get("videoPublishedAt")
            if публикувано:
                записи.append({"video_id": детайли.get("videoId", ""), "published_at": публикувано})

        token = payload.get("nextPageToken")
        най_старо = записи[-1]["published_at"] if записи else None
        if заявки % 25 == 0:
            say(f"    {len(записи):,} записа, най-старо {най_старо}")
        # Плейлистът върви от най-новото назад; спираме, щом минем периода.
        if not token or (най_старо and най_старо < от_дата):
            break

    frame = pd.DataFrame(записи)
    if not frame.empty:
        frame["месец"] = pd.to_datetime(frame["published_at"], utc=True).dt.strftime("%Y-%m")
    return frame, заявки, грешки


def audit(
    config: Config | None = None,
    *,
    outlets: Sequence[str] = ПОДОЗРИТЕЛНИ,
    от_дата: str = "2024-07-01",
    до_дата: str = "2026-07-01",
    progress: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Сравнява месечния брой качвания с месечния брой редове в корпуса."""
    config = config or get_config()
    say = progress or (lambda _m: None)

    key = api_key()
    if not key:
        raise RuntimeError("липсва YOUTUBE_API_KEY в .env")

    корпус = pd.read_parquet(
        config.paths.resolved("interim") / "youtube.parquet",
        columns=["outlet", "video_id", "published_at"],
    )
    корпус["месец"] = pd.to_datetime(корпус["published_at"], utc=True).dt.strftime("%Y-%m")
    наши = корпус.groupby(["outlet", "месец"]).size().rename("корпус")

    редове: list[pd.DataFrame] = []
    общо_заявки = 0
    всички_грешки: list[str] = []
    по_канали = канали(config, outlets)

    for outlet in outlets:
        channel_id = по_канали.get(outlet)
        if not channel_id:
            всички_грешки.append(f"{outlet}: няма channel_id в корпуса")
            continue
        say(f"  {outlet} ({channel_id})")
        frame, заявки, грешки = качвания(
            channel_id, от_дата=от_дата, key=key, progress=say
        )
        общо_заявки += заявки
        всички_грешки += [f"{outlet}: {g}" for g in грешки]
        if frame.empty:
            continue

        в_периода = frame[(frame["published_at"] >= от_дата) & (frame["published_at"] < до_дата)]
        по_месеци = в_периода.groupby("месец").size().rename("канал")
        част = pd.DataFrame(по_месеци).reset_index()
        част.insert(0, "outlet", outlet)
        редове.append(част)
        say(f"    {len(frame):,} качвания общо, {len(в_периода):,} в периода, {заявки} заявки")

    if not редове:
        return pd.DataFrame(), {"заявки": общо_заявки, "грешки": всички_грешки}

    таблица = pd.concat(редове, ignore_index=True)
    таблица = таблица.merge(
        наши.reset_index(), on=["outlet", "месец"], how="outer"
    ).fillna({"канал": 0, "корпус": 0})
    таблица = таблица[таблица["outlet"].isin(outlets)]
    таблица[["канал", "корпус"]] = таблица[["канал", "корпус"]].astype(int)
    таблица["липсват"] = (таблица["канал"] - таблица["корпус"]).clip(lower=0)
    знаменател = таблица["канал"].astype(float)
    таблица["дял_събрани"] = (
        таблица["корпус"] / знаменател.where(знаменател > 0)
    ).round(3)
    таблица = таблица.sort_values(["outlet", "месец"]).reset_index(drop=True)

    свод = {
        "заявки": общо_заявки,
        "грешки": всички_грешки,
        "липсват общо": int(таблица["липсват"].sum()),
        "месеци под 90%": int((таблица["дял_събрани"] < 0.9).sum()),
    }
    return таблица, свод


def main(argv: list[str] | None = None) -> int:
    writable_console()
    parser = argparse.ArgumentParser(
        description="Сравнява качванията на канала с редовете в корпуса.",
    )
    parser.add_argument("--outlets", nargs="*", default=list(ПОДОЗРИТЕЛНИ))
    parser.add_argument("--from", dest="от_дата", default="2024-07-01")
    parser.add_argument("--to", dest="до_дата", default="2026-07-01")
    args = parser.parse_args(argv)

    config = get_config()
    таблица, свод = audit(
        config, outlets=args.outlets, от_дата=args.от_дата,
        до_дата=args.до_дата, progress=print,
    )
    if таблица.empty:
        print("нищо не се върна")
        for грешка in свод.get("грешки", []):
            print(f"  {грешка}")
        return 1

    path = config.paths.resolved("interim") / f"{NAME}.csv"
    таблица.to_csv(path, index=False, encoding="utf-8-sig")

    print()
    print(таблица.to_string(index=False))
    print()
    for ключ, стойност in свод.items():
        if ключ != "грешки":
            print(f"{ключ}: {стойност}")
    for грешка in свод.get("грешки", []):
        print(f"  ⚠ {грешка}")
    print(f"записано в: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
