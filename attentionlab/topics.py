"""Вериги от заглавия по една и съща тема — общи за S5 и E5.

S5 строеше веригите вътре в себе си и ги губеше с края на пускането; E5
записваше като ограничение, че четвъртото му стъпало — фиксиран ефект по тема —
е невъзможно точно заради това. Тук веригата се строи веднъж, по едни и същи
правила, и се **запазва по `item_id`**, тъй че всеки експеримент я чете, вместо
да я преизчислява или да я имитира.

Какво е „тема“
--------------
Верига от заглавия, всяко от които е на косинусова близост ≥ `ПРАГ` до най-
близкото си предшестващо заглавие в прозорец от `ПРОЗОРЕЦ_Ч` часа. Номерът се
наследява от първата публикация във веригата. Праговете са калибрирани срещу
нулево разпределение (виж `calibration.py`): 0.80 стои дълбоко в опашката на
случайните двойки.

Веригите се строят **вътре в платформа**. Кросплатформеното свързване е
въпросът на S4 и A2 и минава през други прагове.

Кеш
---
`data/interim/теми_<платформа>_w<часове>_t<праг>.parquet` — по един ред на
`item_id`. Параметрите са в името: верига при друг прозорец е друга верига и не
бива да се вземе по погрешка.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .config import Config, get_config
from .timeutils import epoch_seconds

#: Подразбиранията на S5. Държат се тук, за да са едни и същи навсякъде.
ПРОЗОРЕЦ_Ч = 48
ПРАГ = 0.80


def topic_chains(
    vectors: np.ndarray,
    timestamps: np.ndarray,
    outlets: np.ndarray,
    *,
    window_hours: int,
    threshold: float,
) -> dict[str, np.ndarray]:
    """Свързва всяка публикация с най-близката ѝ предшественичка в прозореца.

    Обхожда потока веднъж, като поддържа плъзгащ прозорец — така сложността е
    линейна по броя публикации и квадратична само в рамките на един прозорец.
    Всяка верига получава номер на тема, наследен от първата си публикация.
    Входът трябва да е подреден по време.
    """
    n = len(vectors)
    novelty = np.ones(n, dtype=float)
    is_new = np.ones(n, dtype=bool)
    topic = np.full(n, -1, dtype=np.int64)
    lag_hours = np.full(n, np.nan, dtype=float)
    offset_hours = np.zeros(n, dtype=float)
    follows_self = np.zeros(n, dtype=bool)

    times = epoch_seconds(timestamps)
    window_seconds = window_hours * 3600.0

    next_topic = 0
    topic_start: dict[int, float] = {}
    start = 0

    for i in range(n):
        while times[i] - times[start] > window_seconds:
            start += 1

        if i > start:
            similarities = vectors[start:i] @ vectors[i]
            best = int(np.argmax(similarities))
            best_score = float(similarities[best])
            novelty[i] = 1.0 - best_score

            if best_score >= threshold:
                parent = start + best
                is_new[i] = False
                topic[i] = topic[parent]
                lag_hours[i] = (times[i] - times[parent]) / 3600.0
                offset_hours[i] = (times[i] - topic_start[topic[i]]) / 3600.0
                follows_self[i] = outlets[i] == outlets[parent]

        if is_new[i]:
            topic[i] = next_topic
            topic_start[next_topic] = times[i]
            next_topic += 1

    return {
        "новост": novelty,
        "е_нова_тема": is_new,
        "тема": topic,
        "закъснение_ч": lag_hours,
        "отместване_ч": offset_hours,
        "следва_себе_си": follows_self,
    }


def assign_topics(
    frame: pd.DataFrame,
    config: Config | None = None,
    *,
    window_hours: int = ПРОЗОРЕЦ_Ч,
    threshold: float = ПРАГ,
    progress: Callable[[str], None] | None = None,
) -> pd.Series:
    """Номер на тема за всеки ред на `frame`, подравнен по индекса му.

    Очаква колони `item_id`, `platform`, `published_at`, `title`. Веригите се
    строят поотделно за всяка платформа върху **всичките ѝ публикации в кадъра**,
    а не само върху подадените редове: тема, чиято първа публикация е отпаднала
    от подизвадката, иначе би започнала от втората си и номерът ѝ би зависел от
    това кой я пита. Резултатът е низ „платформа:номер“, за да не се сблъскат
    номерата на две платформи в общо пускане.
    """
    config = config or get_config()
    say = progress or (lambda _m: None)
    нужни = {"item_id", "platform", "published_at", "title"}
    if not нужни <= set(frame.columns):
        raise KeyError(f"липсват колони: {sorted(нужни - set(frame.columns))}")

    резултат = pd.Series(pd.NA, index=frame.index, dtype="string")
    for платформа, част in frame.groupby("platform", dropna=False):
        таблица = _topics_for_platform(
            str(платформа), config, window_hours=window_hours, threshold=threshold, say=say
        )
        if таблица is None:
            continue
        съответствие = част["item_id"].map(таблица["тема"])
        резултат.loc[част.index] = (
            f"{платформа}:" + съответствие.astype("Int64").astype("string")
        ).where(съответствие.notna(), pd.NA)
    return резултат


def _cache_path(config: Config, платформа: str, window_hours: int, threshold: float) -> Path:
    return (
        config.paths.resolved("interim")
        / f"теми_{платформа}_w{window_hours}_t{threshold:.2f}.parquet"
    )


def _topics_for_platform(
    платформа: str,
    config: Config,
    *,
    window_hours: int,
    threshold: float,
    say: Callable[[str], None],
) -> pd.DataFrame | None:
    """Веригите за една платформа, от кеша или построени и записани."""
    път = _cache_path(config, платформа, window_hours, threshold)
    if път.exists():
        таблица = pd.read_parquet(път).set_index("item_id")
        say(f"  теми · {платформа}: {len(таблица):,} от кеша ({път.name})")
        return таблица

    from .embeddings import TextEmbedder

    кадър = pd.read_parquet(
        config.paths.resolved("processed") / "analysis_frame.parquet",
        columns=["item_id", "platform", "published_at", "title", "outlet_name"],
    )
    кадър = кадър[кадър["platform"] == платформа]
    кадър = кадър.dropna(subset=["published_at", "title", "item_id"])
    кадър = кадър[кадър["title"].astype(str).str.strip().str.len() > 0]
    if len(кадър) < 2:
        return None
    кадър = кадър.sort_values("published_at").reset_index(drop=True)

    say(f"  теми · {платформа}: вграждане на {len(кадър):,} заглавия…")
    try:
        embedder = TextEmbedder(config)
        vectors = embedder.encode(кадър["title"].astype(str).tolist())
    except RuntimeError as exc:
        say(f"  теми · {платформа}: {exc}")
        return None

    вериги = topic_chains(
        vectors,
        кадър["published_at"].to_numpy(),
        кадър["outlet_name"].astype(str).to_numpy(),
        window_hours=window_hours,
        threshold=threshold,
    )
    таблица = pd.DataFrame(
        {
            "item_id": кадър["item_id"].to_numpy(),
            "тема": вериги["тема"],
            "е_нова_тема": вериги["е_нова_тема"],
            "новост": вериги["новост"],
        }
    )
    път.parent.mkdir(parents=True, exist_ok=True)
    таблица.to_parquet(път, index=False)
    размер = pd.Series(вериги["тема"]).value_counts()
    say(
        f"  теми · {платформа}: {int(размер.size):,} теми, "
        f"{int((размер > 1).sum()):,} с повече от една публикация; записано в {път.name}"
    )
    return таблица.set_index("item_id")
