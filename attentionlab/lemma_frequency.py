"""Референтен честотен речник на лемите — опора за „дял редки леми“ (З-9).

Признакът `t_rare_lemma_share` пита каква част от лемите в заглавието са
**редки** — извън ядрото на речника на корпуса. За да е възпроизводим, ядрото
трябва да е едно и същo при всяко пускане: не се смята наново от подадената
таблица (тогава извадка от 200 заглавия би имала друго „ядро“), а се чете от
речник, построен веднъж върху **целия** корпус и записан в
`data/interim/речник_леми.parquet`.

Речникът е по леми (`simplemma`, български), върху заглавията на всичките три
платформи. „Ядро“ е най-честите `ЯДРО` леми — стандартната граница за основен
речник; всичко отвъд нея е „рядко“. Прагът е избор и е записан тук, на едно
място.

    python -m attentionlab.lemma_frequency        # строи речника, ако липсва
"""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .config import Config, get_config

#: Колко леми образуват „ядрото“. Отвъд него лемата се брои за рядка.
ЯДРО = 10_000

_ДУМА = re.compile(r"[а-яА-Яa-zA-Z]{2,}")


def _път(config: Config) -> Path:
    return config.paths.resolved("interim") / "речник_леми.parquet"


def лематизирай(текст: str) -> list[str]:
    import simplemma

    return [simplemma.lemmatize(д, lang="bg") for д in _ДУМА.findall(str(текст).lower())]


def build(config: Config | None = None, progress=None) -> Path:
    """Строи речника от заглавията на всичките платформи и го записва."""
    config = config or get_config()
    say = progress or (lambda _m: None)
    interim = config.paths.resolved("interim")
    брояч: Counter = Counter()
    for файл in ("web.parquet", "facebook.parquet", "youtube.parquet"):
        път = interim / файл
        if not път.exists():
            continue
        заглавия = pd.read_parquet(път, columns=["title"])["title"].dropna().astype(str)
        say(f"  речник: {файл} — {len(заглавия):,} заглавия…")
        for з in заглавия:
            брояч.update(лематизирай(з))
    таблица = pd.DataFrame(брояч.most_common(), columns=["лема", "брой"])
    таблица["ранг"] = range(1, len(таблица) + 1)
    _път(config).parent.mkdir(parents=True, exist_ok=True)
    таблица.to_parquet(_път(config), index=False)
    say(f"  речник: {len(таблица):,} леми, {int(таблица['брой'].sum()):,} токена; ядро {ЯДРО}")
    return _път(config)


@lru_cache(maxsize=1)
def ядро(config_path: str | None = None) -> frozenset[str]:
    """Множеството на ядрените леми. Строи речника при първо повикване, ако липсва."""
    config = get_config()
    път = _път(config)
    if not път.exists():
        build(config, progress=print)
    таблица = pd.read_parquet(път, columns=["лема", "ранг"])
    return frozenset(таблица.loc[таблица["ранг"] <= ЯДРО, "лема"])


def main() -> int:
    from .console import writable_console

    writable_console()
    път = build(get_config(), progress=print)
    print(f"записано в: {път}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
