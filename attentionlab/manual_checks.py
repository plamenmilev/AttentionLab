"""Извадки за ръчните проверки — З-5 от задачите на дисертацията.

Две извадки, които не могат да се произведат наум и отключват две ръчни проверки:

**(а) Bloomberg и DW.** По сто публикации от Facebook на всяка, случайно избрани
при фиксирано начално число, със стойностите на седемте текстови конструкта и с
суровите съставки на двата, за които има въпрос: предметна ли е плътността при
Bloomberg (когнитивно натоварване +0.543 — най-високото в F1) и защо въпросната
рамка при DW е +0.822, четири пъти над следващия оператор.

**(б) Външна валидация на конструктите.** Двеста публикации, стратифицирани по
квартил на всеки конструкт, със **скрити** стойности в отделен файл. Кодиращият
получава само текста и платформата; ключът стои отделно, тъй че независимото
кодиране да се сравни после чрез претеглена капа, без кодиращият да вижда какво е
измерил моделът.

Стандартизацията е **вътре в платформа**, както в S3 при `reference="разреза"`:
профилът на F1, с който се сравнява (а), е Facebook сам за себе си.

Изходът е в `outputs/проверки/<печат>/`, извън `outputs/дисертация/`, за да не се
смеси с пусканията — тук има редове на ниво публикация, каквито в консолидацията
няма. Папката е под `outputs/`, тоест извън git.

    python -m attentionlab.manual_checks
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config, get_config
from .console import writable_console
from .pipeline import CONSTRUCT_INDICES, build_analysis_frame, construct_scores_frame

#: Седемте текстови конструкта — без визуалната изпъкналост, която е само YouTube.
ТЕКСТОВИ_КОНСТРУКТИ = [к for к in CONSTRUCT_INDICES if к != "визуална изпъкналост"]

#: Двете медии от въпроса (а) и платформата, в която F1 ги е измерил.
МЕДИИ_ЗА_ПРОВЕРКА = ("Bloomberg", "DW")
ПЛАТФОРМА_ЗА_ПРОВЕРКА = "facebook"
НА_МЕДИЯ = 100

#: Извадка (б): 7 конструкта × 4 квартила × 7 = 196 ≈ 200; остатъкът се допълва
#: случайно, за да е точно двеста.
ЗА_ВАЛИДАЦИЯ = 200
НА_СТРАТУМ = 7


def _z_вътре_в_платформа(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    части = []
    for _, част in frame.groupby("platform", dropna=False):
        части.append(construct_scores_frame(част, feature_columns))
    return pd.concat(части).reindex(frame.index)


def извадка_медии(frame: pd.DataFrame, конструкти: pd.DataFrame, seed: int) -> pd.DataFrame:
    """(а) По сто публикации на Bloomberg и DW във Facebook, с конструкти и съставки."""
    rng = np.random.default_rng(seed)
    редове = []
    съставки = list(dict.fromkeys(
        CONSTRUCT_INDICES["когнитивно натоварване"] + CONSTRUCT_INDICES["въпросна рамка"]
    ))
    for медия in МЕДИИ_ЗА_ПРОВЕРКА:
        маска = (frame["outlet_name"] == медия) & (frame["platform"] == ПЛАТФОРМА_ЗА_ПРОВЕРКА)
        индекси = frame.index[маска].to_numpy()
        избор = rng.choice(индекси, size=min(НА_МЕДИЯ, len(индекси)), replace=False)
        част = frame.loc[избор, ["item_id", "outlet_name", "platform", "published_at", "title"]].copy()
        for к in ТЕКСТОВИ_КОНСТРУКТИ:
            част[к] = конструкти.loc[избор, к].round(3).to_numpy()
        for с in съставки:
            if с in frame.columns:
                част[с] = frame.loc[избор, с].round(3).to_numpy()
        редове.append(част)
    return pd.concat(редове).sort_values(["outlet_name", "published_at"]).reset_index(drop=True)


def извадка_валидация(
    frame: pd.DataFrame, конструкти: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(б) Двеста публикации по квартил на всеки конструкт — за кодиране и ключ."""
    rng = np.random.default_rng(seed)
    годни = конструкти[ТЕКСТОВИ_КОНСТРУКТИ].dropna().index
    заети: set = set()
    избрани: list[tuple[int, str, int]] = []  # индекс, конструкт, квартил

    for к in ТЕКСТОВИ_КОНСТРУКТИ:
        стойности = конструкти.loc[годни, к]
        # Квартилите са по редове, не по стойност: при конструкт с под (много
        # нули) равните стойности иначе биха паднали в един квартил.
        квартил = pd.qcut(стойности.rank(method="first"), 4, labels=[1, 2, 3, 4])
        for кв in (1, 2, 3, 4):
            кандидати = [i for i in стойности.index[квартил == кв] if i not in заети]
            избор = rng.choice(np.array(кандидати), size=НА_СТРАТУМ, replace=False)
            for i in избор:
                заети.add(i)
                избрани.append((int(i), к, кв))

    остатък = ЗА_ВАЛИДАЦИЯ - len(избрани)
    if остатък > 0:
        кандидати = [i for i in годни if i not in заети]
        for i in rng.choice(np.array(кандидати), size=остатък, replace=False):
            избрани.append((int(i), "случайно допълнение", 0))

    # Кодовете са разбъркани, за да не издават стратума по реда си.
    ред = rng.permutation(len(избрани))
    кодове = [f"В{n + 1:03d}" for n in range(len(избрани))]
    ключ_редове = []
    за_кодиране_редове = []
    for код, поз in zip(кодове, ред):
        i, к, кв = избрани[поз]
        за_кодиране_редове.append(
            {"код": код, "platform": frame.at[i, "platform"], "title": frame.at[i, "title"]}
        )
        ключ_редове.append(
            {
                "код": код,
                "item_id": frame.at[i, "item_id"],
                "outlet_name": frame.at[i, "outlet_name"],
                "platform": frame.at[i, "platform"],
                "стратум · конструкт": к,
                "стратум · квартил": кв,
                **{c: round(float(конструкти.at[i, c]), 3) for c in ТЕКСТОВИ_КОНСТРУКТИ},
            }
        )
    return pd.DataFrame(за_кодиране_редове), pd.DataFrame(ключ_редове)


def _markdown(таблица: pd.DataFrame) -> str:
    """Markdown таблица без външни зависимости (`tabulate` не е в средата)."""
    колони = [str(таблица.index.name or "медия")] + [str(c) for c in таблица.columns]
    редове = ["| " + " | ".join(колони) + " |", "|" + "|".join([":--"] + ["--:"] * len(таблица.columns)) + "|"]
    for индекс, ред in таблица.iterrows():
        редове.append("| " + " | ".join([str(индекс)] + [f"{v:+.3f}" for v in ред]) + " |")
    return "\n".join(редове)


def main() -> int:
    writable_console()
    config = get_config()
    data = build_analysis_frame(config, use_cache=True)
    frame = data.frame
    seed = int(config.project.random_seed)

    print("конструкти вътре в платформа…")
    конструкти = _z_вътре_в_платформа(frame, data.feature_columns)

    медии = извадка_медии(frame, конструкти, seed)
    за_кодиране, ключ = извадка_валидация(frame, конструкти, seed)

    папка = config.paths.resolved("tables").parent / "проверки" / f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    папка.mkdir(parents=True, exist_ok=True)
    медии.to_csv(папка / "а_bloomberg_dw_по_100.csv", index=False, encoding="utf-8-sig")
    за_кодиране.to_csv(папка / "б_валидация_200_за_кодиране.csv", index=False, encoding="utf-8-sig")
    ключ.to_csv(папка / "б_валидация_200_КЛЮЧ.csv", index=False, encoding="utf-8-sig")

    профил = (
        медии.groupby("outlet_name")[ТЕКСТОВИ_КОНСТРУКТИ].mean().round(3)
    )
    (папка / "ЧЕТИ_МЕ.md").write_text(
        "\n".join(
            [
                "# Извадки за ръчни проверки (З-5)",
                "",
                f"Начално число: {seed}. Стандартизация на конструктите вътре в платформа.",
                "",
                "## (а) Bloomberg и DW — по 100 публикации от Facebook",
                "",
                "Колони: идентичност, текст, седемте конструкта (z), суровите съставки на",
                "когнитивното натоварване и на въпросната рамка. Средни на извадката по медия:",
                "",
                _markdown(профил),
                "",
                "Въпроси: предметна ли е плътността при Bloomberg; защо въпросната рамка при",
                "DW е четири пъти над следващия оператор.",
                "",
                "## (б) Външна валидация — 200 публикации",
                "",
                f"Стратификация: {len(ТЕКСТОВИ_КОНСТРУКТИ)} конструкта × 4 квартила × {НА_СТРАТУМ}, "
                f"плюс случайно допълнение до {ЗА_ВАЛИДАЦИЯ}. Квартилите са по ранг, за да не",
                "паднат равните стойности (подът) в един квартил.",
                "",
                "* `б_валидация_200_за_кодиране.csv` — код, платформа, текст. **Само това се дава",
                "  на кодиращия.**",
                "* `б_валидация_200_КЛЮЧ.csv` — код, идентичност, стратум и стойностите на",
                "  конструктите. Отваря се след кодирането; сравнението е претеглена капа по",
                "  квартил.",
                "",
                "Редове на ниво публикация: папката е извън `outputs/дисертация/` и извън git.",
            ]
        ),
        encoding="utf-8",
    )
    print(f"(а) {len(медии)} реда; (б) {len(за_кодиране)} за кодиране + ключ")
    print(f"записано в: {папка}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
