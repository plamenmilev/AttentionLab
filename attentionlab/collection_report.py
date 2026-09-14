"""Успеваемост на събирането по източник — З-6 от задачите на дисертацията.

Т. 2.2.3 на дисертацията описва словесно колко от заявеното е събрано и чака
таблица. Тя се сглобява тук от онова, което **слоят за събиране действително е
записал**, и нищо повече:

* **YouTube** — четири стъпки, всяка с идентификатор на видео и с белег за успех:
  видеата от `.ods`, гледанията през Data API (`view_count`), описанията през Data
  API (`description_fetched_at`), миниатюрите (файл на диска). Причината за
  неуспех при API-то е една и се записва от самото API: видеото е изтрито,
  скрито или частно — други причини няма, защото заявката е по идентификатор.
  За четири канала има и сверка срещу собствения им плейлист с качвания.
* **Facebook** — два пътя на получаване: изнесените таблици от интерфейса на
  Content Library и извличането през API в средата на Meta (VRE). Успеваемостта
  е пълнотата на втория спрямо първия, по страници; тя е от обиколките на
  05–12.09.2026 и е **преписана** тук (дневникът на заявките е в средата и не
  излиза). Освен това: колко от изнесените редове влизат в аналитичната таблица
  — отпадат публикациите без никакъв текст.
* **Уеб** — събирането е станало извън този пакет и **няма дневник**: нито брой
  опитани заявки, нито откази. Таблицата дава само наличното — редове и месеци с
  данни по източник — и го казва изрично. Това не е успеваемост.

Резултатът е пускане „Събиране“ в `outputs/tables/`, извън пътната карта — не е
експеримент, а описание на входа.

    python -m attentionlab.collection_report
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .config import Config, get_config
from .console import writable_console
from .experiments.base import ExperimentResult
from .export import export_result

NAME = "Събиране"

#: Пълнотата на извличането през API в средата на Meta спрямо изнесените
#: таблици, по страници. Преписано от Клетка Б на трите обиколки (05–12.09.2026);
#: дневникът на заявките остава в средата. Канонични имена на медиите.
VRE_СРЕЩУ_ЕКСПОРТ: dict[str, tuple[int, int]] = {
    "Новините на NOVA": (26_502, 26_502),
    "БНР Новини": (19_726, 19_738),
    "DW": (11_988, 12_008),
    "БНТ Новини": (24_073, 24_122),
    "Труд": (15_877, 15_883),
    "БТА": (36_553, 36_554),
    "24 Часа": (43_511, 43_515),
    "bTV Новините": (82_916, 82_920),
    "Bloomberg": (23_891, 23_896),
    "Bulgaria ON AIR": (64_856, 64_862),
    "Euronews Bulgaria": (33_595, 33_595),
    "БГНЕС": (47_465, 47_466),
    "Блиц": (33_868, 33_869),
    "Евроком": (75_237, 75_238),
}


def youtube_table(config: Config) -> pd.DataFrame:
    interim = config.paths.resolved("interim")
    y = pd.read_parquet(
        interim / "youtube.parquet",
        columns=["outlet", "video_id", "view_count", "description_fetched_at", "image_path"],
    )
    root = config.paths.resolved("raw")
    y["_миниатюра"] = y["image_path"].map(
        lambda p: bool(p) and os.path.exists(os.path.join(root, str(p)))
    )
    t = (
        y.groupby("outlet")
        .agg(
            видеа=("video_id", "size"),
            **{"гледания (API)": ("view_count", lambda s: int(s.notna().sum()))},
            **{"описания (API)": ("description_fetched_at", lambda s: int(s.notna().sum()))},
            **{"миниатюри (файл)": ("_миниатюра", "sum")},
        )
        .reset_index()
        .rename(columns={"outlet": "медия"})
    )
    t["липсващи за API (изтрити/скрити/частни)"] = t["видеа"] - t["гледания (API)"]
    t["дял успешни, API"] = (t["гледания (API)"] / t["видеа"]).round(4)
    t["дял с миниатюра"] = (t["миниатюри (файл)"] / t["видеа"]).round(4)

    # Сверка срещу плейлиста с качвания, където е правена (youtube_upload_audit).
    одит = interim / "youtube_upload_audit.csv"
    if одит.exists():
        a = pd.read_csv(одит)
        по_медия = a.groupby("outlet").agg(канал=("канал", "sum"), корпус=("корпус", "sum"), липсват=("липсват", "sum"))
        по_медия["сверка с канала"] = (по_медия["корпус"] / по_медия["канал"]).round(4)
        t = t.merge(по_медия[["сверка с канала", "липсват"]].rename(columns={"липсват": "липсващи спрямо канала"}),
                    left_on="медия", right_index=True, how="left")
    return t.sort_values("видеа", ascending=False).reset_index(drop=True)


def facebook_table(config: Config) -> pd.DataFrame:
    frame = pd.read_parquet(
        config.paths.resolved("processed") / "analysis_frame.parquet",
        columns=["platform", "outlet_name"],
    )
    в_таблицата = frame[frame["platform"] == "facebook"]["outlet_name"].value_counts()
    редове = []
    for медия, (експорт, vre) in VRE_СРЕЩУ_ЕКСПОРТ.items():
        редове.append(
            {
                "медия": медия,
                "изнесени редове (интерфейс)": експорт,
                "извлечени през API (VRE)": vre,
                "разлика": vre - експорт,
                "пълнота на API спрямо експорта": round(vre / експорт, 4),
                "в аналитичната таблица (с текст)": int(в_таблицата.get(медия, 0)),
                "дял с текст": round(int(в_таблицата.get(медия, 0)) / експорт, 4),
            }
        )
    return pd.DataFrame(редове).sort_values("изнесени редове (интерфейс)", ascending=False).reset_index(drop=True)


def web_table(config: Config) -> pd.DataFrame:
    w = pd.read_parquet(config.paths.resolved("interim") / "web.parquet", columns=["outlet", "published_at"])
    w["месец"] = pd.to_datetime(w["published_at"], utc=True).dt.strftime("%Y-%m")
    t = (
        w.groupby("outlet")
        .agg(редове=("published_at", "size"), **{"месеци с данни": ("месец", "nunique")},
             **{"от": ("месец", "min")}, **{"до": ("месец", "max")})
        .reset_index()
        .rename(columns={"outlet": "медия"})
    )
    t["дневник на събирането"] = "няма — събрано извън пакета"
    return t.sort_values("редове", ascending=False).reset_index(drop=True)


def build(config: Config | None = None) -> ExperimentResult:
    config = config or get_config()
    yt = youtube_table(config)
    fb = facebook_table(config)
    web = web_table(config)
    return ExperimentResult(
        experiment_id=NAME,
        title="Успеваемост на събирането по източник",
        summary=(
            f"YouTube: {int(yt['гледания (API)'].sum()):,} от {int(yt['видеа'].sum()):,} видеа с данни от API "
            f"({yt['гледания (API)'].sum() / yt['видеа'].sum():.2%}); Facebook: API {int(fb['извлечени през API (VRE)'].sum()):,} "
            f"срещу експорт {int(fb['изнесени редове (интерфейс)'].sum()):,} "
            f"({fb['извлечени през API (VRE)'].sum() / fb['изнесени редове (интерфейс)'].sum() - 1:+.2%}); "
            f"уеб: {int(web['редове'].sum()):,} реда, без дневник на събирането."
        ).replace(",", " "),
        metrics={
            "YouTube · дял с данни от API": float(yt["гледания (API)"].sum() / yt["видеа"].sum()),
            "YouTube · дял с миниатюра": float(yt["миниатюри (файл)"].sum() / yt["видеа"].sum()),
            "Facebook · API спрямо експорт": float(fb["извлечени през API (VRE)"].sum() / fb["изнесени редове (интерфейс)"].sum()),
            "Facebook · дял с текст": float(fb["в аналитичната таблица (с текст)"].sum() / fb["изнесени редове (интерфейс)"].sum()),
        },
        tables={
            "YouTube по канал": yt,
            "Facebook по страница": fb,
            "Уеб по източник (налично, не успеваемост)": web,
        },
        notes=[
            "YouTube: заявките са по идентификатор, тъй че единствената причина за "
            "неуспех е самото API да не върне видеото — изтрито, скрито или частно. "
            "Гледанията, описанията и миниатюрите липсват за едни и същи 496 видеа "
            "(0.56%): изтрито видео няма нито статистика, нито миниатюра за сваляне.",
            "YouTube, сверка с канала: за Bloomberg, Bulgaria ON AIR, Euronews и Блиц "
            "корпусът е сравнен с плейлиста с качвания на канала — нула липсващи, а в "
            "63 от 96 месеца корпусът има с 1–10 повече (видеа, изтрити след събирането).",
            "Facebook: успеваемостта е пълнотата на извличането през API в средата на "
            "Meta спрямо изнесените от интерфейса таблици — 540 168 срещу 540 058 "
            "(+0.02%), разликата винаги в полза на API-то, 507 месеца без разминаване над "
            "2%. Числата са преписани от обиколките на 05–12.09.2026; дневникът на "
            "заявките остава в средата.",
            "Facebook: „дял с текст“ е колко от изнесените редове влизат в аналитичната "
            "таблица — отпадат публикациите без никакъв текст (споделени връзки без "
            "коментар). 24 Часа е с 80%, Блиц с 93%, останалите над 99%.",
            "⚠ Уеб: няма дневник на събирането — нито опитани заявки, нито откази. "
            "Таблицата дава само наличното по източник и не е мярка за успеваемост. "
            "Това е известно ограничение на пакета, не пропуск в анализа.",
        ],
        params={"източници": "youtube.parquet, youtube_upload_audit.csv, analysis_frame.parquet, web.parquet, VRE обиколки (преписани)"},
    )


def main() -> int:
    writable_console()
    config = get_config()
    result = build(config)
    папка: Path = export_result(result, config)
    print(result.summary)
    for име, таблица in result.tables.items():
        print(f"\n— {име} —")
        print(таблица.to_string(index=False))
    print(f"\nзаписано в: {папка}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
