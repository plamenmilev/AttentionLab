"""A2 — Кросплатформено свързване уеб ↔ YouTube.

Съответства на A2 от пътната карта. Произвежда релационната
таблица `matched_pairs`, върху която стъпва C1.

Освен самите двойки експериментът дава и **фунията на филтрите** — колко
кандидата остават след всяка стъпка. Тя е основното методологично
доказателство: показва, че свързването не е произволно, и позволява на читателя
да прецени колко строг е бил критерият.
"""

from __future__ import annotations

import pandas as pd

from .. import viz
from ..loaders import load_window
from ..matching import (
    MatchSettings,
    match_web_to_youtube,
    save_matched_pairs,
)
from ..pipeline import AnalysisData
from .base import Experiment, ExperimentResult, Param


class MatchingExperiment(Experiment):
    id = "A2"
    title = "Кросплатформено свързване уеб ↔ YouTube"
    question = (
        "Може ли всяка YouTube публикация да се свърже с уеб статията на същата "
        "медия за същото събитие, и колко надеждно?"
    )
    modalities = ("текст",)
    construct = "подготвителен"
    platform_scope = "кросплатформен"
    requires = ("embeddings",)

    params = (
        Param(
            "months_back",
            "Период назад (месеци)",
            "int",
            default=24,
            minimum=1,
            maximum=24,
            help="YouTube корпусът покрива две години — това е таванът.",
        ),
        Param(
            "window_hours",
            "Времеви прозорец (± часа)",
            "float",
            default=24.0,
            minimum=1.0,
            maximum=96.0,
            step=1.0,
        ),
        Param(
            "min_jaccard",
            "Праг за припокриване на имена",
            "float",
            default=0.20,
            minimum=0.05,
            maximum=0.8,
            step=0.05,
        ),
        Param(
            "min_similarity",
            "Праг за семантична близост",
            "float",
            default=0.60,
            minimum=0.3,
            maximum=0.95,
            step=0.05,
        ),
        Param("save", "Запиши таблицата `matched_pairs`", "bool", default=True),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        options = self.resolve_params(params)
        months = int(options["months_back"])

        try:
            web = load_window("web", self.config, months_back=months)
            youtube = load_window("youtube", self.config, months_back=months)
        except (KeyError, FileNotFoundError) as exc:
            return self._insufficient(str(exc))

        # Само медии, които присъстват и на двете платформи.
        shared = sorted(set(web["outlet_name"]) & set(youtube["outlet_name"]))
        if not shared:
            return self._insufficient(
                "нито една медия няма едновременно уеб и YouTube присъствие"
            )
        web = web[web["outlet_name"].isin(shared)]
        youtube = youtube[youtube["outlet_name"].isin(shared)]

        settings = MatchSettings(
            window_hours=float(options["window_hours"]),
            min_jaccard=float(options["min_jaccard"]),
            min_similarity=float(options["min_similarity"]),
        )

        # Свързването е строго вътре в медията: една медия не публикува в
        # YouTube статия на друга, а без това ограничение фунията би се
        # запушила с чужди съвпадения по обща тема.
        matched_parts, reports = [], []
        for outlet in shared:
            pairs, report = match_web_to_youtube(
                web[web["outlet_name"] == outlet],
                youtube[youtube["outlet_name"] == outlet],
                settings=settings,
                config=self.config,
            )
            reports.append((outlet, report))
            if not pairs.empty:
                matched_parts.append(pairs)

        funnel = _combine_funnels(reports)

        if not matched_parts:
            return self._result(
                summary="Нито една двойка не мина и трите филтъра.",
                tables={"Фуния на филтрите": funnel},
                notes=[
                    "Намали праговете (`min_jaccard`, `min_similarity`) или "
                    "разшири времевия прозорец."
                ],
                params=options,
            )

        matched = pd.concat(matched_parts, ignore_index=True)

        # Делът идентични заглавия е основната находка на A2 и дълго живееше
        # само в прозата — тук се смята, за да не се разминава с нея.
        # „Идентично“ значи буквално съвпадение след сваляне на регистъра и
        # свиване на празните места; праговата близост в C1 е друго определение
        # и другите числа не се сравняват с тези.
        matched["идентично"] = (
            matched["web_title"].astype(str).str.casefold().str.split().str.join(" ")
            == matched["yt_title"].astype(str).str.casefold().str.split().str.join(" ")
        )

        by_outlet = (
            matched.groupby("медия")
            .agg(
                двойки=("yt_id", "size"),
                идентични=("идентично", "sum"),
                дял_идентични=("идентично", "mean"),
                средна_близост=("близост", "mean"),
                среден_jaccard=("jaccard", "mean"),
                медианна_разлика_ч=("разлика_часове", "median"),
            )
            .round(3)
            .sort_values("двойки", ascending=False)
            .reset_index()
        )
        by_outlet["идентични"] = by_outlet["идентични"].astype(int)

        # Дяловете при малко двойки не са съпоставими с дяловете при хиляди —
        # 5.6% върху 178 двойки и 84.2% върху 2 354 са различни по надеждност
        # твърдения. Границата се отпечатва, вместо да се подразбира.
        МИН_ДВОЙКИ = 1000
        тънки = by_outlet[by_outlet["двойки"] < МИН_ДВОЙКИ]

        tables: dict[str, pd.DataFrame] = {
            "Фуния на филтрите": funnel,
            "Свързани двойки по медии": by_outlet,
            "Примерни съответствия": matched.nlargest(15, "близост")[
                ["медия", "близост", "jaccard", "разлика_часове", "web_title", "yt_title"]
            ].round(3).reset_index(drop=True),
            "Най-слаби съответствия": matched.nsmallest(10, "близост")[
                ["медия", "близост", "jaccard", "web_title", "yt_title"]
            ].round(3).reset_index(drop=True),
        }

        figures: dict[str, object] = {
            "Двойки по медии": viz.horizontal_bar(
                by_outlet.set_index("медия")["двойки"],
                title="Брой свързани двойки", x_label="двойки",
            ),
            "Разпределение на близостта": viz.distribution(
                matched["близост"].rename("косинусова близост"),
                title="Семантична близост на свързаните двойки",
            ),
            "Кой изпреварва кого": viz.distribution(
                matched["разлика_часове"].rename("часове (видео − статия)"),
                title="Разлика във времето между уеб статията и видеото",
                bins=48,
            ),
        }

        notes = [
            "Свързването е строго в рамките на една медия — една редакция не "
            "публикува в своя канал чужда статия, а без това ограничение фунията "
            "би се запълнила със съвпадения по обща тема.",
            "Именуваните обекти се извличат по регистър, не с невронен NER: "
            "популярните многоезични NER модели не покриват българския, а "
            "специализираните нямат публикувана оценка. Прозрачна евристика, "
            "чиито грешки се виждат, е за предпочитане пред неоценен модел.",
        ]

        дял_идентични = float(matched["идентично"].mean())
        notes.append(
            f"{дял_идентични:.1%} от свързаните двойки имат буквално идентични "
            f"заглавия ({int(matched['идентично'].sum())} от {len(matched)}). За "
            "тази част „кросплатформена адаптация“ е копиране, тъй че всеки "
            "анализ на разликите между платформите трябва да отчита дела отделно."
        )
        if not тънки.empty:
            notes.append(
                "⚠ Дяловете при малко двойки не са съпоставими с дяловете при "
                "хиляди. Под "
                + str(МИН_ДВОЙКИ)
                + " двойки са: "
                + ", ".join(
                    f"{r['медия']} ({int(r['двойки'])}, {r['дял_идентични']:.1%})"
                    for _, r in тънки.iterrows()
                )
                + ". Техните проценти се цитират с броя до тях или изобщо не се "
                "цитират наравно с медиите с хиляди двойки."
            )

        video_first = float((matched["разлика_часове"] > 0).mean())
        notes.append(
            f"В {video_first:.0%} от двойките видеото излиза след статията — "
            "уеб публикацията обикновено предхожда видеото."
        )

        if options["save"]:
            path = save_matched_pairs(matched, self.config)
            notes.append(f"Таблицата е записана в `{path.name}` и се ползва от C1.")

        coverage = len(matched) / len(youtube) if len(youtube) else float("nan")

        return self._result(
            summary=(
                f"Свързани са {len(matched):,} двойки от {len(shared)} медии — "
                f"{coverage:.1%} от YouTube публикациите в периода. Средна близост "
                f"{matched['близост'].mean():.3f}, средно припокриване на имена "
                f"{matched['jaccard'].mean():.3f}."
            ).replace(",", " "),
            metrics={
                "свързани двойки": float(len(matched)),
                "дял идентични заглавия": дял_идентични,
                "покритие на YouTube": coverage,
                "средна близост": float(matched["близост"].mean()),
                "среден jaccard": float(matched["jaccard"].mean()),
                "медии": float(matched["медия"].nunique()),
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )


def _combine_funnels(reports) -> pd.DataFrame:
    """Слепва фуниите на отделните медии в една таблица."""
    rows = []
    for outlet, report in reports:
        rows.append(
            {
                "медия": outlet,
                "YouTube видеа": report.right_items,
                "уеб статии": report.left_items,
                "след време": report.after_time,
                "след имена": report.after_entities,
                "след близост": report.after_similarity,
                "без имена": report.skipped_no_entities,
            }
        )
    table = pd.DataFrame(rows)
    if not table.empty:
        total = table.drop(columns=["медия"]).sum()
        total["медия"] = "ОБЩО"
        table = pd.concat([table, pd.DataFrame([total])], ignore_index=True)
    return table
