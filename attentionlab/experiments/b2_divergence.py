"""B2 — Семантична дивергенция при трансфера уеб → Facebook.

Съответства на B2 от пътната карта (Глава 3, т. 3.3): проверява подхипотезата
за трансформация на оригиналните заглавия при публикуване във Facebook.

δ = 1 − cos(уеб заглавие, текст на Facebook публикацията).

Две ограничения, които трябва да са в текста:

* Facebook няма отделно заглавие — ролята му играе текстът на публикацията,
  който е системно по-дълъг. Затова δ отчасти отразява разлика в дължината, а
  не само в съдържанието. Експериментът докладва и δ, изчистено от дължината.
* Свързването минава през същата фуния като A2 (време → имена → близост),
  затова δ **не може** да бъде произволно голямо: двойки с ниска близост изобщо
  не се разпознават като съответствия. Мярката описва разпределението на
  адаптацията сред разпознаваемите двойки, не сред всички публикации.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import viz
from ..loaders import load_window
from ..matching import MatchSettings, match_platforms
from ..pipeline import AnalysisData
from ..stats import describe_group_differences
from .base import Experiment, ExperimentResult, Param


class DivergenceExperiment(Experiment):
    id = "B2"
    title = "Семантична дивергенция уеб → Facebook"
    question = (
        "Трансформират ли медиите оригиналните си заглавия при публикуване във "
        "Facebook и кои го правят най-агресивно?"
    )
    modalities = ("текст",)
    construct = "адаптация към платформата"
    platform_scope = "кросплатформен"
    requires = ("embeddings",)

    params = (
        Param(
            "months_back",
            "Период назад (месеци)",
            "int",
            default=36,
            minimum=1,
            maximum=36,
            help="Facebook корпусът покрива три години — това е таванът.",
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
        Param("min_jaccard", "Праг за припокриване на имена", "float", default=0.20,
              minimum=0.05, maximum=0.8, step=0.05),
        Param("min_similarity", "Праг за семантична близост", "float", default=0.50,
              minimum=0.2, maximum=0.9, step=0.05,
              help="По-нисък от A2: адаптацията във Facebook е по-силна по дизайн."),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        options = self.resolve_params(params)
        months = int(options["months_back"])

        try:
            web = load_window("web", self.config, months_back=months)
            facebook = load_window("facebook", self.config, months_back=months)
        except (KeyError, FileNotFoundError) as exc:
            return self._insufficient(str(exc))

        shared = sorted(set(web["outlet_name"]) & set(facebook["outlet_name"]))
        if not shared:
            return self._insufficient(
                "нито една медия няма едновременно уеб и Facebook присъствие"
            )
        web = web[web["outlet_name"].isin(shared)]
        facebook = facebook[facebook["outlet_name"].isin(shared)]

        settings = MatchSettings(
            window_hours=float(options["window_hours"]),
            min_jaccard=float(options["min_jaccard"]),
            min_similarity=float(options["min_similarity"]),
        )

        parts = []
        for outlet in shared:
            pairs, _ = match_platforms(
                web[web["outlet_name"] == outlet],
                facebook[facebook["outlet_name"] == outlet],
                settings=settings,
                config=self.config,
            )
            if not pairs.empty:
                parts.append(pairs)

        if not parts:
            return self._insufficient(
                "не бяха намерени съответствия — намали праговете или разшири прозореца"
            )

        matched = pd.concat(parts, ignore_index=True)
        matched = matched.rename(
            columns={"yt_id": "fb_id", "yt_title": "fb_text", "yt_published": "fb_published"}
        )
        matched["δ дивергенция"] = 1.0 - matched["близост"]

        # Дължината е очевидният смущаващ фактор: Facebook публикацията е
        # по-дълга от заглавие по дизайн, а по-дългият текст сам по себе си
        # сваля косинусовата близост.
        matched["дължина_web"] = matched["web_title"].astype(str).str.len()
        matched["дължина_fb"] = matched["fb_text"].astype(str).str.len()
        matched["съотношение_дължини"] = matched["дължина_fb"] / matched["дължина_web"].clip(lower=1)

        by_outlet = (
            matched.groupby("медия")["δ дивергенция"]
            .agg(["count", "mean", "std", "median"])
            .round(4)
            .sort_values("mean", ascending=False)
            .reset_index()
            .rename(columns={"count": "n", "mean": "средно δ", "std": "ст. откл.", "median": "медиана"})
        )

        length_effect = matched["δ дивергенция"].corr(
            np.log(matched["съотношение_дължини"].clip(lower=0.01)), method="spearman"
        )

        tables: dict[str, pd.DataFrame] = {
            "Дивергенция по медии": by_outlet,
            "Влияние на дължината": pd.DataFrame(
                [
                    {
                        "показател": "ρ между δ и log(дължина FB / дължина уеб)",
                        "стойност": round(float(length_effect), 4),
                    },
                    {
                        "показател": "медианно съотношение на дължините",
                        "стойност": round(float(matched["съотношение_дължини"].median()), 2),
                    },
                ]
            ),
        }

        if matched["медия"].nunique() <= 6:
            differences = describe_group_differences(
                matched, "δ дивергенция", "медия",
                n_permutations=min(self.config.stats.n_permutations, 500),
                alpha=self.config.stats.alpha,
                correction=self.config.stats.multiple_testing,
                seed=self.config.project.random_seed,
            )
            if not differences.empty:
                tables["Сравнение между медиите"] = differences

        tables["Най-силно преформулирани"] = (
            matched.nlargest(15, "δ дивергенция")[
                ["медия", "δ дивергенция", "web_title", "fb_text"]
            ]
            .assign(fb_text=lambda t: t["fb_text"].astype(str).str.slice(0, 160))
            .round(3)
            .reset_index(drop=True)
        )

        figures: dict[str, object] = {
            "Плътност на δ по медии": _density_plot(matched),
            "Средна дивергенция": viz.horizontal_bar(
                by_outlet.set_index("медия")["средно δ"],
                title="Средна семантична дивергенция уеб → Facebook",
                x_label="δ",
            ),
            "Разпределение": viz.distribution(
                matched["δ дивергенция"], title="Индекс на дивергенция"
            ),
        }

        notes = [
            "δ = 1 − косинусова близост между уеб заглавието и текста на "
            "Facebook публикацията.",
            "⚠ Facebook няма отделно заглавие — ролята му играе текстът на "
            f"публикацията, който тук е медианно {matched['съотношение_дължини'].median():.1f} "
            "пъти по-дълъг от уеб заглавието. Част от δ отразява тази разлика в "
            f"дължината (ρ = {length_effect:+.3f}), а не различна формулировка.",
            "⚠ Двойките минават през фуния с праг за близост, затова δ има таван "
            "по конструкция: публикации, преформулирани до неузнаваемост, изобщо "
            "не се разпознават като съответствия. Мярката описва адаптацията сред "
            "разпознаваемите двойки, не сред всички публикации.",
        ]

        strongest = by_outlet.iloc[0]
        weakest = by_outlet.iloc[-1]

        return self._result(
            summary=(
                f"{len(matched):,} съответствия от {matched['медия'].nunique()} медии. "
                f"Най-агресивна адаптация: {strongest['медия']} (δ = {strongest['средно δ']:.3f}); "
                f"най-слаба: {weakest['медия']} (δ = {weakest['средно δ']:.3f})."
            ).replace(",", " "),
            metrics={
                "съответствия": float(len(matched)),
                "средно δ": float(matched["δ дивергенция"].mean()),
                "ст. откл. δ": float(matched["δ дивергенция"].std()),
                "ρ с дължината": float(length_effect),
                "медии": float(matched["медия"].nunique()),
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )


def _density_plot(matched: pd.DataFrame):
    """Плътност на δ по медии — исканата от пътната карта KDE графика."""
    import plotly.figure_factory as ff

    groups, labels = [], []
    for outlet, group in matched.groupby("медия"):
        values = group["δ дивергенция"].dropna().to_numpy()
        if values.size >= 50 and np.std(values) > 1e-6:
            groups.append(values)
            labels.append(str(outlet))

    if not groups:
        return viz.distribution(matched["δ дивергенция"], title="Индекс на дивергенция")

    figure = ff.create_distplot(groups, labels, show_hist=False, show_rug=False)
    return viz.style(
        figure, title="Плътност на дивергенцията по медии", x="δ", y="плътност"
    )
