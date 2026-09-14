"""B2 — Семантична дивергенция при трансфера уеб → Facebook.

Съответства на B2 от пътната карта: проверява подхипотезата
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


#: Праговете на чувствителността. Най-ниският е и прагът, при който се свързва,
#: когато sweep е включен; основният резултат е при зададения `min_similarity`.
ПРАГОВЕ = (0.30, 0.40, 0.50, 0.60, 0.70)

#: Колко двойки на лента се изнасят за ръчна проверка. Лентите под основния праг
#: са „допълнителните“ — тези, които основният резултат не вижда.
НА_ЛЕНТА_ЗА_ПРОВЕРКА = 30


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
        Param(
            "threshold_sweep",
            "Чувствителност към прага за близост",
            "bool",
            default=True,
            help=(
                "Свързването се прави веднъж при праг 0.30; основните таблици са "
                "при зададения праг, а добавката показва какво се губи под него: "
                "покритие, δ по друг инструмент (леми), и извадка за ръчна проверка "
                "на допълнителните двойки. Не променя основния резултат."
            ),
        ),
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

        # При sweep свързването върви при най-ниския праг, а основният резултат
        # е филтър по зададения. Това е точно същото, което би дало отделно
        # пускане при всеки праг: най-близкият кандидат за една публикация не
        # зависи от прага — прагът само решава дали изобщо влиза.
        основен_праг = float(options["min_similarity"])
        праг_за_свързване = min(основен_праг, ПРАГОВЕ[0]) if options["threshold_sweep"] else основен_праг
        settings = MatchSettings(
            window_hours=float(options["window_hours"]),
            min_jaccard=float(options["min_jaccard"]),
            min_similarity=праг_за_свързване,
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

        всички = pd.concat(parts, ignore_index=True)
        всички = всички.rename(
            columns={"yt_id": "fb_id", "yt_title": "fb_text", "yt_published": "fb_published"}
        )
        всички["δ дивергенция"] = 1.0 - всички["близост"]
        matched = всички[всички["близост"] >= основен_праг].copy()
        if matched.empty:
            return self._insufficient(
                f"при праг {основен_праг} няма съответствия — намали го или разшири прозореца"
            )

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

        sweep_бележки: list[str] = []
        if options["threshold_sweep"]:
            sweep, ленти, sweep_бележки = _чувствителност_към_прага(
                всички, facebook, основен_праг, self.config
            )
            tables["Чувствителност към прага"] = sweep
            tables["Допълнителните двойки по ленти"] = ленти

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

        notes.extend(sweep_бележки)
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



def _леми(текст: str) -> set[str]:
    """Множество леми на думите — друг инструмент за близост, независим от косинуса."""
    import re

    import simplemma

    думи = re.findall(r"[а-яА-Яa-zA-Z]{3,}", str(текст).lower())
    return {simplemma.lemmatize(д, lang="bg") for д in думи}


def _чувствителност_към_прага(
    всички: pd.DataFrame, facebook: pd.DataFrame, основен_праг: float, config
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Какво се губи под прага — и по какво се различават допълнителните двойки.

    Въпросът „расте ли δ с прага“ е предрешен: δ = 1 − близост, а прагът е върху
    същата близост, тъй че средното δ на подмножеството ≥ τ е ограничено отгоре
    от 1 − τ по построение. Информативните величини са други:

    * **покритието** — каква част от Facebook публикациите изобщо получават
      съответствие при всеки праг;
    * **близостта по друг инструмент** — Jaccard на лемите между уеб заглавието
      и Facebook текста: ако допълнителните двойки при 0.30–0.50 споделят леми
      колкото и тези над 0.50, те са истински, силно преформулирани
      съответствия; ако не споделят почти нищо — вероятно са различни новини за
      едно и също лице;
    * **ръчната проверка** — извадка от допълнителните ленти с скрита лента, в
      `outputs/проверки/`, защото последната дума за „същата новина ли е“ е на
      човек.
    """
    from datetime import datetime, timezone

    import numpy as np

    общо_fb = int(len(facebook))
    всички = всички.copy()
    всички["леми · jaccard"] = [
        (lambda a, b: len(a & b) / len(a | b) if (a | b) else 0.0)(_леми(w), _леми(f))
        for w, f in zip(всички["web_title"], всички["fb_text"])
    ]
    всички["дължина_fb"] = всички["fb_text"].astype(str).str.len()
    всички["дължина_web"] = всички["web_title"].astype(str).str.len()

    редове = []
    for τ in ПРАГОВЕ:
        част = всички[всички["близост"] >= τ]
        редове.append(
            {
                "праг": τ,
                "съответствия": len(част),
                "дял от Facebook публикациите": round(len(част) / max(общо_fb, 1), 4),
                "различни уеб статии": int(част["pub_id"].nunique()),
                "средно δ (по построение ≤ 1 − праг)": round(float(част["δ дивергенция"].mean()), 4) if len(част) else np.nan,
                "средно Jaccard на лемите": round(float(част["леми · jaccard"].mean()), 4) if len(част) else np.nan,
            }
        )
    sweep = pd.DataFrame(редове)

    # Лентите: допълнителните двойки се сравняват с двете ленти над прага.
    граници = list(ПРАГОВЕ) + [1.01]
    всички["лента"] = pd.cut(всички["близост"], граници, right=False,
                            labels=[f"[{a:.2f}; {b:.2f})" for a, b in zip(граници[:-1], граници[1:])])
    ленти = (
        всички.groupby("лента", observed=True)
        .agg(
            двойки=("близост", "size"),
            **{"средно Jaccard на лемите": ("леми · jaccard", "mean")},
            **{"медиана Jaccard на лемите": ("леми · jaccard", "median")},
            **{"дял с Jaccard = 0": ("леми · jaccard", lambda s: float((s == 0).mean()))},
            **{"медианно съотношение дължини": ("дължина_fb", "median")},
        )
        .reset_index()
    )
    ленти["под основния праг"] = [
        float(str(л).strip("[").split(";")[0]) < основен_праг for л in ленти["лента"]
    ]
    ленти = ленти.round(4)

    # Извадката за ръчна проверка — лентата е скрита в ключа.
    rng = np.random.default_rng(config.project.random_seed)
    извадка = []
    for лента, част in всички.groupby("лента", observed=True):
        избор = част.sample(n=min(НА_ЛЕНТА_ЗА_ПРОВЕРКА, len(част)), random_state=int(rng.integers(0, 2**31 - 1)))
        извадка.append(избор.assign(лента=str(лента)))
    извадка_df = pd.concat(извадка, ignore_index=True)
    ред = rng.permutation(len(извадка_df))
    извадка_df = извадка_df.iloc[ред].reset_index(drop=True)
    извадка_df.insert(0, "код", [f"П{n + 1:03d}" for n in range(len(извадка_df))])

    папка = config.paths.resolved("tables").parent / "проверки" / f"B2_праг_{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    папка.mkdir(parents=True, exist_ok=True)
    извадка_df[["код", "медия", "web_title", "fb_text"]].assign(
        fb_text=lambda d: d["fb_text"].astype(str).str.slice(0, 400)
    ).to_csv(папка / "за_кодиране.csv", index=False, encoding="utf-8-sig")
    извадка_df[["код", "лента", "близост", "леми · jaccard", "jaccard", "разлика_часове", "pub_id", "fb_id"]].to_csv(
        папка / "КЛЮЧ.csv", index=False, encoding="utf-8-sig"
    )
    (папка / "ЧЕТИ_МЕ.md").write_text(
        "\n".join([
            "# B2 — ръчна проверка на двойките по ленти на близост",
            "",
            f"По {НА_ЛЕНТА_ЗА_ПРОВЕРКА} двойки от всяка лента {list(ленти['лента'].astype(str))}, разбъркани.",
            "Въпросът за всяка двойка: **същата новина ли е** (да / не / не може да се каже).",
            "",
            "* `за_кодиране.csv` — код, медия, уеб заглавие, Facebook текст. Само това се дава на кодиращия.",
            "* `КЛЮЧ.csv` — лентата, близостта и лемния Jaccard; отваря се след кодирането.",
            "",
            f"Основният праг на B2 е {основен_праг}; лентите под него са „допълнителните“ двойки,",
            "които основният резултат не вижда. Делът „същата новина“ в тях е числото, което",
            "казва колко от адаптацията е невидима за мярката.",
        ]),
        encoding="utf-8",
    )

    долни = ленти[ленти["под основния праг"]]
    горни = ленти[~ленти["под основния праг"]]
    покритие_основно = float(sweep.loc[sweep["праг"] == основен_праг, "дял от Facebook публикациите"].iloc[0])
    покритие_мин = float(sweep.iloc[0]["дял от Facebook публикациите"])
    бележки = [
        f"Чувствителност към прага: при {основен_праг} съответствие получават "
        f"{покритие_основно:.1%} от Facebook публикациите, при {ПРАГОВЕ[0]} — {покритие_мин:.1%}. "
        "Средното δ намалява с прага по построение (δ = 1 − близост) и не се тълкува.",
        f"Допълнителните двойки под прага споделят леми с уеб заглавието: медианен Jaccard "
        f"{float(долни['медиана Jaccard на лемите'].mean()):.3f} срещу "
        f"{float(горни['медиана Jaccard на лемите'].mean()):.3f} над прага, а без нито една обща лема са "
        f"{float(долни['дял с Jaccard = 0'].mean()):.1%} срещу {float(горни['дял с Jaccard = 0'].mean()):.1%}. "
        "Дали са същата новина, силно преформулирана, или друга новина за същото лице, решава "
        f"ръчната проверка в `{папка.name}`.",
    ]
    return sweep, ленти, бележки
