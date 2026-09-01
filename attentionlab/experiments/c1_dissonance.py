"""C1 — Индекс на семантичен дисонанс (Δ) между уеб заглавие и YouTube миниатюра.

Съответства на C1 от пътната карта. Работи върху таблицата
`matched_pairs` от A2: уеб заглавието е **обещанието**, а миниатюрата в YouTube
е визуалната **доставка**. Δ = 1 − cos(текст, изображение).

Две неща отличават този експеримент от S7 и трябва да са ясни в текста:

* S7 сравнява YouTube заглавие със собствената му миниатюра — вътрешна
  съгласуваност на един пост. C1 сравнява **уеб** заглавието с YouTube
  миниатюрата — разминаване между това, което медията обещава на сайта си, и
  това, което показва във видеоплатформата.
* A2 обаче показа, че 52% от свързаните двойки имат **буквално идентично**
  заглавие. За тях двете постановки съвпадат математически. Затова резултатът
  се дава винаги разделно за двете подгрупи — иначе средната стойност смесва
  две различни неща.

Текстът се кодира с многоезичния CLIP енкодер: оригиналният е само за
английски и върху кирилица дава шум.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import viz
from ..embeddings import CrossModalEmbedder
from ..matching import load_matched_pairs
from ..pipeline import AnalysisData
from ..stats import correlation, permutation_test
from .base import Experiment, ExperimentResult, Param


class DissonanceExperiment(Experiment):
    id = "C1"
    title = "Индекс на семантичен дисонанс (уеб заглавие ↔ YouTube миниатюра)"
    question = (
        "Колко се разминава визуалната доставка в YouTube от текстовото обещание "
        "на сайта, и различават ли се медиите по това?"
    )
    modalities = ("текст", "изображение")
    construct = "семантичен дисонанс"
    platform_scope = "кросплатформен"
    requires = ("matched_pairs", "clip")

    params = (
        Param(
            "max_items",
            "Таван на двойките",
            "int",
            default=200000,
            minimum=200,
            maximum=500000,
            step=200,
            help=(
                "CLIP на CPU обработва около 23 изображения в секунда. Ползват се "
                "всички свързани двойки: индексът на дисонанс носи главното твърдение "
                "в анализа и не бива да стъпва на извадка. Таванът стои само като "
                "предпазител и е нарочно над обема — при 34 000 и 48 155 налични "
                "двойки той режеше, а помощният текст твърдеше обратното."
            ),
        ),
        Param(
            "identical_threshold",
            "Праг за „идентично заглавие“",
            "float",
            default=0.98,
            minimum=0.9,
            maximum=1.0,
            step=0.01,
            help="Двойките над този праг се отчитат отделно — при тях адаптация няма.",
        ),
        Param(
            "with_views",
            "Търси връзка с гледанията",
            "bool",
            default=True,
            help="Изисква събрана статистика от YouTube Data API.",
        ),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        options = self.resolve_params(params)

        pairs = load_matched_pairs(self.config)
        if pairs is None or pairs.empty:
            return self._insufficient(
                "липсва таблицата `matched_pairs` — пусни първо A2"
            )

        usable = pairs[pairs["image_path"].astype(str).str.strip() != ""]
        usable = usable.dropna(subset=["web_title"])
        if len(usable) < 100:
            return self._insufficient(
                f"само {len(usable)} двойки имат едновременно уеб заглавие и миниатюра"
            )

        seed = self.config.project.random_seed
        общо_налични = len(usable)

        if len(usable) > options["max_items"]:

            usable = usable.sample(int(options["max_items"]), random_state=seed)
        usable = usable.copy()

        try:
            embedder = CrossModalEmbedder(self.config)
            text_vectors = embedder.encode_text(usable["web_title"].astype(str).tolist())
            image_vectors = embedder.encode_images(
                usable["image_path"].tolist(), root=self.config.paths.resolved("raw")
            )
        except RuntimeError as exc:
            return self._insufficient(str(exc))

        similarity = np.sum(text_vectors * image_vectors, axis=1)
        usable["съгласуваност"] = similarity
        usable["Δ дисонанс"] = 1.0 - similarity
        usable = usable.dropna(subset=["Δ дисонанс"])

        if len(usable) < 50:
            return self._insufficient(
                f"успешно обработени са само {len(usable)} миниатюри"
            )

        # Двете подгрупи — с и без реално преформулиране на заглавието.
        threshold = float(options["identical_threshold"])
        usable["подгрупа"] = np.where(
            usable["близост"] >= threshold, "идентично заглавие", "преформулирано"
        )

        # --- валидност на мярката --------------------------------------
        validity = _shuffle_validity(text_vectors, image_vectors, seed=seed)

        by_group = (
            usable.groupby("подгрупа")["Δ дисонанс"]
            .agg(["count", "mean", "std", "median"])
            .round(4)
            .reset_index()
            .rename(columns={"count": "n", "mean": "средно", "std": "ст. откл.", "median": "медиана"})
        )

        tables: dict[str, pd.DataFrame] = {
            "Валидност на мярката": pd.DataFrame(
                [
                    {"група": "истински двойки", "средна близост": round(validity["matched"], 4)},
                    {"група": "разбъркани двойки", "средна близост": round(validity["shuffled"], 4)},
                    {"група": "разлика", "средна близост": round(validity["gap"], 4),
                     "Cohen's d": round(validity["cohens_d"], 3)},
                ]
            ),
            "Δ по подгрупи": by_group,
        }

        # --- по медии, разделно за двете подгрупи ----------------------
        by_outlet = (
            usable.groupby(["медия", "подгрупа"])["Δ дисонанс"]
            .agg(["count", "mean", "std"])
            .round(4)
            .reset_index()
            .rename(columns={"count": "n", "mean": "средно Δ", "std": "ст. откл."})
        )
        tables["Δ по медии и подгрупи"] = by_outlet

        overall_outlet = (
            usable.groupby("медия")["Δ дисонанс"].mean().sort_values(ascending=False)
        )

        figures: dict[str, object] = {
            "Δ по медии": viz.horizontal_bar(
                overall_outlet, title="Среден индекс на дисонанс", x_label="Δ"
            ),
            "Разпределение на Δ": viz.distribution(
                usable["Δ дисонанс"], title="Индекс на семантичен дисонанс"
            ),
        }

        matrix = by_outlet.pivot(index="медия", columns="подгрупа", values="средно Δ")
        if matrix.shape[1] > 1:
            figures["Δ по подгрупи и медии"] = viz.heatmap(
                matrix.round(4), title="Дисонанс: идентични срещу преформулирани", zmid=None
            )

        notes = [
            "Δ = 1 − косинусова близост между **уеб** заглавието и YouTube "
            "миниатюрата. Това е разминаване между обещанието на сайта и "
            "визуалната доставка във видеоплатформата — различно от S7, който "
            "мери вътрешната съгласуваност на самия YouTube пост.",
            f"Абсолютната стойност на Δ при CLIP не е интерпретируема сама по "
            f"себе си (средно {usable['Δ дисонанс'].mean():.3f}); смисъл имат "
            "сравненията между медии и подгрупи.",
        ]

        identical_share = float((usable["подгрупа"] == "идентично заглавие").mean())
        notes.append(
            f"{identical_share:.0%} от двойките имат практически идентично "
            "заглавие на двете платформи. За тях C1 съвпада математически с S7 — "
            "затова всички сравнения се дават разделно."
        )

        if validity["cohens_d"] < 0.5:
            notes.append(
                f"⚠ Истинските двойки се различават от разбърканите само с "
                f"d = {validity['cohens_d']:.2f} — мярката почти не разграничава."
            )

        # --- връзка с гледанията ---------------------------------------
        metrics: dict[str, float] = {
            "средно Δ": float(usable["Δ дисонанс"].mean()),
            "ст. откл. Δ": float(usable["Δ дисонанс"].std()),
            "валидност (Cohen's d)": validity["cohens_d"],
            "двойки": float(len(usable)),
            "дял идентични": identical_share,
        }

        if options["with_views"] and "views" in usable and usable["views"].notna().any():
            views_frame = usable.dropna(subset=["views"]).copy()
            views_frame["log_гледания"] = np.log1p(views_frame["views"])

            # Възрастта е задължителен контрол: гледанията са моментна снимка.
            if "age_days" in views_frame and views_frame["age_days"].notna().any():
                views_frame["очаквано"] = _expected_by_age(views_frame)
                views_frame["остатък"] = (
                    views_frame["log_гледания"] - views_frame["очаквано"]
                )
                target, target_name = views_frame["остатък"], "гледания (изчистени от възраст и медия)"
            else:
                target, target_name = views_frame["log_гледания"], "log гледания"
                notes.append(
                    "⚠ Няма данни за възрастта на видеата — връзката с гледанията "
                    "не е контролирана за времето на натрупване."
                )

            rows = []
            for subgroup, group in views_frame.groupby("подгрупа"):
                if len(group) < 50:
                    continue
                result = correlation(
                    group["Δ дисонанс"], target.loc[group.index], seed=seed
                )
                rows.append(
                    {
                        "подгрупа": subgroup,
                        "n": result.n,
                        "Spearman ρ": round(result.effect_size, 4),
                        "95% ДИ": f"[{result.ci[0]:.3f}; {result.ci[1]:.3f}]" if result.ci else "—",
                        "p": result.p_value,
                    }
                )
            overall = correlation(views_frame["Δ дисонанс"], target, seed=seed)
            rows.append(
                {
                    "подгрупа": "всички",
                    "n": overall.n,
                    "Spearman ρ": round(overall.effect_size, 4),
                    "95% ДИ": f"[{overall.ci[0]:.3f}; {overall.ci[1]:.3f}]" if overall.ci else "—",
                    "p": overall.p_value,
                }
            )
            tables[f"Дисонанс и {target_name}"] = pd.DataFrame(rows)

            # Двете подгрупи имат различен състав по медии — Euronews дава 8 574
            # идентични срещу 1 474 преформулирани, БНР почти само
            # преформулирани. Затова разликата между подгрупите се проверява и
            # ВЪТРЕ в медията: ако там изчезне, тя е състав, не механизъм.
            вътре = []
            for (медия, subgroup), група in views_frame.groupby(["медия", "подгрупа"]):
                if len(група) < 300:
                    continue
                r = correlation(група["Δ дисонанс"], target.loc[група.index], seed=seed)
                вътре.append(
                    {
                        "медия": медия,
                        "подгрупа": subgroup,
                        "n": r.n,
                        "Spearman ρ": round(r.effect_size, 4),
                        "p": round(r.p_value, 4),
                    }
                )
            if вътре:
                по_медии = pd.DataFrame(вътре)
                tables["Дисонанс и внимание по медии и подгрупи"] = по_медии
                двойни = по_медии.pivot(index="медия", columns="подгрупа", values="Spearman ρ").dropna()
                if len(двойни) >= 3 and set(двойни.columns) >= {"идентично заглавие", "преформулирано"}:
                    по_силни = int(
                        (двойни["идентично заглавие"] < двойни["преформулирано"]).sum()
                    )
                    notes.append(
                        f"Разликата между подгрупите се проверява и вътре в медията: "
                        f"при {по_силни} от {len(двойни)} медии с достатъчно наблюдения "
                        "и в двете подгрупи връзката е по-силно отрицателна там, където "
                        "заглавието е копирано. Съставът по медии се различава силно "
                        "между подгрупите, тъй че без тази проверка разликата не може "
                        "да се тълкува като механизъм."
                    )

            figures["Дисонанс и внимание"] = viz.binned_means(
                views_frame.assign(_цел=target), "Δ дисонанс", "_цел", bins=10,
                title=f"Средно {target_name} по квантили на Δ",
            )
            metrics["ρ (Δ ↔ гледания)"] = overall.effect_size

            # Крайните групи — материалът за оптимизационния модел в C2.
            low = views_frame.loc[views_frame["Δ дисонанс"] <= views_frame["Δ дисонанс"].quantile(0.25)]
            high = views_frame.loc[views_frame["Δ дисонанс"] >= views_frame["Δ дисонанс"].quantile(0.75)]
            if len(low) >= 30 and len(high) >= 30:
                contrast = permutation_test(
                    target.loc[high.index].to_numpy(),
                    target.loc[low.index].to_numpy(),
                    n_permutations=min(self.config.stats.n_permutations, 1000),
                    seed=seed,
                )
                tables["Висок срещу нисък дисонанс"] = pd.DataFrame(
                    [
                        {"група": "нисък Δ (долен квартил)", "n": len(low),
                         "средно": round(float(target.loc[low.index].mean()), 4)},
                        {"група": "висок Δ (горен квартил)", "n": len(high),
                         "средно": round(float(target.loc[high.index].mean()), 4)},
                        {"група": "разлика", "n": len(low) + len(high),
                         "средно": round(contrast.statistic, 4),
                         "Cliff's δ": round(contrast.effect_size, 4),
                         "p": contrast.p_value},
                    ]
                )
                metrics["Cliff's δ (висок−нисък Δ)"] = contrast.effect_size

        # Записваме обогатената таблица: C2 стъпва върху нея и така CLIP не се
        # пуска повторно за същите двойки.
        dissonance_path = (
            self.config.paths.resolved("interim") / "dissonance_pairs.parquet"
        )
        usable.to_parquet(dissonance_path, index=False)
        notes.append(f"Стойностите на Δ са записани в `{dissonance_path.name}` за C2.")

        # Таванът вече е над обема, но ако някога пак реже, това трябва да се
        # вижда в резултата, а не да се открива чрез сравнение на две числа в
        # различни таблици. Веднъж вече мина незабелязано: 34 000 от 48 155
        # двойки, при помощен текст, който твърдеше „ползват се всички“.
        if общо_налични > options["max_items"]:
            notes.append(
                f"⚠ Таванът отряза: обработени {options['max_items']:,} от "
                f"{общо_налични:,} налични двойки "
                f"({options['max_items'] / общо_налични:.0%} покритие). Числата са "
                "върху случайна част — вдигни тавана за пълно покритие."
            )

        tables["Най-дисонантни двойки"] = (
            usable.nlargest(15, "Δ дисонанс")[
                ["медия", "подгрупа", "Δ дисонанс", "web_title", "yt_title"]
            ].round(3).reset_index(drop=True)
        )

        return self._result(
            summary=(
                f"Среден дисонанс Δ = {usable['Δ дисонанс'].mean():.3f} върху "
                f"{len(usable)} двойки от {usable['медия'].nunique()} медии "
                f"(валидност d = {validity['cohens_d']:.2f}). "
                f"{identical_share:.0%} от двойките са с идентично заглавие."
            ),
            metrics=metrics,
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )


def _expected_by_age(frame: pd.DataFrame) -> pd.Series:
    """Очаквани log-гледания според възрастта, оценени вътре във всяка медия."""
    expected = pd.Series(np.nan, index=frame.index, dtype=float)
    for _, group in frame.groupby("медия"):
        mask = group["age_days"].notna() & group["log_гледания"].notna()
        if mask.sum() < 20:
            expected.loc[group.index] = group["log_гледания"].mean()
            continue
        subset = group.loc[mask]
        x = np.log1p(subset["age_days"].to_numpy(dtype=float))
        y = subset["log_гледания"].to_numpy(dtype=float)
        if np.std(x) < 1e-9:
            expected.loc[group.index] = y.mean()
            continue
        slope, intercept = np.polyfit(x, y, 1)
        expected.loc[group.index] = slope * np.log1p(
            group["age_days"].to_numpy(dtype=float)
        ) + intercept
    return expected


def _shuffle_validity(
    text_vectors: np.ndarray, image_vectors: np.ndarray, *, seed: int
) -> dict[str, float]:
    """Истинските двойки срещу случайно разбъркани — проверка, че мярката работи."""
    mask = np.isfinite(image_vectors).all(axis=1)
    text_vectors, image_vectors = text_vectors[mask], image_vectors[mask]
    if len(text_vectors) < 30:
        return {"matched": np.nan, "shuffled": np.nan, "gap": np.nan, "cohens_d": np.nan}

    matched = np.sum(text_vectors * image_vectors, axis=1)
    rng = np.random.default_rng(seed)
    shuffled = np.concatenate(
        [
            np.sum(text_vectors * image_vectors[rng.permutation(len(image_vectors))], axis=1)
            for _ in range(20)
        ]
    )
    pooled = np.sqrt((matched.var(ddof=1) + shuffled.var(ddof=1)) / 2.0)
    return {
        "matched": float(matched.mean()),
        "shuffled": float(shuffled.mean()),
        "gap": float(matched.mean() - shuffled.mean()),
        "cohens_d": float((matched.mean() - shuffled.mean()) / pooled) if pooled > 0 else np.nan,
    }
