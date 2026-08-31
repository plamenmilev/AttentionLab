"""S7 — Кросмодална съгласуваност заглавие ↔ thumbnail.

Изследователски въпрос: доколко визуалният материал съответства на текстовото
обещание и различават ли се медиите систематично по това?

Ниската съгласуваност е механизъм на примамката: картинката обещава едно,
заглавието — друго. Тук тя се измерва като косинусова близост в общото
пространство на CLIP, за YouTube корпуса, където има локални thumbnail файлове.

Без метрики за ангажираност твърдението е описателно: измерваме **практиката**
на медиите, не ефекта ѝ върху публиката.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import viz
from ..embeddings import CrossModalEmbedder
from ..pipeline import AnalysisData, construct_scores
from ..stats import adjust_p_values, correlation, describe_group_differences
from .base import Experiment, ExperimentResult, Param


def _partial_spearman(x: pd.Series, y: pd.Series, control: pd.Series) -> float:
    """Ранговa корелация между x и y, изчистена от влиянието на `control`.

    Смята се като корелация между остатъците от линейните регресии на ранговете —
    стандартният непараметричен начин да се извади един смущаващ фактор.
    """
    from scipy.stats import rankdata, spearmanr

    frame = pd.DataFrame({"x": x, "y": y, "c": control}).dropna()
    if len(frame) < 30 or frame["c"].nunique() < 3:
        return float("nan")

    ranks = {name: rankdata(frame[name].to_numpy()) for name in ("x", "y", "c")}
    control_ranks = ranks["c"]

    def residual(values):
        slope, intercept = np.polyfit(control_ranks, values, 1)
        return values - (slope * control_ranks + intercept)

    return float(spearmanr(residual(ranks["x"]), residual(ranks["y"])).statistic)


def _shuffle_test(
    text_vectors: np.ndarray,
    image_vectors: np.ndarray,
    *,
    seed: int,
    n_permutations: int = 200,
) -> dict[str, float]:
    """Сравнява истинските двойки заглавие–картинка със случайно разбъркани.

    Това е проверката, без която числата от S7 не значат нищо: ако моделът не
    различава коя картинка върви с кое заглавие, „съгласуваността“ е шум.
    """
    mask = np.isfinite(image_vectors).all(axis=1)
    text_vectors, image_vectors = text_vectors[mask], image_vectors[mask]
    if len(text_vectors) < 30:
        return {"matched": np.nan, "shuffled": np.nan, "gap": np.nan,
                "cohens_d": np.nan, "p": np.nan}

    matched = np.sum(text_vectors * image_vectors, axis=1)

    rng = np.random.default_rng(seed)
    shuffled_means = np.empty(n_permutations, dtype=float)
    shuffled_all: list[np.ndarray] = []
    for i in range(n_permutations):
        order = rng.permutation(len(image_vectors))
        values = np.sum(text_vectors * image_vectors[order], axis=1)
        shuffled_means[i] = values.mean()
        if i < 20:
            shuffled_all.append(values)

    shuffled = np.concatenate(shuffled_all)
    pooled = np.sqrt((matched.var(ddof=1) + shuffled.var(ddof=1)) / 2.0)
    cohens_d = float((matched.mean() - shuffled.mean()) / pooled) if pooled > 0 else np.nan
    p_value = float((np.sum(shuffled_means >= matched.mean()) + 1) / (n_permutations + 1))

    return {
        "matched": float(matched.mean()),
        "shuffled": float(shuffled.mean()),
        "gap": float(matched.mean() - shuffled.mean()),
        "cohens_d": cohens_d,
        "p": p_value,
    }


class CrossModalExperiment(Experiment):
    id = "S7"
    title = "Кросмодална съгласуваност заглавие ↔ изображение"
    question = (
        "Доколко визуалният материал съответства на текстовото обещание и "
        "различават ли се медиите по това?"
    )
    modalities = ("текст", "изображение")
    construct = "изненада и примамка"
    platform_scope = "една платформа"
    requires = ("images", "clip")

    params = (
        Param(
            "max_items",
            "Таван на изображенията",
            "int",
            default=200000,
            minimum=200,
            maximum=500000,
            step=200,
            help=(
                "CLIP на CPU обработва около 23 изображения в секунда, тоест целият "
                "корпус миниатюри отнема под час. Таванът е нарочно над обема: щом "
                "корпусът порасне, той не бива да реже мълчаливо. Веднъж вече го "
                "направи — при 65 000 и корпус от 88 494 покритието падна от 99% на "
                "73%, без това да личи никъде освен в едно число."
            ),
        ),
        Param(
            "by_outlet",
            "Сравни медиите помежду им",
            "bool",
            default=True,
        ),
        Param(
            "over_time",
            "Проследи във времето",
            "bool",
            default=True,
        ),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        options = self.resolve_params(params)
        frame = data.frame

        if "image_path" not in frame.columns:
            return self._insufficient("липсва колона `image_path`")

        candidates = frame.dropna(subset=["image_path", "title", "published_at"])
        candidates = candidates[candidates["image_path"].astype(str).str.strip() != ""]
        if len(candidates) < 100:
            return self._insufficient(
                f"само {len(candidates)} записа имат едновременно заглавие и изображение"
            )

        seed = self.config.project.random_seed
        общо_налични = len(candidates)

        if len(candidates) > options["max_items"]:

            candidates = candidates.sample(int(options["max_items"]), random_state=seed)
        candidates = candidates.sort_values("published_at").copy()

        try:
            embedder = CrossModalEmbedder(self.config)
            text_vectors = embedder.encode_text(candidates["title"].astype(str).tolist())
            image_vectors = embedder.encode_images(
                candidates["image_path"].tolist(),
                root=self.config.paths.resolved("raw"),
            )
        except RuntimeError as exc:
            return self._insufficient(str(exc))

        candidates["съгласуваност"] = np.sum(text_vectors * image_vectors, axis=1)
        usable = candidates.dropna(subset=["съгласуваност"])
        if len(usable) < 50:
            return self._insufficient(
                f"успешно обработени са само {len(usable)} изображения — "
                "провери дали пътищата в `image_path` сочат към налични файлове"
            )

        # --- проверка за валидност на самата мярка ---------------------
        # Ако истинските двойки заглавие–картинка не се различават от случайно
        # разбърканите, мярката не работи за този език и всичко по-нататък е шум.
        # Затова проверката е част от експеримента, а не отделна стъпка.
        validity = _shuffle_test(
            text_vectors, image_vectors, seed=seed, n_permutations=200
        )

        described = usable["съгласуваност"].describe().round(4)
        tables: dict[str, pd.DataFrame] = {
            "Валидност на мярката": pd.DataFrame(
                [
                    {"група": "истински двойки", "средна близост": round(validity["matched"], 4)},
                    {"група": "разбъркани двойки", "средна близост": round(validity["shuffled"], 4)},
                    {
                        "група": "разлика",
                        "средна близост": round(validity["gap"], 4),
                        "Cohen's d": round(validity["cohens_d"], 3),
                        "p": validity["p"],
                    },
                ]
            ),
            "Описателни": pd.DataFrame(
                {"показател": described.index, "стойност": described.to_numpy()}
            ),
        }
        figures: dict[str, object] = {
            "Разпределение": viz.distribution(
                usable["съгласуваност"], title="Съгласуваност заглавие ↔ изображение"
            )
        }

        # --- 1. Различия между медиите ---------------------------------
        if options["by_outlet"] and usable["outlet_name"].nunique() > 1:
            by_outlet = (
                usable.groupby("outlet_name")["съгласуваност"]
                .agg(["count", "mean", "std"])
                .round(4)
                .sort_values("mean")
                .reset_index()
                .rename(
                    columns={
                        "outlet_name": "медия",
                        "count": "n",
                        "mean": "средно",
                        "std": "ст. откл.",
                    }
                )
            )
            tables["Съгласуваност по медии"] = by_outlet
            figures["По медии"] = viz.horizontal_bar(
                by_outlet.set_index("медия")["средно"],
                title="Средна съгласуваност по медия",
                x_label="косинусова близост",
            )

            if usable["outlet_name"].nunique() <= 6:
                differences = describe_group_differences(
                    usable, "съгласуваност", "outlet_name",
                    n_permutations=min(self.config.stats.n_permutations, 500),
                    alpha=self.config.stats.alpha,
                    correction=self.config.stats.multiple_testing,
                    seed=seed,
                )
                if not differences.empty:
                    tables["Сравнение между медиите"] = differences

        # --- 2. Връзка с текстовите сигнали ----------------------------
        # Дължината на заглавието е очевиден смущаващ фактор: колкото повече
        # думи, толкова повече опорни точки има кросмодалният модел, така че
        # съгласуваността расте по чисто механична причина. Затова до всяка
        # корелация стои и частичната, изчистена от дължината.
        scores = construct_scores(data).loc[usable.index]
        length = usable["t_words"] if "t_words" in usable else None

        rows = []
        for construct in scores.columns:
            result = correlation(scores[construct], usable["съгласуваност"], seed=seed)
            partial = (
                _partial_spearman(scores[construct], usable["съгласуваност"], length)
                if length is not None
                else float("nan")
            )
            rows.append(
                {
                    "конструкт": construct,
                    "n": result.n,
                    "Spearman ρ": round(result.effect_size, 4),
                    "ρ без дължината": round(partial, 4),
                    "95% ДИ": f"[{result.ci[0]:.3f}; {result.ci[1]:.3f}]" if result.ci else "—",
                    "p": result.p_value,
                }
            )
        links = pd.DataFrame(rows)
        shrunk: list[str] = []
        if not links.empty:
            links["p (коригирано)"] = adjust_p_values(
                links["p"], self.config.stats.multiple_testing
            )
            links["значимо"] = links["p (коригирано)"] < self.config.stats.alpha
            tables["Връзка със сигналите в заглавието"] = links

            # Конструкти, чиято връзка се стопява наполовина щом се извади
            # дължината — там ефектът е бил предимно механичен.
            raw = links["Spearman ρ"].abs()
            adjusted = links["ρ без дължината"].abs()
            shrunk = links.loc[(raw > 0.1) & (adjusted < raw / 2), "конструкт"].tolist()

        # --- 3. Динамика във времето -----------------------------------
        if options["over_time"]:
            monthly = (
                usable.assign(
                    месец=pd.to_datetime(usable["published_at"], utc=True)
                    .dt.tz_convert(self.config.project.timezone)
                    .dt.strftime("%Y-%m")
                )
                .groupby("месец")["съгласуваност"]
                .agg(["count", "mean"])
                .reset_index()
                .rename(columns={"count": "n", "mean": "средно"})
            )
            if len(monthly) >= 6:
                tables["Динамика по месеци"] = monthly.round(4)
                figures["Динамика"] = viz.line(
                    monthly, "месец", "средно",
                    title="Средна съгласуваност по месеци",
                )

        # --- 4. Качествени примери -------------------------------------
        tables["Най-несъгласувани публикации"] = (
            usable.nsmallest(15, "съгласуваност")[
                ["outlet_name", "published_at", "title", "съгласуваност"]
            ]
            .assign(published_at=lambda t: t["published_at"].dt.strftime("%Y-%m-%d"))
            .round({"съгласуваност": 3})
            .reset_index(drop=True)
            .rename(columns={"outlet_name": "медия", "published_at": "дата", "title": "заглавие"})
        )

        coverage = len(usable) / len(frame[frame["platform"] == "youtube"]) if (frame["platform"] == "youtube").any() else float("nan")
        notes = list(data.notes)
        if общо_налични > options["max_items"]:
            notes.append(
                f"⚠ Таванът отряза: обработени {options['max_items']:,} от "
                f"{общо_налични:,} налични изображения ("
                f"{options['max_items'] / общо_налични:.0%} покритие). Числата са "
                "върху случайна част, не върху всичко — вдигни тавана за пълно покритие."
            )
        if shrunk:
            notes.append(
                "Връзката с "
                + ", ".join(shrunk)
                + " се стопява наполовина, щом се извади дължината на заглавието — "
                "тя е била предимно механична: повече думи дават на модела повече "
                "опорни точки. Ползвай колоната „ρ без дължината“."
            )
        notes.append(
            f"Обработени са {len(usable)} изображения. Абсолютната стойност на "
            "косинусовата близост при CLIP не е интерпретируема сама по себе си — "
            "смисъл имат само сравненията между медии и във времето."
        )
        if validity["cohens_d"] < 0.5:
            notes.append(
                f"⚠ Истинските двойки се различават от случайно разбърканите само с "
                f"d = {validity['cohens_d']:.2f}. Мярката почти не разграничава — "
                "най-вероятната причина е, че кросмодалният модел не покрива добре "
                "българския. Не гради изводи върху тези числа, преди мярката да е "
                "валидирана с ръчно кодирана извадка."
            )
        else:
            notes.append(
                f"Мярката разграничава: истинските двойки превъзхождат случайните с "
                f"d = {validity['cohens_d']:.2f} (p = {validity['p']:.4f})."
            )

        return self._result(
            summary=(
                f"Средна съгласуваност {usable['съгласуваност'].mean():.3f} "
                f"(ст. откл. {usable['съгласуваност'].std():.3f}) върху "
                f"{len(usable)} публикации от {usable['outlet_name'].nunique()} медии. "
                f"Валидност: истинските двойки превъзхождат разбърканите с "
                f"d = {validity['cohens_d']:.2f}."
            ),
            metrics={
                "средна съгласуваност": float(usable["съгласуваност"].mean()),
                "ст. откл.": float(usable["съгласуваност"].std()),
                "валидност (Cohen's d)": validity["cohens_d"],
                "обработени изображения": float(len(usable)),
                "покритие на YouTube корпуса": coverage,
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )
