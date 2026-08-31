"""E5 — Афект и информационна празнина („clickbait“).

Изследователски въпрос: кои афективни и куриозитетни сигнали в заглавието
предсказват свръхнормално внимание, и различава ли се ефектът по платформи?

Тук се проверява и класическата асиметрия негативност: при равни други
условия отрицателната валентност привлича повече внимание от положителната.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import viz
from ..features.text import TEXT_FEATURE_GROUPS
from ..pipeline import AnalysisData
from ..stats import adjust_p_values, correlation, permutation_test
from .base import Experiment, ExperimentResult, Param

AFFECT_FEATURES = TEXT_FEATURE_GROUPS["affect"]
INTERROGATIVE_FEATURES = TEXT_FEATURE_GROUPS["въпросна рамка"]
TEASING_FEATURES = TEXT_FEATURE_GROUPS["подмамване"]
CURIOSITY_FEATURES = INTERROGATIVE_FEATURES + TEASING_FEATURES


class AffectCuriosityExperiment(Experiment):
    id = "E4"
    title = "Афект, любопитство и асиметрия на негативността"
    question = (
        "Кои афективни и куриозитетни сигнали предсказват свръхнормално внимание "
        "и потвърждава ли се асиметрията на негативността?"
    )
    modalities = ("текст",)
    construct = "афект и любопитство"
    platform_scope = "обединен"
    requires = ("метрики за ангажираност",)

    params = (
        Param(
            "platform",
            "Платформа",
            "select",
            default="всички",
            options=["всички", "web", "facebook", "youtube"],
            help=(
                "Обединеният режим смесва платформи, за които е известно, че дават "
                "противоположни резултати (валентност, асиметрия на негативността). "
                "За чисто твърдение пусни по отделна платформа."
            ),
        ),
        Param(
            "target",
            "Целева променлива",
            "select",
            default="y_age_adjusted",
            options=["y_age_adjusted", "y_relative", "y_log_engagement"],
        ),
        Param(
            "by_platform",
            "Разбий по платформи",
            "bool",
            default=True,
            help="Facebook и YouTube възнаграждават различни сигнали.",
        ),
        Param(
            "curiosity_split",
            "Праг за „висок индекс на любопитство“",
            "float",
            default=0.4,
            minimum=0.1,
            maximum=0.9,
            step=0.05,
        ),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        blocked = self._needs_engagement(data)
        if blocked:
            return blocked

        options = self.resolve_params(params)
        frame = data.frame

        # Обединеният обхват е деклариран, но не е задължителен: филтърът дава
        # чисто твърдение за една платформа, когато обединеното число е
        # претеглена средна от противоположни ефекти.
        if options.get("platform", "всички") != "всички":
            frame = frame[frame["platform"] == options["platform"]]
        target_column = options["target"]

        # Константните признаци се изключват: корелацията с тях е неопределена и
        # само разрежда корекцията за множествени сравнения.
        available = [
            c
            for c in AFFECT_FEATURES + CURIOSITY_FEATURES
            if c in frame.columns and frame[c].nunique(dropna=True) > 1
        ]
        if not available:
            return self._insufficient(
                "липсват афективни/куриозитетни признаци с вариация в тази извадка"
            )

        work = frame.dropna(subset=[target_column])
        if len(work) < 60:
            return self._insufficient(f"твърде малко наблюдения ({len(work)})")

        seed = self.config.project.random_seed

        # --- 1. Корелации на всички сигнали ----------------------------
        rows = []
        for feature in available:
            result = correlation(work[feature], work[target_column], seed=seed)
            rows.append(
                {
                    "признак": feature,
                    "конструкт": (
                        "афект" if feature in AFFECT_FEATURES
                        else "въпросна рамка" if feature in INTERROGATIVE_FEATURES
                        else "подмамване"
                    ),
                    "n": result.n,
                    "Spearman ρ": round(result.effect_size, 4),
                    "95% ДИ": f"[{result.ci[0]:.3f}; {result.ci[1]:.3f}]" if result.ci else "—",
                    "p": result.p_value,
                }
            )
        correlations = pd.DataFrame(rows)
        correlations["p (коригирано)"] = adjust_p_values(
            correlations["p"], self.config.stats.multiple_testing
        )
        correlations["значимо"] = correlations["p (коригирано)"] < self.config.stats.alpha
        correlations = correlations.sort_values("Spearman ρ", key=abs, ascending=False)

        tables: dict[str, pd.DataFrame] = {"Корелации със сигналите": correlations}
        figures: dict[str, object] = {
            "Сила на сигналите": viz.horizontal_bar(
                correlations.set_index("признак")["Spearman ρ"],
                title="Корелация с ангажираността",
                x_label="Spearman ρ",
            )
        }

        # --- 2. Асиметрия на негативността -----------------------------
        допълнителни: list[str] = []
        negativity = _negativity_asymmetry(work, target_column, seed)

        # Разбивката по платформи е задължителна, не украса: обединената
        # стойност е претеглена средна от два ПРОТИВОПОЛОЖНИ ефекта и не
        # описва нито едната платформа. Facebook има седем пъти повече
        # отрицателни заглавия, тъй че диктува знака на общото число.
        по_платформи = []
        for платформа, част in work.groupby("platform", dropna=False):
            отделно = _negativity_asymmetry(част, target_column, seed)
            if отделно is None:
                continue
            ред = отделно["table"].iloc[-1]
            по_платформи.append({
                "платформа": платформа,
                "отрицателни": int(отделно["table"].iloc[0]["n"]),
                "положителни": int(отделно["table"].iloc[2]["n"]),
                "средно отрицателни": отделно["table"].iloc[0]["средно"],
                "средно положителни": отделно["table"].iloc[2]["средно"],
                "Cliff's δ": ред.get("Cliff's δ"),
                "p": ред.get("p"),
            })
        if len(по_платформи) > 1:
            разбивка = pd.DataFrame(по_платформи)
            tables["Асиметрия по платформи"] = разбивка
            делта = разбивка["Cliff's δ"].dropna()
            if len({np.sign(x) for x in делта}) > 1:
                части = [
                    "{} δ = {:+.3f}".format(ред["платформа"], ред["Cliff's δ"])
                    for _, ред in разбивка.iterrows()
                    if pd.notna(ред["Cliff's δ"])
                ]
                допълнителни.append(
                    "⚠ Асиметрията на негативността е с **различен знак по "
                    "платформи**: " + "; ".join(части) + ". Обединената стойност е "
                    "претеглена средна от противоположни ефекти и не описва нито "
                    "едната платформа — цитира се по платформи, не общо."
                )
        if negativity is not None:
            tables["Асиметрия на негативността"] = negativity["table"]
            figures["Валентност и внимание"] = negativity["figure"]

        # --- 3. Ефект на високия индекс на любопитство -----------------
        curiosity_result = None
        if "t_curiosity_index" in work.columns:
            threshold = float(options["curiosity_split"])
            high = work.loc[work["t_curiosity_index"] >= threshold, target_column].to_numpy()
            low = work.loc[work["t_curiosity_index"] < threshold, target_column].to_numpy()
            if high.size >= 15 and low.size >= 15:
                curiosity_result = permutation_test(
                    high, low,
                    n_permutations=self.config.stats.n_permutations,
                    seed=seed,
                )
                tables["Ефект на индекса на любопитство"] = pd.DataFrame(
                    [
                        {
                            "група": f"висок (≥ {threshold})",
                            "n": int(high.size),
                            "средно": round(float(np.nanmean(high)), 4),
                        },
                        {
                            "група": f"нисък (< {threshold})",
                            "n": int(low.size),
                            "средно": round(float(np.nanmean(low)), 4),
                        },
                        {
                            "група": "разлика",
                            "n": int(high.size + low.size),
                            "средно": round(curiosity_result.statistic, 4),
                            "Cliff's δ": round(curiosity_result.effect_size, 4),
                            "p": curiosity_result.p_value,
                        },
                    ]
                )

        # --- 4. Разбивка по платформи ----------------------------------
        if options["by_platform"] and work["platform"].nunique() > 1:
            matrix_rows = {}
            for platform, group in work.groupby("platform"):
                if len(group) < 40:
                    continue
                matrix_rows[platform] = {
                    feature: correlation(
                        group[feature], group[target_column], seed=seed
                    ).effect_size
                    for feature in available
                }
            if matrix_rows:
                matrix = pd.DataFrame(matrix_rows).T.round(3)
                tables["Сигнали по платформи"] = matrix.reset_index(names="платформа")
                figures["Сигнали по платформи"] = viz.heatmap(
                    matrix, title="Spearman ρ по платформа"
                )

        strongest = correlations.iloc[0] if not correlations.empty else None
        summary = (
            f"Най-силен сигнал: `{strongest['признак']}` "
            f"(ρ = {strongest['Spearman ρ']:+.3f}, p = {strongest['p (коригирано)']:.4f})."
            if strongest is not None
            else "Няма изчислими сигнали."
        )
        if curiosity_result:
            summary += (
                f" Заглавията с висок индекс на любопитство се представят с "
                f"δ = {curiosity_result.effect_size:+.3f} (p = {curiosity_result.p_value:.4f})."
            )

        metrics = {
            "най-силна абсолютна корелация": float(abs(strongest["Spearman ρ"]))
            if strongest is not None
            else float("nan"),
            "значими сигнали": float(correlations["значимо"].sum()),
            "проверени сигнали": float(len(correlations)),
        }
        if negativity:
            metrics["асиметрия негативност (δ)"] = negativity["delta"]

        return self._result(
            summary=summary,
            metrics=metrics,
            tables=tables,
            figures=figures,
            notes=list(data.notes) + допълнителни,
            params=options,
        )


def _negativity_asymmetry(
    frame: pd.DataFrame, target_column: str, seed: int
) -> dict | None:
    """Сравнява вниманието към отрицателно и положително оцветени заглавия."""
    if "t_valence" not in frame.columns:
        return None

    negative = frame.loc[frame["t_valence"] < 0, target_column].to_numpy()
    positive = frame.loc[frame["t_valence"] > 0, target_column].to_numpy()
    neutral = frame.loc[frame["t_valence"] == 0, target_column].to_numpy()

    if negative.size < 15 or positive.size < 15:
        return None

    test = permutation_test(negative, positive, n_permutations=1000, seed=seed)
    table = pd.DataFrame(
        [
            {"валентност": "отрицателна", "n": int(negative.size),
             "средно": round(float(np.nanmean(negative)), 4)},
            {"валентност": "неутрална", "n": int(neutral.size),
             "средно": round(float(np.nanmean(neutral)), 4) if neutral.size else np.nan},
            {"валентност": "положителна", "n": int(positive.size),
             "средно": round(float(np.nanmean(positive)), 4)},
            {"валентност": "отриц. − полож.", "n": int(negative.size + positive.size),
             "средно": round(test.statistic, 4), "Cliff's δ": round(test.effect_size, 4),
             "p": test.p_value},
        ]
    )

    plot_frame = frame[["t_valence", target_column]].dropna()
    figure = viz.binned_means(
        plot_frame, "t_valence", target_column, bins=9,
        title="Внимание по квантили на валентността",
    )
    return {"table": table, "figure": figure, "delta": float(test.effect_size)}
