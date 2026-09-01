"""E1 — Описателен профил и валидност на признаците.

Изследователски въпрос: измерват ли конструираните индекси това, което
твърдят, и различават ли се платформите систематично по тях?

Това е основата за всичко останало: ако признаците за когнитивно натоварване
корелират 0.95 помежду си, аблацията в E3 няма да значи нищо.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import viz
from ..pipeline import FEATURE_GROUPS, AnalysisData
from ..stats import describe_group_differences
from .base import Experiment, ExperimentResult, Param


class DescriptiveExperiment(Experiment):
    id = "S1"
    title = "Описателен профил и валидност на признаците"
    question = (
        "Как се разпределят мултимодалните признаци по платформи и източници "
        "и достатъчно различими ли са конструктите помежду си?"
    )
    modalities = ("текст", "изображение", "метаданни")
    construct = "—  (базова линия)"
    platform_scope = "платформата е вътре"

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
            "group_by",
            "Групиране",
            "select",
            default="platform",
            options=["platform", "outlet_name", "dataset"],
            help="По какъв разрез да се сравняват разпределенията.",
        ),
        Param(
            "top_features",
            "Брой признаци в корелационната матрица",
            "int",
            default=20,
            minimum=5,
            maximum=60,
            step=5,
        ),
        Param(
            "run_tests",
            "Пермутационни тестове между групите",
            "bool",
            default=True,
            help="Изключи при много групи — тестовете са бавни.",
        ),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        options = self.resolve_params(params)
        frame = data.frame

        # Обединеният обхват е деклариран, но не е задължителен: филтърът дава
        # чисто твърдение за една платформа, когато обединеното число е
        # претеглена средна от противоположни ефекти.
        if options.get("platform", "всички") != "всички":
            frame = frame[frame["platform"] == options["platform"]]
        if frame.empty or not data.feature_columns:
            return self._insufficient("няма заредени данни или признаци")

        group_by = options["group_by"]
        features = data.features

        # --- 1. Описателна статистика по групи -------------------------
        # Без метрики за ангажираност описваме обема на публикуване — това е
        # смисленото описание на предлагането на внимание.
        if data.has_engagement:
            summary = (
                frame.groupby(group_by)[["y_log_engagement"]]
                .agg(["count", "mean", "median", "std"])
                .round(3)
            )
            summary.columns = ["брой", "средно", "медиана", "ст. откл."]
            summary = summary.reset_index()
        else:
            summary = (
                frame.groupby(group_by)
                .agg(
                    брой=("item_id", "size"),
                    от=("published_at", "min"),
                    до=("published_at", "max"),
                )
                .reset_index()
            )
            summary["от"] = summary["от"].dt.strftime("%Y-%m-%d")
            summary["до"] = summary["до"].dt.strftime("%Y-%m-%d")

        # --- 2. Профил на конструктите по групи ------------------------
        construct_scores = pd.DataFrame(index=frame.index)
        for group_name, columns in FEATURE_GROUPS.items():
            present = [c for c in columns if c in features.columns]
            if not present:
                continue
            standardized = (features[present] - features[present].mean()) / features[
                present
            ].std().replace(0, np.nan)
            construct_scores[group_name] = standardized.mean(axis=1)

        profile = (
            construct_scores.assign(**{group_by: frame[group_by]})
            .groupby(group_by)
            .mean()
            .round(3)
        )

        # --- 3. Разграничимост на конструктите -------------------------
        # Средна вътрешногрупова срещу средна междугрупова корелация: ако
        # вътрешната не е осезаемо по-висока, конструктът не е отделен.
        discriminant = _discriminant_validity(features)

        # --- 4. Корелационна матрица на най-променливите признаци ------
        variances = features.std().sort_values(ascending=False)
        top = list(variances.head(int(options["top_features"])).index)
        correlations = features[top].corr(method="spearman").round(3)

        summary_label = (
            "Ангажираност по групи" if data.has_engagement else "Обем на публикуване по групи"
        )
        tables: dict[str, pd.DataFrame] = {
            summary_label: summary,
            "Профил на конструктите (z-стойности)": profile.reset_index(),
            "Разграничимост на конструктите": discriminant,
        }

        notes: list[str] = list(data.notes)

        # Кои конструкти НЕ минават критерия влиза в бележките, а не само в
        # таблицата. Иначе прозата отвън свива деветте реда до „конструктите са
        # разграничими“ — а три от тях не са, и точно те носят цитирани находки.
        слаби = discriminant[discriminant["разграничим"] == False]  # noqa: E712
        if not слаби.empty:
            изброени = "; ".join(
                f"{r['конструкт']} ({r['вътре в конструкта']:.3f} срещу "
                f"{r['спрямо други']:.3f})"
                for _, r in слаби.iterrows()
            )
            notes.append(
                f"⚠ {len(слаби)} от {len(discriminant)} конструкта не минават "
                f"критерия „вътрешната корелация да е с поне 0.1 над междугруповата“: "
                f"{изброени}. Това не ги обезсилва като променливи, но ги прави "
                "**сборове от различни сигнали**, а не скали с обща основа: "
                "съставките им не вървят заедно. Твърдение за такъв индекс се "
                "цитира заедно със състава му — иначе две медии с еднакъв сбор и "
                "различни съставки изглеждат еднакви."
            )

        redundant = _redundant_pairs(correlations, threshold=0.9)
        if not redundant.empty:
            tables["Силно припокриващи се признаци (|ρ| > 0.9)"] = redundant
            notes.append(
                f"{len(redundant)} двойки признаци корелират над 0.9 — "
                "разгледай сливане или отпадане преди аблацията в E3"
            )

        if data.has_engagement and options["run_tests"] and frame[group_by].nunique() <= 6:
            tests = describe_group_differences(
                frame.dropna(subset=["y_log_engagement"]),
                "y_log_engagement",
                group_by,
                n_permutations=self.config.stats.n_permutations,
                alpha=self.config.stats.alpha,
                correction=self.config.stats.multiple_testing,
                seed=self.config.project.random_seed,
            )
            if not tests.empty:
                tables["Сравнение между групите"] = tests

        figures = {
            "Корелации между признаците": viz.heatmap(
                correlations, title="Spearman ρ между най-променливите признаци"
            ),
            "Профил на конструктите": viz.heatmap(
                profile, title=f"Средни z-стойности по {group_by}", zmid=0.0
            ),
        }

        if data.has_engagement:
            figures["Разпределение на ангажираността"] = viz.distribution(
                frame["y_log_engagement"].rename("log(1+ангажираност)"),
                title="Разпределение на целевата променлива",
            )
        else:
            notes.append(
                "В корпуса няма метрики за ангажираност — описанието е на "
                "предлагането на съдържание, не на полученото внимание."
            )
            volume = (
                frame.assign(месец=frame["published_at"].dt.to_period("M").astype(str))
                .groupby(["месец", "platform"])
                .size()
                .reset_index(name="публикации")
            )
            figures["Обем на публикуване"] = viz.line(
                volume, "месец", "публикации", color="platform",
                title="Брой публикации по месеци и платформи",
            )

        metrics = {
            "брой наблюдения": float(len(frame)),
            "брой признаци": float(len(data.feature_columns)),
            "брой източници": float(frame["outlet_name"].nunique()),
            "средна вътрешноконструктна корелация": float(
                discriminant["вътре в конструкта"].mean()
            ),
        }

        return self._result(
            summary=(
                f"Профилирани са {len(frame):,} наблюдения по {len(data.feature_columns)} "
                f"признака от {frame['outlet_name'].nunique()} източника.".replace(",", " ")
            ),
            metrics=metrics,
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )


def _discriminant_validity(features: pd.DataFrame) -> pd.DataFrame:
    """Сравнява вътрешногруповата и междугруповата корелация за всеки конструкт."""
    correlations = features.corr(method="spearman").abs()
    rows: list[dict[str, object]] = []

    for name, columns in FEATURE_GROUPS.items():
        inside = [c for c in columns if c in correlations.columns]
        if len(inside) < 2:
            continue
        outside = [c for c in correlations.columns if c not in inside]

        within = correlations.loc[inside, inside].to_numpy()
        within_mean = float(np.nanmean(within[np.triu_indices_from(within, k=1)]))
        between_mean = (
            float(np.nanmean(correlations.loc[inside, outside].to_numpy())) if outside else np.nan
        )

        # Взаимно изключващи се фиктивни променливи (форматът: снимка ИЛИ
        # връзка ИЛИ видео) корелират отрицателно помежду си по устройство —
        # щом едната е 1, другите са 0. За тях критерият „вътрешната корелация
        # да е по-висока“ е безсмислен и се отбелязва, вместо да се отчита провал.
        блок = features[inside]
        двоични = all(set(блок[c].dropna().unique()) <= {0.0, 1.0} for c in inside)
        едно_от_многото = двоични and bool((блок.fillna(0).sum(axis=1) <= 1.0001).all())

        rows.append(
            {
                "конструкт": name,
                "признаци": len(inside),
                "вътре в конструкта": round(within_mean, 3),
                "спрямо други": round(between_mean, 3),
                "разлика": round(within_mean - between_mean, 3),
                "разграничим": "не се оценява"
                if едно_от_многото
                else bool(within_mean > between_mean + 0.1),
            }
        )

    return pd.DataFrame(rows)


def _redundant_pairs(correlations: pd.DataFrame, threshold: float = 0.9) -> pd.DataFrame:
    """Двойки признаци, които на практика измерват едно и също."""
    rows = []
    columns = list(correlations.columns)
    for i, left in enumerate(columns):
        for right in columns[i + 1 :]:
            value = correlations.loc[left, right]
            if pd.notna(value) and abs(value) > threshold:
                rows.append({"признак A": left, "признак B": right, "ρ": round(value, 3)})
    return pd.DataFrame(rows)
