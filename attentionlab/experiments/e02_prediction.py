"""E2 — Предсказване на ангажираността от мултимодални признаци.

Изследователски въпрос: доколко наблюдаваното внимание към една публикация е
предсказуемо от характеристиките на самото съдържание и контекста му?

Това е основната „работеща“ част на модела: ако R² е близо до нула, всички
следващи твърдения за възвръщаемостта на когнитивното кодиране губят опора.
"""

from __future__ import annotations

import pandas as pd

from .. import viz
from ..modeling import fit_and_evaluate
from ..pipeline import AnalysisData
from .base import Experiment, ExperimentResult, Param


class PredictionExperiment(Experiment):
    id = "E1"
    title = "Предсказване на ангажираността"
    question = (
        "Каква част от вариацията в ангажираността се обяснява от мултимодалните "
        "признаци на съдържанието и от контекста на публикуване?"
    )
    modalities = ("текст", "изображение", "метаданни")
    construct = "привличане на внимание"
    platform_scope = "обединен"
    requires = ("метрики за ангажираност",)

    params = (
        Param(
            "target",
            "Целева променлива",
            "select",
            default="y_age_adjusted",
            options=["y_age_adjusted", "y_relative", "y_log_engagement", "y_engagement_raw"],
            help=(
                "`y_relative` е z-стойност вътре в източника — измерва представяне "
                "спрямо обичайното за медията и е най-подходяща за причинни твърдения."
            ),
        ),
        Param(
            "model",
            "Модел",
            "select",
            default="gbdt",
            options=["gbdt", "ridge"],
            help="`ridge` е интерпретируем, `gbdt` улавя нелинейности.",
        ),
        Param(
            "platform",
            "Платформа",
            "select",
            default="всички",
            options=["всички", "web", "facebook", "youtube"],
        ),
        Param(
            "importances",
            "Пермутационна важност на признаците",
            "bool",
            default=True,
            help="Забавя изпълнението, но дава основната таблица за интерпретация.",
        ),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        blocked = self._needs_engagement(data)
        if blocked:
            return blocked

        options = self.resolve_params(params)
        frame = data.frame

        if options["platform"] != "всички":
            frame = frame[frame["platform"] == options["platform"]]
        if len(frame) < 60:
            return self._insufficient(
                f"твърде малко наблюдения ({len(frame)}) — нужни са поне 60"
            )

        target_column = options["target"]
        target = frame[target_column]
        features = frame[data.feature_columns]

        seed = self.config.project.random_seed
        stats = self.config.stats

        full = fit_and_evaluate(
            features, target, frame, stats,
            label="пълен модел", model=options["model"], seed=seed,
            compute_importances=bool(options["importances"]),
        )
        baseline = fit_and_evaluate(
            features, target, frame, stats,
            label="базова линия (средно)", model="baseline", seed=seed,
        )

        comparison = pd.DataFrame([baseline.to_row(), full.to_row()])

        tables: dict[str, pd.DataFrame] = {"Резултати": comparison}
        figures = {
            "Калибрация": viz.calibration(
                full.truth, full.predictions,
                title=f"Предсказано срещу наблюдавано ({target_column})",
            )
        }

        if full.importances is not None and not full.importances.empty:
            top = full.importances.head(20)
            tables["Важност на признаците (топ 20)"] = (
                top.rename("спад в R²").reset_index().rename(columns={"index": "признак"})
            )
            figures["Важност на признаците"] = viz.horizontal_bar(
                top, title="Пермутационна важност", x_label="спад в R² при разбъркване"
            )

        notes = list(data.notes)
        notes.append(
            f"Разделяне: {stats.split}; тестов дял {stats.test_size:.0%}. "
            "При `temporal` моделът се обучава на миналото и се проверява на бъдещето."
        )
        if full.r2 < 0.05:
            notes.append(
                "R² под 0.05 — съдържанието почти не обяснява вариацията. "
                "Провери дали целевата променлива е нормализирана по източник "
                "и дали изобщо има достатъчно разнообразие в извадката."
            )

        return self._result(
            summary=(
                f"Пълният модел обяснява R² = {full.r2:.3f} "
                f"[{full.r2_ci.ci_low:.3f}; {full.r2_ci.ci_high:.3f}] "
                f"от вариацията на `{target_column}` върху {full.n_test} тестови наблюдения."
            ),
            metrics={
                "R² (пълен модел)": full.r2,
                "R² (базова линия)": baseline.r2,
                "MAE": full.mae,
                "Spearman ρ": full.spearman,
                "n (обучение)": float(full.n_train),
                "n (тест)": float(full.n_test),
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )
