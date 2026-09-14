"""S8 — Мултимодална информативност (аблация без метрики).

Изследователски въпрос: носят ли различните модалности **различна** информация,
или само повтарят една и съща?

Без метрики за ангажираност аблацията не може да се прави срещу получено
внимание. Затова тук задачата е друга, но методологически същата: доколко
модалностите позволяват да се разпознае **кой** е публикувал и **къде**. Ако
почеркът на медията е разпознаваем от заглавието, значи признаците улавят
реални стилови различия, а не шум — и това е предпоставката, без която всички
останали сравнения между медии губят смисъл.

Това е и валидационният експеримент за мултимодалната теза: ако добавянето на
визуалната модалност вдига точността над текстовата сама, модалностите носят
допълваща се информация.
"""

from __future__ import annotations

import pandas as pd

from .. import viz
from ..modeling import ClassificationResult, fit_classifier
from ..pipeline import MODALITY_GROUPS, AnalysisData
from .base import Experiment, ExperimentResult, Param


class ModalityInformativenessExperiment(Experiment):
    id = "S8"
    title = "Мултимодална информативност"
    question = (
        "Носят ли модалностите различна информация, или само повтарят една и съща?"
    )
    modalities = ("текст", "изображение", "метаданни")
    construct = "методологичен"
    #: Въпросът се задава поотделно във всяка платформа: обединено моделът би
    #: разпознавал платформата, не медията. Пускачът обхожда трите; при ръчно
    #: пускане с `--param platform=…` вариантът се задава тук, иначе трите
    #: пускания получават един ключ и се презаписват в консолидацията.
    platform_scope = "по платформи"

    params = (
        Param(
            "target",
            "Какво се разпознава",
            "select",
            default="медия",
            options=["медия", "платформа"],
            help=(
                "„медия“ проверява дали почеркът на редакцията е разпознаваем; "
                "„платформа“ — дали съдържанието се различава по канал."
            ),
        ),
        Param(
            "platform",
            "Ограничи до платформа",
            "select",
            default="web",
            options=["всички", "web", "facebook", "youtube"],
            help="При „медия“ ограничението е важно — иначе моделът познава платформата.",
        ),
        Param(
            "importances",
            "Важност на признаците",
            "bool",
            default=True,
        ),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        options = self.resolve_params(params)
        frame = data.frame

        if options["platform"] != "всички":
            frame = frame[frame["platform"] == options["platform"]]
        if len(frame) < 500:
            return self._insufficient(f"твърде малко записи ({len(frame)})")

        target_column = "outlet_name" if options["target"] == "медия" else "platform"
        target = frame[target_column].astype(str)

        if target.nunique() < 2:
            return self._insufficient(
                f"в тази извадка има само една стойност на „{options['target']}“"
            )

        seed = self.config.project.random_seed
        stats = self.config.stats

        results: list[ClassificationResult] = []

        full = fit_classifier(
            frame[data.feature_columns], target, frame, stats,
            label="всички модалности", seed=seed,
            compute_importances=bool(options["importances"]),
        )
        results.append(full)

        skipped: list[str] = []
        for modality in MODALITY_GROUPS:
            columns = [c for c in data.modality_columns(modality) if frame[c].notna().any()]
            if not columns:
                # Визуалните признаци съществуват само за YouTube — при друга
                # платформа модалността просто отсъства, а не „не помага“.
                skipped.append(modality)
                continue
            results.append(
                fit_classifier(
                    frame[columns], target, frame, stats,
                    label=f"само {modality}", seed=seed,
                )
            )

        # Колко губи пълният модел без всяка модалност — уникалният ѝ принос.
        unique_rows = []
        for modality in MODALITY_GROUPS:
            if modality in skipped:
                continue
            columns = set(data.modality_columns(modality))
            remaining = [c for c in data.feature_columns if c not in columns]
            if not columns or not remaining:
                continue
            without = fit_classifier(
                frame[remaining], target, frame, stats,
                label=f"без {modality}", seed=seed,
            )
            unique_rows.append(
                {
                    "модалност": modality,
                    "балансирана точност без нея": round(without.balanced_accuracy, 4),
                    "уникален принос": round(
                        full.balanced_accuracy - without.balanced_accuracy, 4
                    ),
                }
            )

        comparison = pd.DataFrame([r.to_row() for r in results])
        tables: dict[str, pd.DataFrame] = {"Варианти": comparison}
        if unique_rows:
            tables["Уникален принос на модалностите"] = pd.DataFrame(unique_rows)

        figures: dict[str, object] = {
            "Точност по вариант": viz.bar(
                comparison.sort_values("балансирана точност", ascending=False),
                x="вариант", y="балансирана точност",
                title=f"Разпознаване на „{options['target']}“ (случайно ниво {full.chance_level:.3f})",
            )
        }
        if unique_rows:
            unique = pd.DataFrame(unique_rows).set_index("модалност")["уникален принос"]
            figures["Уникален принос"] = viz.horizontal_bar(
                unique, title="Загуба в точността при премахване на модалността",
                x_label="Δ балансирана точност",
            )

        if full.importances is not None and not full.importances.empty:
            top = full.importances.head(20)
            tables["Най-информативни признаци"] = (
                top.rename("спад в точността").reset_index().rename(columns={"index": "признак"})
            )
            figures["Най-информативни признаци"] = viz.horizontal_bar(
                top, title="Пермутационна важност", x_label="спад в балансираната точност"
            )

        unimodal = [r for r in results if r.label.startswith("само ")]
        best = max(unimodal, key=lambda r: r.balanced_accuracy) if unimodal else None
        gain = full.balanced_accuracy - best.balanced_accuracy if best else float("nan")

        notes = list(data.notes)
        notes.append(
            "Балансираната точност се сравнява със случайното ниво 1/брой класове; "
            "обикновената точност тук би била подвеждаща заради неравните класове."
        )
        if skipped:
            notes.append(
                "Модалности без нито една стойност в тази подизвадка: "
                + ", ".join(skipped)
                + ". Признаците от изображения съществуват само за YouTube."
            )
        if options["target"] == "медия" and options["platform"] == "всички":
            notes.append(
                "При „медия“ без ограничение до платформа част от точността идва от "
                "това, че медиите присъстват на различни платформи. Ограничи до една."
            )
        if best and gain < 0.01:
            # Три различни случая се криеха под едно изречение. „Под 0.01“ е
            # вярно и когато добавената стойност е −0.03 и интервалите НЕ се
            # припокриват — а това не е „припокриваща се информация“, а
            # влошаване: добавянето на слабата модалност отнема от точността.
            разделени = best.accuracy_ci.ci_low > full.accuracy_ci.ci_high
            if gain < 0 and разделени:
                notes.append(
                    f"⚠ Пълният модел е **по-лош** от най-добрата единична "
                    f"модалност: {full.balanced_accuracy:.4f} "
                    f"[{full.accuracy_ci.ci_low:.3f}; {full.accuracy_ci.ci_high:.3f}] "
                    f"срещу {best.balanced_accuracy:.4f} "
                    f"[{best.accuracy_ci.ci_low:.3f}; {best.accuracy_ci.ci_high:.3f}] "
                    f"при „{best.label[5:]}“, и интервалите не се припокриват. "
                    "Добавената стойност на мултимодалността не е нула, а "
                    "отрицателна: слабите признаци разреждат силните при един и "
                    "същ модел и настройки. Това е твърдение за тази задача и "
                    "този класификатор, не за модалностите изобщо."
                )
            elif gain < 0:
                notes.append(
                    f"Пълният модел е под най-добрата единична модалност "
                    f"({gain:+.4f}), но интервалите се припокриват — разликата "
                    "не е установена."
                )
            else:
                notes.append(
                    "Добавената стойност на мултимодалността е под 0.01 — модалностите "
                    "носят до голяма степен припокриваща се информация в тази задача."
                )

        return self._result(
            variant=options["platform"] if options["platform"] != "всички" else "",
            summary=(
                f"„{options['target']}“ се разпознава с балансирана точност "
                f"{full.balanced_accuracy:.3f} "
                f"[{full.accuracy_ci.ci_low:.3f}; {full.accuracy_ci.ci_high:.3f}] "
                f"при случайно ниво {full.chance_level:.3f} "
                f"({full.lift:.1f}× над случайното)."
                + (
                    f" Най-добра единична модалност: „{best.label[5:]}“ "
                    f"({best.balanced_accuracy:.3f}); добавена стойност "
                    f"{gain:+.3f}."
                    if best
                    else ""
                )
            ),
            metrics={
                "балансирана точност": full.balanced_accuracy,
                "случайно ниво": full.chance_level,
                "пъти над случайното": full.lift,
                "добавена стойност на мултимодалността": gain,
                "класове": float(full.n_classes),
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )
