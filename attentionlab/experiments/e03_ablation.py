"""E3 — Аблация: приносът на всяка модалност и на всеки конструкт.

Изследователски въпрос: мултимодалността носи ли добавена стойност спрямо
най-добрата едномодална постановка, и кой когнитивен конструкт носи приноса?

Това е централният експеримент за тезата „мултимодални подходи“ — без него
твърдението остава недоказано.
"""

from __future__ import annotations

import pandas as pd

from .. import viz
from ..modeling import FitResult, fit_and_evaluate
from ..pipeline import FEATURE_GROUPS, MODALITY_GROUPS, AnalysisData
from .base import Experiment, ExperimentResult, Param


class AblationExperiment(Experiment):
    id = "E2"
    title = "Аблация по модалности и конструкти"
    question = (
        "Каква е добавената стойност на всяка модалност спрямо едномодалните "
        "модели и кой конструкт носи най-много информация?"
    )
    modalities = ("текст", "изображение", "метаданни")
    construct = "—  (методологичен)"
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
                "„Всички“ обединява платформите, но тогава моделът може да ги "
                "различи по наличността на признаци. За чиста оценка на приноса "
                "на група, налична само на едната, пусни само нея."
            ),
        ),
        Param(
            "target",
            "Целева променлива",
            "select",
            default="y_age_adjusted",
            options=["y_age_adjusted", "y_relative", "y_log_engagement"],
        ),
        Param("model", "Модел", "select", default="gbdt", options=["gbdt", "ridge"]),
        Param(
            "mode",
            "Разрез на аблацията",
            "select",
            default="и двете",
            options=["и двете", "по модалности", "по конструкти"],
        ),
        Param(
            "leave_one_out",
            "Добави анализ „без една група“",
            "bool",
            default=True,
            help="Показва уникалния принос: колко губи пълният модел без тази група.",
        ),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        blocked = self._needs_engagement(data)
        if blocked:
            return blocked

        options = self.resolve_params(params)
        frame = data.frame

        # Обединеният модел върху две платформи има уязвимост: наличността на
        # признаци се различава по платформа — форматът е само за Facebook,
        # визуалните признаци и продължителността само за YouTube. Моделът може
        # да разпознае платформата по това кои признаци не са празни и после да
        # ползва разликите МЕЖДУ платформите, които са големи (обратна асиметрия
        # на негативността, обратен знак на `t_valence`). Тогава част от
        # приноса на групата е „това е Facebook“, а не „това е снимка“.
        #
        # Затова аблацията се пуска и по отделни платформи: там платформата е
        # константа и не може да се използва.
        if options["platform"] != "всички":
            frame = frame[frame["platform"] == options["platform"]]
        if len(frame) < 60:
            return self._insufficient(f"твърде малко наблюдения ({len(frame)})")

        target = frame[options["target"]]
        seed = self.config.project.random_seed
        stats = self.config.stats
        model = options["model"]

        def evaluate(columns: list[str], label: str) -> FitResult | None:
            present = [c for c in columns if c in data.feature_columns]
            if not present:
                return None
            return fit_and_evaluate(
                frame[present], target, frame, stats, label=label, model=model, seed=seed
            )

        full = fit_and_evaluate(
            frame[data.feature_columns], target, frame, stats,
            label="пълен (всички модалности)", model=model, seed=seed,
        )
        baseline = fit_and_evaluate(
            frame[data.feature_columns], target, frame, stats,
            label="базова линия (средно)", model="baseline", seed=seed,
        )

        results: list[FitResult] = [baseline]
        tables: dict[str, pd.DataFrame] = {}
        figures: dict[str, object] = {}
        notes = list(data.notes)

        groupings: dict[str, dict[str, list[str]]] = {}
        if options["mode"] in ("и двете", "по модалности"):
            groupings["модалност"] = MODALITY_GROUPS
        if options["mode"] in ("и двете", "по конструкти"):
            groupings["конструкт"] = FEATURE_GROUPS

        for grouping_name, groups in groupings.items():
            only_rows, without_rows = [], []
            покрития: dict[str, float] = {}

            for label, columns in groups.items():
                only = evaluate(columns, f"само {label}")
                if only is None:
                    notes.append(f"групата „{label}“ няма налични признаци — пропусната")
                    continue
                results.append(only)
                # Покритието отличава „модалността не помага“ от „модалността я
                # няма“. В обединеното пускане визуалните признаци съществуват
                # само за YouTube: R² = 0.026 изглежда като слаб принос на
                # образа, а е принос в YouTube, разреден през целия корпус.
                present = [c for c in columns if c in data.feature_columns]
                # Само върху редовете, които влизат в модела: целта е празна за
                # уеб, а той е шест седми от таблицата. Иначе покритието мери
                # дела на уеб, не наличността на модалността.
                в_модела = frame.loc[target.notna(), present] if present else None
                покритие = (
                    float(в_модела.notna().any(axis=1).mean()) if present else 0.0
                )
                # Хваща само липсата от вид „няма стойност“. Признаците за
                # формат са нули за целия YouTube, не празни, тъй че покритието
                # им излиза 100% — тяхната платформена специфика се вижда в
                # разреза по платформи, не тук.
                покрития[label] = покритие
                only_rows.append(
                    {
                        grouping_name: label,
                        "признаци": only.n_features,
                        "покритие": f"{покритие:.1%}",
                        "R² (само тази група)": round(only.r2, 4),
                        "95% ДИ": f"[{only.r2_ci.ci_low:.3f}; {only.r2_ci.ci_high:.3f}]",
                    }
                )

                if options["leave_one_out"]:
                    remaining = [c for c in data.feature_columns if c not in set(columns)]
                    without = evaluate(remaining, f"без {label}")
                    if without is not None:
                        without_rows.append(
                            {
                                grouping_name: label,
                                "R² (без тази група)": round(without.r2, 4),
                                "уникален принос ΔR²": round(full.r2 - without.r2, 4),
                            }
                        )

            непълни = [f"{име} ({дял:.0%})" for име, дял in покрития.items() if дял < 0.5]
            if непълни:
                notes.append(
                    "⚠ Групи, налични за под половината редове: "
                    + ", ".join(непълни)
                    + ". Техният R² е принос там, където признаците съществуват, "
                    "разреден през целия разрез — не свойство на модалността. "
                    "Сравнявай ги само вътре в платформата, в която са налични."
                )

            table = pd.DataFrame(only_rows)
            if without_rows:
                table = table.merge(pd.DataFrame(without_rows), on=grouping_name, how="outer")
            table["ΔR² спрямо пълния"] = (table["R² (само тази група)"] - full.r2).round(4)
            tables[f"Аблация по {grouping_name}"] = table

            if not table.empty:
                figures[f"Принос по {grouping_name}"] = viz.bar(
                    table.sort_values("R² (само тази група)", ascending=False),
                    x=grouping_name,
                    y="R² (само тази група)",
                    title=f"Обяснена вариация по {grouping_name}",
                )
                if "уникален принос ΔR²" in table.columns:
                    unique = table.set_index(grouping_name)["уникален принос ΔR²"].dropna()
                    if not unique.empty:
                        figures[f"Уникален принос по {grouping_name}"] = viz.horizontal_bar(
                            unique,
                            title="Загуба в R² при премахване на групата",
                            x_label="ΔR²",
                        )

        results.append(full)
        tables["Всички варианти"] = pd.DataFrame([r.to_row() for r in results])

        # Ключовият извод: печели ли мултимодалното над най-доброто едномодално.
        unimodal = [
            r for r in results if r.label.startswith("само ") and r.label[5:] in MODALITY_GROUPS
        ]
        best_unimodal = max(unimodal, key=lambda r: r.r2) if unimodal else None
        gain = full.r2 - best_unimodal.r2 if best_unimodal else float("nan")

        summary = f"Пълният мултимодален модел достига R² = {full.r2:.3f}."
        if best_unimodal:
            summary += (
                f" Най-добрата единична модалност е „{best_unimodal.label[5:]}“ "
                f"(R² = {best_unimodal.r2:.3f}); добавената стойност на мултимодалността "
                f"е ΔR² = {gain:+.3f}."
            )
            if gain < 0.01:
                notes.append(
                    "Добавената стойност на мултимодалността е под 0.01 — "
                    "или модалностите носят припокриваща се информация, или "
                    "покритието на не-текстовите признаци е твърде ниско."
                )

        return self._result(
            summary=summary,
            metrics={
                "R² (пълен)": full.r2,
                "R² (най-добра единична модалност)": best_unimodal.r2 if best_unimodal else float("nan"),
                "ΔR² мултимодалност": gain,
                "R² (базова линия)": baseline.r2,
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )
