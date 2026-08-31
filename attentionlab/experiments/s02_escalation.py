"""S2 — Ескалация на стратегиите за внимание във времето.

Изследователски въпрос: засилват ли се във времето сигналите за привличане на
внимание — става ли езикът по-негативен, по-„примамващ“, по-натоварен?

Това е ядрото на тезата за икономиката на вниманието от страна на предлагането:
ако вниманието е ограничен ресурс, конкуренцията за него би трябвало да води до
ескалация на средствата. Уеб корпусът покрива пет години, което позволява да се
провери дали ескалация изобщо има.

Трендът се оценява с OLS върху месечните средни, но със стандартни грешки по
Newey–West: месечните серии са автокорелирани и обикновените грешки биха
обявили за значим почти всеки наклон.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import viz
from ..pipeline import AnalysisData, construct_scores
from ..stats import adjust_p_values
from .base import Experiment, ExperimentResult, Param


class EscalationExperiment(Experiment):
    id = "S2"
    title = "Ескалация на стратегиите за внимание във времето"
    question = (
        "Засилват ли се във времето сигналите за привличане на внимание "
        "и еднакво ли се променят различните медии?"
    )
    modalities = ("текст", "изображение")
    construct = "конкуренция за ограничен ресурс"
    platform_scope = "една платформа"

    params = (
        Param(
            "platform",
            "Платформа",
            "select",
            default="web",
            options=["web", "facebook", "youtube", "всички"],
            help="Уеб покрива 5 години, Facebook 3, YouTube 2 — трендовете не са сравними.",
        ),
        Param(
            "min_months",
            "Минимум месеци на медия",
            "int",
            default=18,
            minimum=6,
            maximum=60,
            step=6,
            help="Медии с по-къса история се изключват от оценката на тренда.",
        ),
        Param(
            "by_outlet",
            "Тренд поотделно за всяка медия",
            "bool",
            default=True,
        ),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        options = self.resolve_params(params)
        frame = data.frame

        if options["platform"] != "всички":
            mask = frame["platform"] == options["platform"]
            if mask.sum() < 500:
                return self._insufficient(
                    f"платформа „{options['platform']}“ има само {int(mask.sum())} записа"
                )
            scores = construct_scores(data).loc[mask]
            frame = frame.loc[mask]
        else:
            scores = construct_scores(data)

        if scores.empty:
            return self._insufficient("не може да се сглоби нито един конструктен индекс")

        month = pd.to_datetime(frame["published_at"], utc=True).dt.tz_convert(
            self.config.project.timezone
        ).dt.to_period("M")

        work = scores.copy()
        work["месец"] = month.astype(str)
        work["медия"] = frame["outlet_name"].to_numpy()

        # Конструкт без нито една стойност в тази подизвадка се изключва —
        # визуалните признаци например съществуват само за YouTube.
        constructs = [c for c in scores.columns if scores[c].notna().any()]
        missing_constructs = [c for c in scores.columns if c not in constructs]
        if not constructs:
            return self._insufficient("нито един конструкт няма стойности в тази подизвадка")

        # --- 1. Обобщен тренд (всички медии заедно) --------------------
        monthly = work.groupby("месец")[constructs].mean().sort_index()
        counts = work.groupby("месец").size()
        # Месеците в края на периода често са непълни — изключваме ги.
        monthly = monthly.loc[counts >= counts.median() * 0.3]

        if len(monthly) < 12:
            return self._insufficient(
                f"само {len(monthly)} месеца с данни — трендът не е оценим"
            )

        overall_rows = []
        for construct in constructs:
            trend = _trend(monthly.index.to_numpy(), monthly[construct].to_numpy())
            overall_rows.append({"конструкт": construct, **trend})

        overall = pd.DataFrame(overall_rows)
        overall["p (коригирано)"] = adjust_p_values(
            overall["p"], self.config.stats.multiple_testing
        )
        overall["значимо"] = overall["p (коригирано)"] < self.config.stats.alpha

        tables: dict[str, pd.DataFrame] = {
            "Обобщен тренд по конструкти": overall.round(4),
            "Месечни средни": monthly.round(4).reset_index(),
        }

        figures: dict[str, object] = {}
        long = monthly.reset_index().melt(
            id_vars="месец", var_name="конструкт", value_name="z-стойност"
        )
        figures["Месечна динамика"] = viz.line(
            long, "месец", "z-стойност", color="конструкт",
            title=f"Средни стандартизирани стойности по месеци ({options['platform']})",
        )
        figures["Наклони"] = viz.horizontal_bar(
            overall.set_index("конструкт")["промяна за година (SD)"],
            title="Промяна за година в стандартни отклонения",
            x_label="SD/година",
        )

        notes = list(data.notes)
        if missing_constructs:
            notes.append(
                "Изключени конструкти без данни в тази подизвадка: "
                + ", ".join(missing_constructs)
            )

        # --- 2. Тренд по медии ------------------------------------------
        if options["by_outlet"]:
            per_outlet_rows = []
            for (outlet, construct), series in _outlet_series(work, constructs):
                if len(series) < options["min_months"]:
                    continue
                trend = _trend(series.index.to_numpy(), series.to_numpy())
                per_outlet_rows.append(
                    {"медия": outlet, "конструкт": construct, **trend}
                )

            if per_outlet_rows:
                per_outlet = pd.DataFrame(per_outlet_rows)
                per_outlet["p (коригирано)"] = adjust_p_values(
                    per_outlet["p"], self.config.stats.multiple_testing
                )
                per_outlet["значимо"] = (
                    per_outlet["p (коригирано)"] < self.config.stats.alpha
                )
                tables["Тренд по медии"] = per_outlet.round(4)

                matrix = per_outlet.pivot(
                    index="медия", columns="конструкт", values="промяна за година (SD)"
                ).round(3)
                figures["Ескалация по медии"] = viz.heatmap(
                    matrix, title="Промяна за година (SD) по медия и конструкт"
                )

                share = float(
                    per_outlet.loc[per_outlet["значимо"], "промяна за година (SD)"].gt(0).mean()
                ) if per_outlet["значимо"].any() else float("nan")
                if np.isfinite(share):
                    notes.append(
                        f"Сред значимите трендове {share:.0%} са възходящи — "
                        "ако делът е близо до 50%, това е разнопосочна промяна, не ескалация."
                    )

        rising = overall[(overall["значимо"]) & (overall["промяна за година (SD)"] > 0)]
        falling = overall[(overall["значимо"]) & (overall["промяна за година (SD)"] < 0)]

        summary_parts = []
        if not rising.empty:
            top = rising.nlargest(1, "промяна за година (SD)").iloc[0]
            summary_parts.append(
                f"най-силна ескалация: {top['конструкт']} "
                f"({top['промяна за година (SD)']:+.3f} SD/година)"
            )
        if not falling.empty:
            bottom = falling.nsmallest(1, "промяна за година (SD)").iloc[0]
            summary_parts.append(
                f"най-силен спад: {bottom['конструкт']} "
                f"({bottom['промяна за година (SD)']:+.3f} SD/година)"
            )
        if not summary_parts:
            summary_parts.append("нито един конструкт не показва значим тренд")

        return self._result(
            summary=(
                f"Върху {len(monthly)} месеца и {len(constructs)} конструкта: "
                + "; ".join(summary_parts)
                + "."
            ),
            metrics={
                "месеци": float(len(monthly)),
                "значими възходящи": float(len(rising)),
                "значими низходящи": float(len(falling)),
                "проверени конструкти": float(len(constructs)),
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )


def _outlet_series(work: pd.DataFrame, constructs: list[str]):
    """Месечна серия за всяка двойка (медия, конструкт)."""
    for outlet, group in work.groupby("медия", sort=True):
        monthly = group.groupby("месец")[constructs].mean().sort_index()
        for construct in constructs:
            series = monthly[construct].dropna()
            if not series.empty:
                yield (outlet, construct), series


def _trend(months: np.ndarray, values: np.ndarray) -> dict[str, float]:
    """OLS наклон с Newey–West стандартни грешки върху месечна серия."""
    import statsmodels.api as sm

    mask = np.isfinite(values)
    values = values[mask]
    if values.size < 6:
        return {
            "месеци": float(values.size),
            "промяна за година (SD)": float("nan"),
            "t": float("nan"),
            "p": float("nan"),
            "R²": float("nan"),
        }

    time = np.arange(values.size, dtype=float)
    design = sm.add_constant(time)
    # 12 лага покриват годишната сезонност — тя е основният източник на
    # автокорелация в месечните новинарски серии.
    fit = sm.OLS(values, design).fit(cov_type="HAC", cov_kwds={"maxlags": 12})

    return {
        "месеци": float(values.size),
        "промяна за година (SD)": float(fit.params[1] * 12.0),
        "t": float(fit.tvalues[1]),
        "p": float(fit.pvalues[1]),
        "R²": float(fit.rsquared),
    }
