"""S6 — Ритъм на публикуване и конкуренция за слот.

Изследователски въпрос: как медиите разпределят публикациите си във времето и
доколко се различават по концентрация и „накъсаност“ на потока?

Вниманието е ограничен ресурс с ясен денонощен ритъм. Затова кога и с каква
плътност се публикува е стратегическо решение, което може да се измери направо
от метаданните — без нужда от метрики за ангажираност.

Накъсаността се измерва с коефициента на Goh & Barabási: B = (σ−μ)/(σ+μ) върху
интервалите между публикациите. B = 0 означава случаен (поасонов) поток, B → 1
означава серии от публикации, разделени с дълги паузи.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import viz
from ..pipeline import AnalysisData
from ..stats import bootstrap_ci
from .base import Experiment, ExperimentResult, Param


class RhythmExperiment(Experiment):
    id = "S6"
    title = "Ритъм на публикуване и конкуренция за слот"
    question = (
        "Как медиите разпределят публикациите си във времето и доколко се "
        "различават по концентрация и накъсаност на потока?"
    )
    modalities = ("метаданни",)
    construct = "конкуренция за ограничен ресурс"
    platform_scope = "платформата е вътре"

    params = (
        Param(
            "platform",
            "Платформа",
            "select",
            default="всички",
            options=["всички", "web", "facebook", "youtube"],
        ),
        Param(
            "granularity",
            "Разрез",
            "select",
            default="час",
            options=["час", "ден от седмицата", "месец"],
        ),
        Param(
            "min_items",
            "Минимум записи на медия",
            "int",
            default=200,
            minimum=50,
            maximum=5000,
            step=50,
        ),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        options = self.resolve_params(params)
        frame = data.frame.dropna(subset=["published_at"]).copy()

        if options["platform"] != "всички":
            frame = frame[frame["platform"] == options["platform"]]
        if len(frame) < 200:
            return self._insufficient(f"твърде малко записи ({len(frame)})")

        timezone = self.config.project.timezone
        local = pd.to_datetime(frame["published_at"], utc=True).dt.tz_convert(timezone)

        match options["granularity"]:
            case "ден от седмицата":
                bucket, label = local.dt.day_name(), "ден"
            case "месец":
                bucket, label = local.dt.strftime("%Y-%m"), "месец"
            case _:
                bucket, label = local.dt.hour, "час"

        frame["_bucket"] = bucket.to_numpy()

        # --- 1. Профил на потока ---------------------------------------
        profile = (
            frame.groupby(["_bucket", "platform"])
            .size()
            .reset_index(name="публикации")
            .rename(columns={"_bucket": label})
        )

        share = (
            frame.groupby(["outlet_name", "_bucket"])
            .size()
            .groupby(level=0)
            .transform(lambda counts: counts / counts.sum())
            .rename("дял")
            .reset_index()
            .rename(columns={"_bucket": label, "outlet_name": "медия"})
        )

        # --- 2. Концентрация и накъсаност по медии ---------------------
        rows = []
        for (outlet, platform), group in frame.groupby(["outlet_name", "platform"]):
            if len(group) < options["min_items"]:
                continue
            hours = pd.to_datetime(group["published_at"], utc=True).dt.tz_convert(
                timezone
            ).dt.hour
            distribution = hours.value_counts(normalize=True).reindex(range(24), fill_value=0.0)

            ordered = group["published_at"].sort_values()
            gaps = ordered.diff().dt.total_seconds().dropna().to_numpy() / 60.0
            gaps = gaps[gaps > 0]

            rows.append(
                {
                    "медия": outlet,
                    "платформа": platform,
                    "записи": len(group),
                    "концентрация (HHI)": round(float((distribution**2).sum()), 4),
                    "нощен дял (0–6ч)": round(float(distribution.loc[0:5].sum()), 4),
                    "пиков час": int(distribution.idxmax()),
                    "медианна пауза (мин)": round(float(np.median(gaps)), 1) if gaps.size else np.nan,
                    "накъсаност B": round(_burstiness(gaps), 4),
                }
            )

        outlets = pd.DataFrame(rows).sort_values("накъсаност B", ascending=False)

        tables: dict[str, pd.DataFrame] = {
            f"Профил по {label}": profile,
            "Ритъм по медии": outlets,
        }

        figures: dict[str, object] = {
            f"Обем по {label}": viz.line(
                profile, label, "публикации", color="platform",
                title=f"Брой публикации по {label} ({timezone})",
            ),
            "Накъсаност на потока": viz.horizontal_bar(
                outlets.set_index(outlets["медия"] + " · " + outlets["платформа"])["накъсаност B"],
                title="Коефициент на накъсаност (0 = равномерен поток)",
                x_label="B",
            ),
        }
        if label == "час":
            matrix = (
                share.pivot(index="медия", columns=label, values="дял")
                .fillna(0.0)
                .round(4)
            )
            figures["Денонощен профил по медии"] = viz.heatmap(
                matrix, title="Дял на публикациите по час", zmid=None
            )

        # --- 3. Доверителен интервал за най-натоварения час ------------
        hourly = local.dt.hour
        peak_hour = int(hourly.value_counts().idxmax())
        peak_share = bootstrap_ci(
            (hourly == peak_hour).astype(float).to_numpy(),
            n_bootstrap=min(self.config.stats.n_bootstrap, 1000),
            seed=self.config.project.random_seed,
        )

        notes = list(data.notes)
        notes.append(
            "Накъсаността B = (σ−μ)/(σ+μ) върху паузите между публикациите; "
            "B = 0 е случаен поток, B → 1 са серии с дълги паузи между тях."
        )
        night = outlets["нощен дял (0–6ч)"].mean() if not outlets.empty else float("nan")
        if np.isfinite(night) and night < 0.02:
            notes.append(
                "Почти липсват нощни публикации — потокът вероятно се управлява "
                "от редакционен график, не от събитията."
            )

        return self._result(
            summary=(
                f"Пиков час {peak_hour}:00 с {peak_share.value:.1%} "
                f"[{peak_share.ci_low:.1%}; {peak_share.ci_high:.1%}] от публикациите. "
                + (
                    f"Най-накъсан поток: {outlets.iloc[0]['медия']} "
                    f"({outlets.iloc[0]['платформа']}, B = {outlets.iloc[0]['накъсаност B']:.2f})."
                    if not outlets.empty
                    else ""
                )
            ),
            metrics={
                "пиков час": float(peak_hour),
                "дял в пиковия час": peak_share.value,
                "медии в анализа": float(len(outlets)),
                "средна накъсаност": float(outlets["накъсаност B"].mean()) if not outlets.empty else float("nan"),
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )


def _burstiness(gaps: np.ndarray) -> float:
    """Коефициент на Goh & Barabási върху интервалите между публикациите."""
    if gaps.size < 10:
        return float("nan")
    mean, deviation = float(np.mean(gaps)), float(np.std(gaps))
    if mean + deviation == 0:
        return float("nan")
    return (deviation - mean) / (deviation + mean)
