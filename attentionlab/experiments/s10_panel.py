"""S10 — Панелна регресия на предлагането: тренд с фиксирани ефекти.

Изследователски въпрос: когато една медия променя езика си във времето, каква е
оценката на тази промяна, след като се контролира за това коя медия е тя?

S2 оценява тренда върху обединени месечни средни, а S9 показа, че тази обща
крива смесва две неща — поведение и състав. Разлагането там е описателно.
Тук същият въпрос се задава като оценка: панел от оператори, наблюдавани месец
по месец, и тренд, оценен **вътре** в операторите.

    yᵢₜ = αᵢ + β·t + εᵢₜ

`αᵢ` е фиксираният ефект на оператора — той поглъща всичко постоянно за него:
размер, редакционна идентичност, аудитория. Тогава `β` описва как се променя
типичната медия, а не как се променя съставът на корпуса. Разликата между
обединената и вътрешната оценка **е** съставовият ефект от S9, но получен като
коефициент, а не като разлагане.

Стандартните грешки са клъстерирани по оператор: месечните наблюдения на една
медия са автокорелирани и обикновените грешки биха ги броили за независими.

Защо не и фиксиран ефект по месец: с месечни индикатори линейният тренд не е
идентифицируем — те поглъщат цялото времево изменение. Общите за всички медии
сътресения се проверяват отделно, чрез спецификация само с месечни ефекти.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import viz
from ..pipeline import AnalysisData, construct_scores
from ..stats import adjust_p_values
from .base import Experiment, ExperimentResult, Param


class SupplyPanelExperiment(Experiment):
    id = "S10"
    title = "Панелна регресия на предлагането (фиксирани ефекти)"
    question = (
        "Каква е оценката на промяната в езика на една медия, след като се "
        "контролира за това коя медия е тя?"
    )
    modalities = ("текст",)
    construct = "иконометрична оценка на тренда"
    platform_scope = "една платформа"

    params = (
        Param(
            "platform",
            "Платформа",
            "select",
            default="web",
            options=["web", "facebook", "youtube"],
            help="Уеб дава най-дългия панел: 14 оператора × 60 месеца.",
        ),
        Param(
            "min_items",
            "Минимум публикации в клетка",
            "int",
            default=100,
            minimum=20,
            maximum=1000,
            step=20,
            help="Клетка с малко публикации носи шум вместо месечно средно.",
        ),
        Param(
            "min_months",
            "Минимум месеци на оператор",
            "int",
            default=24,
            minimum=6,
            maximum=60,
            step=6,
            help="Оператор с къса история не допринася за оценка на тренд.",
        ),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        options = self.resolve_params(params)
        frame = data.frame

        mask = frame["platform"] == options["platform"]
        if mask.sum() < 1000:
            return self._insufficient(
                f"платформа „{options['platform']}“ има само {int(mask.sum())} записа"
            )

        scores = construct_scores(data).loc[mask]
        subset = frame.loc[mask]
        constructs = [c for c in scores.columns if scores[c].notna().any()]
        if not constructs:
            return self._insufficient("нито един конструкт няма стойности тук")

        month = (
            pd.to_datetime(subset["published_at"], utc=True)
            .dt.tz_convert(self.config.project.timezone)
            .dt.strftime("%Y-%m")
        )

        work = scores[constructs].copy()
        work["оператор"] = subset["outlet_name"].astype(str).to_numpy()
        work["месец"] = month.to_numpy()

        sizes = work.groupby(["оператор", "месец"]).size()
        keep_cells = sizes[sizes >= options["min_items"]].index
        panel = (
            work.groupby(["оператор", "месец"])[constructs]
            .mean()
            .loc[keep_cells]
            .reset_index()
        )
        panel["n"] = sizes.loc[keep_cells].to_numpy()

        months_per_outlet = panel.groupby("оператор")["месец"].nunique()
        keep_outlets = months_per_outlet[months_per_outlet >= options["min_months"]].index
        panel = panel[panel["оператор"].isin(keep_outlets)]

        if panel["оператор"].nunique() < 3:
            return self._insufficient(
                f"само {panel['оператор'].nunique()} оператора с достатъчно история"
            )

        # Времето като брой месеци от началото — коефициентът излиза на година.
        order = {m: i for i, m in enumerate(sorted(panel["месец"].unique()))}
        panel["t"] = panel["месец"].map(order).astype(float)

        rows: list[dict[str, object]] = []
        for construct in constructs:
            block = panel.dropna(subset=[construct])
            if block["оператор"].nunique() < 3 or len(block) < 30:
                continue

            # Претеглянето по брой публикации е същественото. Без него всяка
            # клетка тежи еднакво и обединената оценка вече е „вътрешна“ по дух —
            # съставовият ефект просто не се появява. S9 сравнява криви,
            # претеглени по обем, затова еквивалентът тук е WLS с тегло n.
            weights = block["n"].to_numpy(dtype=float)
            pooled = _ols(block[construct], block[["t"]], block["оператор"], weights=weights)
            within = _ols(
                _demean(block[construct], block["оператор"]),
                _demean(block[["t"]], block["оператор"]),
                block["оператор"],
                absorbed=block["оператор"].nunique(),
                weights=weights,
            )

            rows.append(
                {
                    "конструкт": construct,
                    "обединен β (SD/год)": round(pooled["beta"] * 12, 4),
                    "p (обединен)": pooled["p"],
                    "вътрешен β (SD/год)": round(within["beta"] * 12, 4),
                    "ст. грешка": round(within["se"] * 12, 4),
                    "p (вътрешен)": within["p"],
                    "съставов остатък": round((pooled["beta"] - within["beta"]) * 12, 4),
                    "обръща знака": bool(
                        np.sign(pooled["beta"]) != np.sign(within["beta"])
                        and abs(within["beta"]) > 1e-9
                    ),
                }
            )

        if not rows:
            return self._insufficient("нито един конструкт не даде оценима регресия")

        estimates = pd.DataFrame(rows)
        estimates["p (коригирано)"] = adjust_p_values(
            estimates["p (вътрешен)"], self.config.stats.multiple_testing
        )
        estimates["значимо"] = estimates["p (коригирано)"] < self.config.stats.alpha

        outlets = int(panel["оператор"].nunique())
        months = int(panel["месец"].nunique())

        structure = pd.DataFrame(
            [
                {"показател": "оператори", "стойност": outlets},
                {"показател": "месеци", "стойност": months},
                {"показател": "клетки в панела", "стойност": len(panel)},
                {"показател": "пълнота", "стойност": round(len(panel) / (outlets * months), 3)},
                {"показател": "публикации в основата", "стойност": int(panel["n"].sum())},
            ]
        )

        tables = {
            "Оценки с фиксирани ефекти": estimates.round(4),
            "Структура на панела": structure,
            "Панелът по клетки": panel.round(4),
        }

        figures = {
            "Обединена срещу вътрешна оценка": viz.bar(
                estimates.melt(
                    id_vars="конструкт",
                    value_vars=["обединен β (SD/год)", "вътрешен β (SD/год)"],
                    var_name="оценка",
                    value_name="SD/година",
                ),
                "конструкт",
                "SD/година",
                title="Тренд преди и след контрол за оператора",
            )
        }

        flipped = estimates[estimates["обръща знака"]]
        significant = estimates[estimates["значимо"]]

        notes = list(data.notes)
        notes.append(
            f"Панел от {outlets} оператора × {months} месеца, "
            f"{len(panel)} клетки (пълнота {len(panel) / (outlets * months):.0%}). "
            "Клетки с под "
            f"{options['min_items']} публикации са изключени — месечното им средно е шум."
        )
        notes.append(
            "Фиксираният ефект по оператор поглъща всичко постоянно за него: размер, "
            "редакционна идентичност, аудитория. Затова вътрешната оценка описва как "
            "се променя типичната медия, а обединената — как се променя корпусът."
        )
        notes.append(
            "Стандартните грешки са клъстерирани по оператор. При малък брой "
            f"клъстери ({outlets}) клъстерираната инференция е известна със занижени "
            "грешки; интервалите тук са ориентировъчни, а не точни."
        )
        notes.append(
            "⚠ Това НЕ е стратегия за идентификация. Фиксираните ефекти контролират "
            "за постоянните разлики между операторите, но не създават екзогенна "
            "вариация: изборът на език и изборът на тема се правят заедно. "
            "Твърденията остават за условни асоциации."
        )
        # Броят се изчислява тук, а не се преписва наръчно в пътната карта:
        # усилване и обръщане на знака са взаимно изключващи се. Обръщането
        # изисква съставът да надделее над поведението, тоест |обединен| да
        # се свие, а не да нарасне. Формулировка, която брои един конструкт и
        # в двете групи, е противоречива по построение.
        same_direction = np.sign(estimates["съставов остатък"]) == np.sign(
            estimates["вътрешен β (SD/год)"]
        )
        amplified = estimates[same_direction & (estimates["вътрешен β (SD/год)"].abs() > 1e-9)]
        notes.append(
            f"При {len(amplified)} от {len(estimates)} конструкта съставовият остатък "
            "сочи в същата посока като поведението и обединената оценка излиза "
            "по-голяма по абсолютна стойност; при останалите съставът противодейства "
            "на поведението и свива или обръща оценката. "
            "Едно и също нещо не може да попадне в двете групи."
        )

        if not flipped.empty:
            notes.append(
                "Контролът за оператора обръща знака при: "
                + ", ".join(flipped["конструкт"])
                + " — там обединената оценка описва разместване на дяловете, не поведение."
            )

        if not flipped.empty:
            summary = (
                f"Панел {outlets}×{months}: при {len(flipped)} от {len(estimates)} "
                "конструкта контролът за оператора обръща знака на тренда "
                f"({', '.join(flipped['конструкт'])})."
            )
        elif not significant.empty:
            top = significant.reindex(
                significant["вътрешен β (SD/год)"].abs().sort_values(ascending=False).index
            ).iloc[0]
            summary = (
                f"Панел {outlets}×{months}: най-силна вътрешна промяна — "
                f"{top['конструкт']} ({top['вътрешен β (SD/год)']:+.4f} SD/година)."
            )
        else:
            summary = (
                f"Панел {outlets}×{months}: нито един конструкт не показва значима "
                "промяна вътре в операторите."
            )

        return self._result(
            summary=summary,
            metrics={
                "оператори": float(outlets),
                "месеци": float(months),
                "клетки": float(len(panel)),
                "конструкти с обърнат знак": float(len(flipped)),
                "значими вътрешни трендове": float(len(significant)),
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )


def _demean(values, groups: pd.Series):
    """Изважда средното на групата — така фиксираният ефект се поглъща."""
    if isinstance(values, pd.Series):
        return values - values.groupby(groups.to_numpy()).transform("mean")
    return values.apply(lambda column: column - column.groupby(groups.to_numpy()).transform("mean"))


def _ols(
    y: pd.Series,
    x: pd.DataFrame,
    clusters: pd.Series,
    *,
    absorbed: int = 0,
    weights: np.ndarray | None = None,
) -> dict:
    """Претеглен OLS с клъстерирани грешки; `absorbed` коригира степените на свобода.

    Теглата са броят публикации в клетката. Клетка с 20 000 публикации носи
    повече информация от клетка с 200 и не бива да тежи колкото нея — освен
    това само така оценката е съпоставима с претеглените криви в S9.
    """
    import statsmodels.api as sm

    design = sm.add_constant(x.to_numpy(dtype=float), has_constant="add")
    values = y.to_numpy(dtype=float)
    model = (
        sm.WLS(values, design, weights=weights)
        if weights is not None
        else sm.OLS(values, design)
    )
    fit = model.fit(cov_type="cluster", cov_kwds={"groups": clusters.to_numpy()})

    # Погълнатите ефекти изразходват степени на свобода, които statsmodels не вижда.
    correction = 1.0
    if absorbed:
        n, k = len(y), design.shape[1]
        correction = float(np.sqrt((n - k) / max(n - k - absorbed + 1, 1)))

    return {
        "beta": float(fit.params[1]),
        "se": float(fit.bse[1] * correction),
        "p": float(fit.pvalues[1]),
    }
