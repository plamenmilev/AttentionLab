"""E4 — Когнитивно натоварване и задържане на вниманието.

Изследователски въпрос: как четимостта и лексикалната сложност на заглавието
се отнасят към ангажираността, и линейна ли е тази връзка?

Хипотезата от литературата е за обърнато U: твърде простото не задържа
внимание, твърде сложното изисква усилие, което читателят не инвестира. Затова
експериментът явно сравнява линейна срещу квадратична спецификация, вместо да
докладва само корелация.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import viz
from ..features.text import TEXT_FEATURE_GROUPS
from ..pipeline import AnalysisData
from ..stats import adjust_p_values, correlation
from .base import Experiment, ExperimentResult, Param

LOAD_FEATURES = TEXT_FEATURE_GROUPS["load"]

#: Мерките за трудност (З-9): числа/дати/единици, собствени имена, редки леми.
#: Съставният индекс „трудност“ е средното на стандартизираните три — стандартизацията
#: е върху таблицата на пускането, както при конструктите в `pipeline`.
DIFFICULTY_FEATURES = TEXT_FEATURE_GROUPS.get("difficulty", [])
СЪСТАВЕН_ИНДЕКС = "трудност (съставен)"


class CognitiveLoadExperiment(Experiment):
    id = "E3"
    title = "Когнитивно натоварване и задържане на вниманието"
    question = (
        "Съществува ли немонотонна (обърнато U) връзка между когнитивното "
        "натоварване на текста и получената ангажираност?"
    )
    modalities = ("текст",)
    construct = "когнитивно натоварване"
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
            "index",
            "Индекс на натоварването",
            "select",
            default="t_lix",
            options=LOAD_FEATURES,
            help="LIX е езиково-агностичен и работи за de/en/bg.",
        ),
        Param(
            "target",
            "Целева променлива",
            "select",
            default="y_age_adjusted",
            options=["y_age_adjusted", "y_relative", "y_log_engagement"],
        ),
        Param(
            "control_outlet",
            "Контролирай за източник",
            "bool",
            default=True,
            help="Премахва разликите между медиите, за да не се бърка стил с обхват.",
        ),
        Param("bins", "Брой квантили за графиката", "int", default=10, minimum=4, maximum=20),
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
        index_column = options["index"]
        target_column = options["target"]

        if index_column not in frame.columns:
            return self._insufficient(f"липсва признак `{index_column}`")

        work = frame[[index_column, target_column, "outlet_name", "platform"]].dropna()
        if len(work) < 60:
            return self._insufficient(f"твърде малко наблюдения ({len(work)})")

        x = work[index_column].to_numpy(dtype=float)
        y = work[target_column].to_numpy(dtype=float)

        if options["control_outlet"]:
            # Изваждаме средното на източника — остава вътрешноизточникова вариация.
            y = y - work.groupby("outlet_name")[target_column].transform("mean").to_numpy()
            x = x - work.groupby("outlet_name")[index_column].transform("mean").to_numpy()

        linear, quadratic, comparison = _fit_specifications(x, y)

        # Корелации на всички признаци за натоварване — с корекция за множественост.
        rows = []
        for feature in LOAD_FEATURES + DIFFICULTY_FEATURES:
            if feature not in frame.columns or frame[feature].nunique(dropna=True) <= 1:
                continue
            result = correlation(
                frame[feature], frame[target_column], seed=self.config.project.random_seed
            )
            rows.append(
                {
                    "признак": feature,
                    "n": result.n,
                    "Spearman ρ": round(result.effect_size, 4),
                    "95% ДИ": f"[{result.ci[0]:.3f}; {result.ci[1]:.3f}]" if result.ci else "—",
                    "p": result.p_value,
                }
            )
        correlations = pd.DataFrame(rows)
        if not correlations.empty:
            correlations["p (коригирано)"] = adjust_p_values(
                correlations["p"], self.config.stats.multiple_testing
            )
            correlations["значимо"] = (
                correlations["p (коригирано)"] < self.config.stats.alpha
            )

        # --- Обърнато-U по индекс (З-9) ---------------------------------------
        # Хипотезата е отхвърлена при LIX върху заглавие — дължинен индекс, който
        # не улавя понятийната трудност. Тук същата спецификация се повтаря за
        # всеки индекс, включително трите мерки за трудност и съставния им, и
        # старият остава в таблицата: сравнение, не замяна.
        по_индекс = _по_индекс(frame, target_column, bool(options["control_outlet"]), self.config.stats.alpha)

        трудност_бележка = ""
        if not по_индекс.empty and СЪСТАВЕН_ИНДЕКС in set(по_индекс["индекс"]):
            ред_тр = по_индекс.set_index("индекс").loc[СЪСТАВЕН_ИНДЕКС]
            ред_lix = по_индекс.set_index("индекс").loc["t_lix"] if "t_lix" in set(по_индекс["индекс"]) else None
            трудност_бележка = (
                "Обърнато-U по индекс (З-9): при съставния индекс за трудност (числа, собствени "
                f"имена, редки леми) квадратичният член е β₂ = {ред_тр['β₂']:+.5f} (p = {ред_тр['p (β₂)']:.3g}), "
                f"ΔR² = {ред_тр['ΔR² (квадратичен − линеен)']:.5f}, връх {'вътре' if ред_тр['връх в обхвата'] else 'извън'} обхвата; "
                + (f"при LIX — β₂ = {ред_lix['β₂']:+.5f}, ΔR² = {ред_lix['ΔR² (квадратичен − линеен)']:.5f}. " if ред_lix is not None else "")
                + "Отпадането на обърнатото U при дължинния индекс "
                + ("се повтаря и при мерките за трудност." if not bool(ред_тр["обърнато-U (съдържателно)"]) else
                   "НЕ се повтаря при трудността — явлението е скрито от избора на мярка.")
            )

        tables = {
            "Спецификации на връзката": comparison,
            "Обърнато-U по индекс": по_индекс,
            "Корелации на признаците за натоварване": correlations,
        }

        plot_frame = pd.DataFrame({index_column: x, target_column: y})
        figures = {
            "Форма на връзката": viz.binned_means(
                plot_frame, index_column, target_column,
                bins=int(options["bins"]),
                title=f"{target_column} по квантили на {index_column}",
            ),
            "Разсейване": viz.scatter_with_trend(
                plot_frame, index_column, target_column,
                title="Разсейване с LOWESS тренд",
            ),
        }

        # Знак, значимост и връх вътре в обхвата не стигат: при половин милион
        # наблюдения квадратичен член от 3×10⁻⁶ излиза значим и обръща извода,
        # докато обяснява 0.002% допълнителна вариация. Затова се иска и
        # минимален размер — иначе експериментът нарушава правилото, което
        # самата пътна карта поставя: значимостта не е размер.
        MIN_DELTA_R2 = 0.001

        значим = (
            quadratic["beta2"] < 0
            and quadratic["p2"] < self.config.stats.alpha
            and _peak_inside_range(quadratic, x)
        )
        съдържателен = (quadratic["r2"] - linear["r2"]) >= MIN_DELTA_R2
        is_inverted_u = значим and съдържателен

        if is_inverted_u:
            verdict = "Данните подкрепят обърнато-U връзка"
        elif значим:
            verdict = (
                "Обърнато-U се открива формално, но с пренебрежим размер "
                f"(ΔR² = {quadratic['r2'] - linear['r2']:.5f} под прага "
                f"{MIN_DELTA_R2}) — не се тълкува като находка"
            )
        else:
            verdict = "Данните не подкрепят обърнато-U връзка"

        notes = list(data.notes)
        if options["control_outlet"]:
            notes.append("Стойностите са центрирани по източник — интерпретацията е вътрешно-медийна.")
        if not is_inverted_u and quadratic["p2"] >= self.config.stats.alpha:
            notes.append(
                "Квадратичният член не е значим — линейната спецификация е достатъчна."
            )
        if значим and not съдържателен:
            notes.append(
                f"⚠ Квадратичният член е значим (p = {quadratic['p2']:.4f}) при n = {len(x):,}, "
                f"но добавя {quadratic['r2'] - linear['r2']:.5f} към R². Значимост при "
                "стотици хиляди наблюдения не е доказателство за форма на връзката."
            )

        if трудност_бележка:
            notes.append(трудност_бележка)

        return self._result(
            summary=(
                f"{verdict}: R²(линеен) = {linear['r2']:.4f}, "
                f"R²(квадратичен) = {quadratic['r2']:.4f}, "
                f"ΔR² = {quadratic['r2'] - linear['r2']:+.4f} "
                f"(β₂ = {quadratic['beta2']:+.4f}, p = {quadratic['p2']:.4f})."
            ),
            metrics={
                "R² линеен": linear["r2"],
                "R² квадратичен": quadratic["r2"],
                "ΔR²": quadratic["r2"] - linear["r2"],
                "β₂ (квадратичен член)": quadratic["beta2"],
                "p (β₂)": quadratic["p2"],
                "n": float(len(work)),
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )


def _по_индекс(frame: pd.DataFrame, target_column: str, control_outlet: bool, alpha: float) -> pd.DataFrame:
    """Линейна и квадратична спецификация за всеки индекс на натоварване/трудност."""
    индекси = [c for c in LOAD_FEATURES + DIFFICULTY_FEATURES if c in frame.columns]
    работна = frame[индекси + [target_column, "outlet_name"]].dropna(subset=[target_column]).copy()
    налични_тр = [c for c in DIFFICULTY_FEATURES if c in работна.columns]
    if налични_тр:
        блок = работна[налични_тр]
        работна[СЪСТАВЕН_ИНДЕКС] = ((блок - блок.mean()) / блок.std().replace(0, np.nan)).mean(axis=1)
        индекси = индекси + [СЪСТАВЕН_ИНДЕКС]
    редове = []
    for индекс in индекси:
        част = работна[[индекс, target_column, "outlet_name"]].dropna()
        if len(част) < 60 or част[индекс].nunique() <= 2:
            continue
        x = част[индекс].to_numpy(dtype=float)
        y = част[target_column].to_numpy(dtype=float)
        if control_outlet:
            y = y - част.groupby("outlet_name")[target_column].transform("mean").to_numpy()
            x = x - част.groupby("outlet_name")[индекс].transform("mean").to_numpy()
        linear, quadratic, _ = _fit_specifications(x, y)
        делта = quadratic["r2"] - linear["r2"]
        значим = quadratic["beta2"] < 0 and quadratic["p2"] < alpha and _peak_inside_range(quadratic, x)
        редове.append({
            "индекс": индекс,
            "група": "трудност" if индекс in DIFFICULTY_FEATURES or индекс == СЪСТАВЕН_ИНДЕКС else "натоварване (дължина)",
            "n": len(част),
            "β₁": round(linear["beta1"], 6),
            "β₂": round(quadratic["beta2"], 6),
            "p (β₂)": quadratic["p2"],
            "ΔR² (квадратичен − линеен)": round(делта, 6),
            "връх в обхвата": bool(_peak_inside_range(quadratic, x)),
            "обърнато-U (формално)": bool(значим),
            "обърнато-U (съдържателно)": bool(значим and делта >= 0.001),
        })
    return pd.DataFrame(редове)


def _fit_specifications(x: np.ndarray, y: np.ndarray) -> tuple[dict, dict, pd.DataFrame]:
    """Сравнява линейна и квадратична регресия чрез OLS."""
    import statsmodels.api as sm

    design_linear = sm.add_constant(x.reshape(-1, 1))
    fit_linear = sm.OLS(y, design_linear).fit()

    design_quad = sm.add_constant(np.column_stack([x, x**2]))
    fit_quad = sm.OLS(y, design_quad).fit()

    linear = {"r2": float(fit_linear.rsquared), "beta1": float(fit_linear.params[1])}
    quadratic = {
        "r2": float(fit_quad.rsquared),
        "beta1": float(fit_quad.params[1]),
        "beta2": float(fit_quad.params[2]),
        "p2": float(fit_quad.pvalues[2]),
    }

    comparison = pd.DataFrame(
        [
            {
                "спецификация": "линейна",
                # Шест знака, не четири: при 546 322 наблюдения самите величини
                # са от порядъка 10⁻⁵ и закръглянето до четвъртия знак ги
                # превръщаше в нули — таблицата казваше „0.0“ там, където
                # разказът цитира 0.000018.
                "R²": round(linear["r2"], 6),
                "β₁": round(linear["beta1"], 6),
                "β₂": "—",
                "AIC": round(float(fit_linear.aic), 1),
            },
            {
                "спецификация": "квадратична",
                "R²": round(quadratic["r2"], 6),
                "β₁": round(quadratic["beta1"], 6),
                "β₂": round(quadratic["beta2"], 6),
                "AIC": round(float(fit_quad.aic), 1),
            },
        ]
    )
    return linear, quadratic, comparison


def _peak_inside_range(quadratic: dict, x: np.ndarray) -> bool:
    """Върхът на параболата трябва да е в наблюдавания диапазон, иначе „U“ е артефакт."""
    if quadratic["beta2"] == 0:
        return False
    peak = -quadratic["beta1"] / (2 * quadratic["beta2"])
    low, high = np.percentile(x, [5, 95])
    return bool(low <= peak <= high)
