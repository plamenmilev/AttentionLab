"""Статистически инструменти — доверителни интервали, тестове, размер на ефекта.

Дисертационните твърдения искат интервали и размери на ефекта, а не само
p-стойности, затова всяка функция тук връща и двете. Всички процедури са
непараметрични (bootstrap / пермутации) — не приемат нормалност, което е
важно при силно изкривени разпределения на ангажираността.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

#: Таван на извадката за преизчислителните процедури (bootstrap, пермутации).
#:
#: Цената им е O(n × брой повторения): при 3.7 млн. наблюдения и 2000 повторения
#: това са милиарди операции за една доверителна граница. Затова при по-големи
#: извадки процедурата работи върху случайно подмножество.
#:
#: Последицата е **консервативна**: интервалът, изчислен върху 100 000 реда, е
#: по-широк от истинския за целия корпус, тоест грешката е в посока предпазливост,
#: а не свръхувереност. Точковите оценки се смятат винаги върху всички данни.
RESAMPLING_LIMIT = 100_000
PERMUTATION_LIMIT = 20_000


def _subsample(array: np.ndarray, limit: int, seed: int) -> np.ndarray:
    """Случайно подмножество, ако масивът надхвърля тавана."""
    if array.size <= limit:
        return array
    rng = np.random.default_rng(seed)
    return array[rng.choice(array.size, limit, replace=False)]


@dataclass(frozen=True)
class Estimate:
    """Точкова оценка с доверителен интервал."""

    value: float
    ci_low: float
    ci_high: float
    label: str = ""

    def __str__(self) -> str:
        return f"{self.value:.3f} [{self.ci_low:.3f}; {self.ci_high:.3f}]"


@dataclass
class TestResult:
    """Резултат от статистически тест, готов за таблица в текста."""

    name: str
    statistic: float
    p_value: float
    effect_size: float
    effect_name: str
    ci: tuple[float, float] | None = None
    n: int = 0
    extra: dict[str, float] = field(default_factory=dict)

    def to_row(self) -> dict[str, object]:
        row: dict[str, object] = {
            "тест": self.name,
            "n": self.n,
            "статистика": round(self.statistic, 4),
            "p": self.p_value,
            self.effect_name: round(self.effect_size, 4),
        }
        if self.ci:
            row["95% ДИ"] = f"[{self.ci[0]:.3f}; {self.ci[1]:.3f}]"
        row.update({k: round(v, 4) for k, v in self.extra.items()})
        return row


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    *,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Estimate:
    """Percentile bootstrap интервал за произволна статистика."""
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size < 2:
        return Estimate(float("nan"), float("nan"), float("nan"))

    point_estimate = float(statistic(array))
    array = _subsample(array, RESAMPLING_LIMIT, seed)

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(n_bootstrap, array.size))
    replicates = np.array([statistic(array[idx]) for idx in indices])
    low, high = np.percentile(replicates, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Estimate(point_estimate, float(low), float(high))


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Estimate:
    """Доверителен интервал за метрика, зависеща от две подравнени редици."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    if y_true.size < 3:
        return Estimate(float("nan"), float("nan"), float("nan"))

    point_estimate = float(metric(y_true, y_pred))
    if y_true.size > RESAMPLING_LIMIT:
        # Двете редици трябва да останат подравнени — избираме общи индекси.
        selection = np.random.default_rng(seed).choice(
            y_true.size, RESAMPLING_LIMIT, replace=False
        )
        y_true, y_pred = y_true[selection], y_pred[selection]

    rng = np.random.default_rng(seed)
    replicates = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        idx = rng.integers(0, y_true.size, y_true.size)
        try:
            replicates[i] = metric(y_true[idx], y_pred[idx])
        except Exception:
            replicates[i] = np.nan
    replicates = replicates[np.isfinite(replicates)]
    if replicates.size == 0:
        return Estimate(float("nan"), float("nan"), float("nan"))
    low, high = np.percentile(replicates, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Estimate(point_estimate, float(low), float(high))


def permutation_test(
    left: np.ndarray,
    right: np.ndarray,
    *,
    statistic: Callable[[np.ndarray, np.ndarray], float] | None = None,
    n_permutations: int = 2000,
    seed: int = 42,
) -> TestResult:
    """Двустранен пермутационен тест за разлика между две групи."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    left = left[np.isfinite(left)]
    right = right[np.isfinite(right)]

    if statistic is None:
        def statistic(a: np.ndarray, b: np.ndarray) -> float:  # noqa: E731
            return float(np.mean(a) - np.mean(b))

    observed = statistic(left, right)
    effect = cliffs_delta(left, right)

    # Пермутациите се правят върху подмножество: точковата оценка и размерът на
    # ефекта вече са изчислени върху всички данни, а p-стойността при десетки
    # хиляди наблюдения така или иначе е под всеки праг.
    left = _subsample(left, PERMUTATION_LIMIT, seed)
    right = _subsample(right, PERMUTATION_LIMIT, seed + 1)

    pooled = np.concatenate([left, right])
    n_left = left.size

    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_permutations):
        rng.shuffle(pooled)
        if abs(statistic(pooled[:n_left], pooled[n_left:])) >= abs(observed):
            count += 1
    p_value = (count + 1) / (n_permutations + 1)

    return TestResult(
        name="пермутационен тест",
        statistic=observed,
        p_value=p_value,
        effect_size=effect,
        effect_name="Cliff's δ",
        n=left.size + right.size,
    )


def cliffs_delta(left: np.ndarray, right: np.ndarray) -> float:
    """Непараметричен размер на ефекта в [-1; 1]; устойчив на изкривени данни."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.size == 0 or right.size == 0:
        return float("nan")
    # Чрез рангове — O(n log n) вместо O(n²) при пълно сравнение по двойки.
    combined = np.concatenate([left, right])
    ranks = sp_stats.rankdata(combined)
    rank_sum_left = ranks[: left.size].sum()
    u_statistic = rank_sum_left - left.size * (left.size + 1) / 2
    return float(2 * u_statistic / (left.size * right.size) - 1)


def correlation(
    x: Sequence[float], y: Sequence[float], *, method: str = "spearman", seed: int = 42
) -> TestResult:
    """Корелация с bootstrap интервал. По подразбиране Spearman (монотонна)."""
    x_array = np.asarray(x, dtype=float)
    y_array = np.asarray(y, dtype=float)
    mask = np.isfinite(x_array) & np.isfinite(y_array)
    x_array, y_array = x_array[mask], y_array[mask]

    # Без вариация ранговата корелация не е дефинирана — връщаме явно NaN,
    # вместо да оставим SciPy да предупреждава на всеки признак.
    if x_array.size < 3 or np.std(x_array) < 1e-12 or np.std(y_array) < 1e-12:
        return TestResult(
            "корелация", float("nan"), float("nan"), float("nan"), "r", n=int(x_array.size)
        )

    if method == "pearson":
        stat, p_value = sp_stats.pearsonr(x_array, y_array)
        label = "Pearson r"
    else:
        stat, p_value = sp_stats.spearmanr(x_array, y_array)
        label = "Spearman ρ"

    def metric(a: np.ndarray, b: np.ndarray) -> float:
        if method == "pearson":
            return float(sp_stats.pearsonr(a, b)[0])
        return float(sp_stats.spearmanr(a, b)[0])

    estimate = bootstrap_metric_ci(x_array, y_array, metric, n_bootstrap=1000, seed=seed)
    return TestResult(
        name=label,
        statistic=float(stat),
        p_value=float(p_value),
        effect_size=float(stat),
        effect_name=label,
        ci=(estimate.ci_low, estimate.ci_high),
        n=int(x_array.size),
    )


def adjust_p_values(p_values: Sequence[float], method: str = "fdr_bh") -> np.ndarray:
    """Корекция за множествени сравнения. `none` връща стойностите непроменени.

    Неизчислимите p-стойности (константен признак, празна извадка) се изключват
    от корекцията и остават NaN. Иначе една липсваща стойност би направила NaN
    цялата колона и всички тестове биха изглеждали незначими.
    """
    values = np.asarray(p_values, dtype=float)
    if method == "none" or values.size == 0:
        return values

    finite = np.isfinite(values)
    if not finite.any():
        return values

    adjusted = np.full_like(values, np.nan)
    subset = values[finite]

    try:
        from statsmodels.stats.multitest import multipletests

        adjusted[finite] = multipletests(subset, method=method)[1]
    except ImportError:
        # Резервно: Bonferroni, за да не спира анализът заради липсваща зависимост.
        adjusted[finite] = np.minimum(subset * subset.size, 1.0)

    return adjusted


def describe_group_differences(
    frame: pd.DataFrame,
    value_column: str,
    group_column: str,
    *,
    n_permutations: int = 2000,
    alpha: float = 0.05,
    correction: str = "fdr_bh",
    seed: int = 42,
) -> pd.DataFrame:
    """Сравнява всички двойки групи и връща таблица с коригирани p-стойности."""
    groups = [g for g, _ in frame.groupby(group_column, sort=True)]
    rows: list[dict[str, object]] = []
    raw_p: list[float] = []

    for i, left_name in enumerate(groups):
        for right_name in groups[i + 1 :]:
            left = frame.loc[frame[group_column] == left_name, value_column].to_numpy()
            right = frame.loc[frame[group_column] == right_name, value_column].to_numpy()
            result = permutation_test(
                left, right, n_permutations=n_permutations, seed=seed
            )
            raw_p.append(result.p_value)
            rows.append(
                {
                    "група A": left_name,
                    "група B": right_name,
                    "n A": int(np.isfinite(left).sum()),
                    "n B": int(np.isfinite(right).sum()),
                    "разлика": round(result.statistic, 4),
                    "Cliff's δ": round(result.effect_size, 4),
                    "p": result.p_value,
                }
            )

    if not rows:
        return pd.DataFrame()

    table = pd.DataFrame(rows)
    table["p (коригирано)"] = adjust_p_values(raw_p, correction)
    table["значимо"] = table["p (коригирано)"] < alpha
    return table


def winsorize(series: pd.Series, limits: tuple[float, float] = (0.01, 0.99)) -> pd.Series:
    """Ограничава екстремните стойности — ангажираността има много тежка опашка."""
    low, high = series.quantile(limits[0]), series.quantile(limits[1])
    return series.clip(low, high)


def log1p_transform(series: pd.Series) -> pd.Series:
    """log(1+x) за метрики на ангажираност; отрицателните стойности стават NaN."""
    values = pd.to_numeric(series, errors="coerce")
    return np.log1p(values.where(values >= 0))

# --- Фиксирани ефекти: общи за E5 (коефициенти) и E7 (панел) --------------------
# Живеят тук, а не в един от двата експеримента, защото вторият иначе би внасял
# от първия — а експериментите са независими модули по устройство.

def demean_two_way(
    y: pd.Series,
    x: pd.DataFrame,
    first: pd.Series,
    second: pd.Series,
    *,
    tolerance: float = 1e-9,
    max_iterations: int = 50,
) -> tuple[pd.Series, pd.DataFrame]:
    """Центрира едновременно по две невложени групи — алтерниращи проекции.

    Изважда се средното по първата група, после по втората, и така до сходимост.
    За вложени групи една обиколка стига; за пресичащи се (тема минава през
    много медии) трябват няколко. Резултатът е същият, както ако двата набора
    фиктивни променливи бяха включени в регресията — без да се строи матрица с
    двеста хиляди колони.
    """
    a = first.to_numpy()
    b = second.astype(str).to_numpy()
    data = pd.concat([y.rename("__y"), x], axis=1).astype(float)
    for _ in range(max_iterations):
        преди = data.to_numpy(copy=True)
        data = data - data.groupby(a).transform("mean")
        data = data - data.groupby(b).transform("mean")
        if np.nanmax(np.abs(data.to_numpy() - преди)) < tolerance:
            break
    return data["__y"], data.drop(columns="__y")


def cluster_ols(y: pd.Series, x: pd.DataFrame, clusters: pd.Series, *, absorbed: int = 0) -> dict:
    """OLS с клъстерирани грешки върху (евентуално центрирани) променливи."""
    import statsmodels.api as sm

    design = sm.add_constant(x.to_numpy(dtype=float), has_constant="add")
    fit = sm.OLS(y.to_numpy(dtype=float), design).fit(
        cov_type="cluster", cov_kwds={"groups": clusters.to_numpy()}
    )

    # Погълнатите ефекти изразходват степени на свобода, невидими за statsmodels.
    correction = 1.0
    if absorbed:
        n, k = len(y), design.shape[1]
        correction = float(np.sqrt((n - k) / max(n - k - absorbed + 1, 1)))

    coefficients = pd.DataFrame(
        {
            "коефициент": fit.params[1:],
            "ст. грешка": fit.bse[1:] * correction,
            "t": fit.tvalues[1:] / correction,
            "p": fit.pvalues[1:],
        },
        index=x.columns,
    )
    return {"coefficients": coefficients, "r2": float(fit.rsquared)}
