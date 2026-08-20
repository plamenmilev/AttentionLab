"""Обучение и оценка на предсказващи модели.

Общо за E2, E3 и E5. Централизирано е, защото аблацията е валидна само ако
всички варианти минават през идентична процедура — същото разделяне, същата
стандартизация, същите хиперпараметри.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import StatsConfig
from .stats import Estimate, bootstrap_metric_ci

ModelName = Literal["ridge", "gbdt", "baseline"]


@dataclass
class FitResult:
    """Резултат от едно обучение и оценка върху отделен тестов дял."""

    label: str
    model: ModelName
    n_train: int
    n_test: int
    n_features: int
    r2: float
    r2_ci: Estimate
    mae: float
    spearman: float
    predictions: np.ndarray = field(default_factory=lambda: np.array([]))
    truth: np.ndarray = field(default_factory=lambda: np.array([]))
    importances: pd.Series | None = None

    def to_row(self) -> dict[str, object]:
        return {
            "вариант": self.label,
            "модел": self.model,
            "признаци": self.n_features,
            "n (обучение)": self.n_train,
            "n (тест)": self.n_test,
            "R²": round(self.r2, 4),
            "95% ДИ за R²": f"[{self.r2_ci.ci_low:.3f}; {self.r2_ci.ci_high:.3f}]",
            "MAE": round(self.mae, 4),
            "Spearman ρ": round(self.spearman, 4),
        }


def usable_features(features: pd.DataFrame) -> pd.DataFrame:
    """Изхвърля колоните без нито една стойност в тази подизвадка.

    Нужно е, защото признаците от изображения съществуват само за YouTube:
    при анализ, ограничен до уеб, цялата визуална модалност е празна и
    попълването на липсващи стойности би оставило модела без нито един признак.
    """
    if features.empty:
        return features
    return features.loc[:, features.notna().any()]


def build_model(name: ModelName, seed: int = 42) -> Pipeline:
    """Конструира модел заедно с попълването на липсващи стойности и мащабирането."""
    steps = [("impute", SimpleImputer(strategy="median"))]

    match name:
        case "ridge":
            # Линеен модел с регуляризация — интерпретируемата базова линия.
            steps += [
                ("scale", StandardScaler()),
                ("model", RidgeCV(alphas=np.logspace(-3, 3, 13))),
            ]
        case "gbdt":
            # Улавя нелинейности и взаимодействия; на CPU е бърз.
            steps += [
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_depth=6,
                        learning_rate=0.06,
                        max_iter=400,
                        early_stopping=True,
                        validation_fraction=0.15,
                        random_state=seed,
                    ),
                )
            ]
        case "baseline":
            steps += [("model", DummyRegressor(strategy="mean"))]
        case _:
            raise ValueError(f"непознат модел: {name}")

    return Pipeline(steps)


def split_indices(
    frame: pd.DataFrame, stats: StatsConfig, *, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Разделя на обучение/тест по избраната стратегия.

    `temporal` е стратегията по подразбиране: моделът се обучава на миналото и
    се проверява на бъдещето. Случайното разделяне надценява резултата, защото
    позволява „надничане“ в бъдещи тенденции по същата тема.
    """
    n = len(frame)
    indices = np.arange(n)

    match stats.split:
        case "temporal":
            order = np.argsort(frame["published_at"].to_numpy(), kind="stable")
            cut = int(n * (1 - stats.test_size))
            return order[:cut], order[cut:]
        case "by_outlet":
            # Проверява пренос към невиждан източник — по-строгата постановка.
            rng = np.random.default_rng(seed)
            outlets = frame["outlet_name"].astype(str).unique()
            rng.shuffle(outlets)
            n_test = max(1, int(len(outlets) * stats.test_size))
            test_outlets = set(outlets[:n_test])
            mask = frame["outlet_name"].astype(str).isin(test_outlets).to_numpy()
            return indices[~mask], indices[mask]
        case _:
            rng = np.random.default_rng(seed)
            shuffled = rng.permutation(indices)
            cut = int(n * (1 - stats.test_size))
            return shuffled[:cut], shuffled[cut:]


def fit_and_evaluate(
    features: pd.DataFrame,
    target: pd.Series,
    frame: pd.DataFrame,
    stats: StatsConfig,
    *,
    label: str,
    model: ModelName = "gbdt",
    seed: int = 42,
    compute_importances: bool = False,
) -> FitResult:
    """Обучава модел и връща оценка върху тестовия дял."""
    from scipy.stats import spearmanr

    mask = target.notna().to_numpy()
    features = usable_features(features.loc[mask])
    target = target.loc[mask]
    frame = frame.loc[mask]

    if len(features) < 30 or features.shape[1] == 0:
        empty = Estimate(float("nan"), float("nan"), float("nan"))
        return FitResult(label, model, 0, 0, features.shape[1], float("nan"), empty,
                         float("nan"), float("nan"))

    train_idx, test_idx = split_indices(frame.reset_index(drop=True), stats, seed=seed)
    x = features.to_numpy(dtype=float)
    y = target.to_numpy(dtype=float)

    pipeline = build_model(model, seed=seed)
    pipeline.fit(x[train_idx], y[train_idx])
    predictions = pipeline.predict(x[test_idx])
    truth = y[test_idx]

    r2 = float(r2_score(truth, predictions))
    r2_ci = bootstrap_metric_ci(
        truth,
        predictions,
        lambda a, b: float(r2_score(a, b)),
        n_bootstrap=min(stats.n_bootstrap, 1000),
        alpha=stats.alpha,
        seed=seed,
    )
    # Базовата линия предсказва константа — рангова корелация тогава е неопределена.
    # Допускът е нужен, защото „константата“ носи шум от порядъка на 1e-17.
    rho = (
        float(spearmanr(truth, predictions).statistic)
        if truth.size > 2 and np.std(predictions) > 1e-12 and np.std(truth) > 1e-12
        else float("nan")
    )

    importances = None
    if compute_importances:
        importances = _permutation_importance(
            pipeline, x[test_idx], truth, features.columns, seed=seed
        )

    return FitResult(
        label=label,
        model=model,
        n_train=int(train_idx.size),
        n_test=int(test_idx.size),
        n_features=features.shape[1],
        r2=r2,
        r2_ci=r2_ci,
        mae=float(mean_absolute_error(truth, predictions)),
        spearman=rho,
        predictions=predictions,
        truth=truth,
        importances=importances,
    )


@dataclass
class ClassificationResult:
    """Оценка на класификатор — за задачи без метрики за ангажираност."""

    label: str
    n_train: int
    n_test: int
    n_features: int
    n_classes: int
    balanced_accuracy: float
    accuracy_ci: Estimate
    chance_level: float
    macro_f1: float
    importances: pd.Series | None = None

    @property
    def lift(self) -> float:
        """Колко пъти над случайното познаване — сравнимо между задачи."""
        return self.balanced_accuracy / self.chance_level if self.chance_level else float("nan")

    def to_row(self) -> dict[str, object]:
        return {
            "вариант": self.label,
            "признаци": self.n_features,
            "класове": self.n_classes,
            "балансирана точност": round(self.balanced_accuracy, 4),
            "95% ДИ": f"[{self.accuracy_ci.ci_low:.3f}; {self.accuracy_ci.ci_high:.3f}]",
            "случайно ниво": round(self.chance_level, 4),
            "пъти над случайното": round(self.lift, 2),
            "macro F1": round(self.macro_f1, 4),
            "n (тест)": self.n_test,
        }


def fit_classifier(
    features: pd.DataFrame,
    target: pd.Series,
    frame: pd.DataFrame,
    stats: StatsConfig,
    *,
    label: str,
    seed: int = 42,
    compute_importances: bool = False,
    max_rows: int = 60_000,
) -> ClassificationResult:
    """Обучава класификатор и връща балансирана точност спрямо случайното ниво.

    Балансираната точност е задължителна тук: класовете са силно неравномерни
    (БТА има 6 пъти повече записи от DW), а обикновената точност би възнаградила
    модел, който винаги предсказва най-големия клас.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import balanced_accuracy_score, f1_score

    mask = target.notna().to_numpy()
    features, target, frame = usable_features(features.loc[mask]), target.loc[mask], frame.loc[mask]

    if len(features) > max_rows:
        sample = features.sample(max_rows, random_state=seed).index
        features, target, frame = features.loc[sample], target.loc[sample], frame.loc[sample]

    classes = target.astype(str).unique()
    if len(features) < 200 or len(classes) < 2:
        empty = Estimate(float("nan"), float("nan"), float("nan"))
        return ClassificationResult(
            label, 0, 0, features.shape[1], len(classes), float("nan"), empty,
            float("nan"), float("nan"),
        )

    train_idx, test_idx = split_indices(frame.reset_index(drop=True), stats, seed=seed)
    x = features.to_numpy(dtype=float)
    y = target.astype(str).to_numpy()

    pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_depth=6, learning_rate=0.1, max_iter=250,
                    early_stopping=True, validation_fraction=0.15, random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit(x[train_idx], y[train_idx])
    predictions = pipeline.predict(x[test_idx])
    truth = y[test_idx]

    balanced = float(balanced_accuracy_score(truth, predictions))
    accuracy_ci = bootstrap_metric_ci(
        np.arange(truth.size),
        np.arange(truth.size),
        lambda a, _b: float(balanced_accuracy_score(truth[a.astype(int)], predictions[a.astype(int)])),
        n_bootstrap=min(stats.n_bootstrap, 500),
        alpha=stats.alpha,
        seed=seed,
    )

    importances = None
    if compute_importances:
        importances = _permutation_importance(
            pipeline, x[test_idx], truth, features.columns, seed=seed, scoring="balanced_accuracy"
        )

    return ClassificationResult(
        label=label,
        n_train=int(train_idx.size),
        n_test=int(test_idx.size),
        n_features=features.shape[1],
        n_classes=int(len(np.unique(truth))),
        balanced_accuracy=balanced,
        accuracy_ci=accuracy_ci,
        chance_level=1.0 / len(np.unique(truth)),
        macro_f1=float(f1_score(truth, predictions, average="macro", zero_division=0)),
        importances=importances,
    )


def _permutation_importance(
    pipeline: Pipeline,
    x_test: np.ndarray,
    y_test: np.ndarray,
    names: pd.Index,
    *,
    seed: int = 42,
    n_repeats: int = 8,
    scoring: str = "r2",
    max_rows: int = 20_000,
) -> pd.Series:
    """Пермутационна важност — работи за всеки модел и е сравнима между тях.

    Цената е O(признаци × повторения × размер на тестовия дял). При стотици
    хиляди тестови реда това са часове, затова важността се смята върху
    подмножество — тя е сравнителна мярка, а не точкова оценка.
    """
    from sklearn.inspection import permutation_importance

    if x_test.shape[0] > max_rows:
        selection = np.random.default_rng(seed).choice(
            x_test.shape[0], max_rows, replace=False
        )
        x_test, y_test = x_test[selection], y_test[selection]

    result = permutation_importance(
        pipeline, x_test, y_test, n_repeats=n_repeats, random_state=seed, scoring=scoring
    )
    return pd.Series(result.importances_mean, index=names).sort_values(ascending=False)
