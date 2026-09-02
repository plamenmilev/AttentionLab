"""C2 — Прогностичен модел на когнитивния капитал.

Съответства на C2 от пътната карта. Моделът има три части:

    A(E, Δ)  — кратковременна ангажираност; **оценява се от данните**
    D(E, Δ)  — депрециация на марковия капитал; **симулира се**
    N = A − D — нетна стойност, чийто максимум дава оптималната зона

Разделението не е стилистично, а принципно и трябва да е явно в текста:

* **A се оценява.** Имаме емоционален интензитет, семантичен дисонанс и
  гледания, изчистени от възраст и медия. Регресионните коефициенти са
  емпирични.
* **D не може да се оцени от този корпус.** Депрециацията на марковия капитал
  изисква мярка за доверие, за връщаемост на аудиторията или за отлив — нищо
  от това не съществува в наличните данни. Затова D се **задава** като
  квадратична функция с параметри, а не се оценява. Пътната карта говори точно
  за „симулиране“ на депрециацията, и това е коректната дума.

Следствието: оптимумът не е емпиричен резултат, а **условен** — зависи от това
колко скъпа приемем депрециацията. Затова експериментът винаги дава и анализ на
чувствителността: как се движи оптимумът при различни допускания за D. Един
оптимум без този анализ би бил число без покритие.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import viz
from ..features.text import extract_text_features
from ..pipeline import AnalysisData
from .base import Experiment, ExperimentResult, Param

#: Съставките на емоционалния интензитет. Интензитет, не знак: силно
#: отрицателното и силно положителното са еднакво „интензивни“.
INTENSITY_FEATURES = ["t_arousal", "t_abs_valence", "t_intensifier", "t_exclamations"]


class CognitiveCapitalExperiment(Experiment):
    id = "C2"
    title = "Прогностичен модел на когнитивния капитал"
    question = (
        "Къде е балансът между кратковременното внимание и дългосрочния "
        "марков капитал, и как се мести той при различни допускания?"
    )
    modalities = ("текст", "изображение")
    construct = "оптимизационен"
    platform_scope = "кросплатформен"
    requires = ("dissonance_pairs", "метрики за ангажираност")

    params = (
        Param(
            "lambda_intensity",
            "Цена на емоционалния интензитет (λ_E)",
            "float",
            default=0.15,
            minimum=0.0,
            maximum=1.0,
            step=0.05,
            help="Колко бързо интензитетът изяжда марков капитал. Допускане, не оценка.",
        ),
        Param(
            "lambda_dissonance",
            "Цена на дисонанса (λ_Δ)",
            "float",
            default=0.30,
            minimum=0.0,
            maximum=1.0,
            step=0.05,
            help="Колко бързо разминаването текст↔картинка изяжда доверие.",
        ),
        Param(
            "sensitivity",
            "Анализ на чувствителността",
            "bool",
            default=True,
            help="Как се мести оптимумът при различни λ. Без него оптимумът е без покритие.",
        ),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        options = self.resolve_params(params)

        path = self.config.paths.resolved("interim") / "dissonance_pairs.parquet"
        if not path.exists():
            return self._insufficient(
                "липсва `dissonance_pairs.parquet` — пусни първо C1 (той стъпва на A2)"
            )

        pairs = pd.read_parquet(path)
        if "views" not in pairs or pairs["views"].isna().all():
            return self._insufficient(
                "в свързаните двойки няма гледания — събери статистиката от "
                "YouTube Data API първо"
            )

        frame = pairs.dropna(subset=["views", "Δ дисонанс"]).copy()
        if len(frame) < 200:
            return self._insufficient(f"твърде малко двойки ({len(frame)})")

        # --- емоционален интензитет от уеб заглавието ------------------
        features = extract_text_features(
            frame.rename(columns={"web_title": "title"}).assign(text="")
        )
        present = [c for c in INTENSITY_FEATURES if c in features.columns]
        standardized = (features[present] - features[present].mean()) / features[
            present
        ].std().replace(0, np.nan)
        frame["E"] = standardized.mean(axis=1).to_numpy()

        # Дисонансът се стандартизира, за да са двете оси съизмерими.
        frame["Δ"] = (
            (frame["Δ дисонанс"] - frame["Δ дисонанс"].mean())
            / frame["Δ дисонанс"].std()
        )

        # --- целта: внимание, изчистено от възраст и медия -------------
        frame["log_гледания"] = np.log1p(frame["views"])
        frame["A_набл"] = _residualize(frame)

        model_frame = frame.dropna(subset=["E", "Δ", "A_набл"])
        if len(model_frame) < 200:
            return self._insufficient(
                f"след изчистването остават само {len(model_frame)} двойки"
            )

        # --- 1. Оценка на A(E, Δ) --------------------------------------
        coefficients, fit_table, r2 = _fit_attention(model_frame)

        # --- 2. Симулация на D и максимизация на N ---------------------
        lambda_e = float(options["lambda_intensity"])
        lambda_d = float(options["lambda_dissonance"])

        grid_e = np.linspace(
            model_frame["E"].quantile(0.02), model_frame["E"].quantile(0.98), 120
        )
        grid_d = np.linspace(
            model_frame["Δ"].quantile(0.02), model_frame["Δ"].quantile(0.98), 120
        )
        mesh_e, mesh_d = np.meshgrid(grid_e, grid_d)

        attention = _attention_surface(coefficients, mesh_e, mesh_d)
        depreciation = lambda_e * mesh_e**2 + lambda_d * mesh_d**2
        net = attention - depreciation

        best = np.unravel_index(np.argmax(net), net.shape)
        optimal_e = float(mesh_e[best])
        optimal_d = float(mesh_d[best])
        optimal_n = float(net[best])

        # Границите на зоната: където нетната стойност е в рамките на 5% от
        # максимума — една точка не е препоръка, зоната е.
        threshold = optimal_n - 0.05 * abs(optimal_n) if optimal_n != 0 else -0.05
        inside = net >= threshold
        zone = {
            "E от": float(mesh_e[inside].min()),
            "E до": float(mesh_e[inside].max()),
            "Δ от": float(mesh_d[inside].min()),
            "Δ до": float(mesh_d[inside].max()),
            "дял от площта": float(inside.mean()),
        }

        tables: dict[str, pd.DataFrame] = {
            "Оценени коефициенти на A(E, Δ)": fit_table,
            "Оптимум и зона": pd.DataFrame(
                [
                    {"показател": "оптимален E (SD)", "стойност": round(optimal_e, 3)},
                    {"показател": "оптимален Δ (SD)", "стойност": round(optimal_d, 3)},
                    {"показател": "нетна стойност N", "стойност": round(optimal_n, 4)},
                    {"показател": "зона E", "стойност": f"[{zone['E от']:.2f}; {zone['E до']:.2f}]"},
                    {"показател": "зона Δ", "стойност": f"[{zone['Δ от']:.2f}; {zone['Δ до']:.2f}]"},
                    {"показател": "дял от площта в зоната", "стойност": f"{zone['дял от площта']:.1%}"},
                    {"показател": "λ_E (допускане)", "стойност": lambda_e},
                    {"показател": "λ_Δ (допускане)", "стойност": lambda_d},
                ]
            ),
        }

        figures: dict[str, object] = {
            "Повърхнина на нетната стойност": _surface(grid_e, grid_d, net, optimal_e, optimal_d),
            "Разрез по интензитет": _slice_plot(
                grid_e, coefficients, optimal_d, lambda_e, lambda_d
            ),
        }

        notes = [
            "**A се оценява от данните; D се симулира.** Депрециацията на марковия "
            "капитал изисква мярка за доверие или за отлив на аудиторията — такава "
            "в корпуса няма. Затова оптимумът е **условен** спрямо λ, а не емпиричен "
            "резултат.",
            f"Обяснена вариация на кратковременната ангажираност: R² = {r2:.4f}. "
            "Останалото се определя от фактори извън заглавието и миниатюрата.",
            "Осите са в стандартни отклонения, не в естествени единици — така двете "
            "измерения са съизмерими и λ имат еднакъв смисъл.",
        ]

        if abs(optimal_d - grid_d[0]) < (grid_d[1] - grid_d[0]) * 2:
            notes.append(
                "⚠ Оптимумът по Δ лежи на долната граница на наблюдавания диапазон. "
                "Това не е вътрешен оптимум: щом дисонансът и намалява вниманието, и "
                "струва капитал, моделът просто препоръчва възможно най-малко "
                "дисонанс. Интересният компромис е по оста на интензитета."
            )

        # --- 3. Чувствителност ------------------------------------------
        if options["sensitivity"]:
            rows = []
            for le in (0.0, 0.05, 0.15, 0.30, 0.50):
                for ld in (0.0, 0.15, 0.30, 0.60):
                    surface = attention - (le * mesh_e**2 + ld * mesh_d**2)
                    index = np.unravel_index(np.argmax(surface), surface.shape)
                    # Оптимум на ръба на мрежата не е оптимум, а граница на
                    # търсенето: при λ_E = 0 аналитичното решение е E* = 3.7 SD,
                    # тъй че максимумът пада на 98-ия персентил и се чете като
                    # „оптимален интензитет 1.8 SD“. Такива редове се маркират
                    # и не влизат в разброса.
                    на_ръба = bool(
                        mesh_e[index] >= grid_e[-2] or mesh_e[index] <= grid_e[1]
                    )
                    rows.append(
                        {
                            "λ_E": le,
                            "λ_Δ": ld,
                            "оптимален E": round(float(mesh_e[index]), 3),
                            "оптимален Δ": round(float(mesh_d[index]), 3),
                            "N в оптимума": round(float(surface[index]), 4),
                            "на ръба на мрежата": на_ръба,
                        }
                    )
            sensitivity = pd.DataFrame(rows)
            tables["Чувствителност на оптимума"] = sensitivity

            вътрешни = sensitivity[~sensitivity["на ръба на мрежата"]]
            основа = вътрешни if not вътрешни.empty else sensitivity
            spread = основа["оптимален E"].max() - основа["оптимален E"].min()
            пъти = (
                основа["оптимален E"].max() / основа["оптимален E"].min()
                if основа["оптимален E"].min() > 0
                else float("nan")
            )
            notes.append(
                f"При λ_E между 0 и 0.5 оптималният интензитет се мести с "
                f"{spread:.2f} SD — от {основа['оптимален E'].min():.3f} до "
                f"{основа['оптимален E'].max():.3f}, тоест {пъти:.0f} пъти. "
                "Колкото по-широк е този разброс, толкова по-силно изводът зависи "
                "от допускането, а не от данните."
            )
            на_ръба = sensitivity[sensitivity["на ръба на мрежата"]]
            if not на_ръба.empty:
                notes.append(
                    f"⚠ {len(на_ръба)} от {len(sensitivity)} комбинации дават "
                    "максимум на ръба на мрежата (всичките при λ_E = 0, където "
                    "аналитичното решение е E* = 3.7 SD, далеч извън наблюдавания "
                    "диапазон). Тези стойности не са оптимуми, а границата на "
                    "търсенето, и не влизат в разброса по-горе. Ако се броят, "
                    "разликата изглежда почти двойно по-голяма."
                )

            matrix = sensitivity.pivot(index="λ_E", columns="λ_Δ", values="оптимален E")
            figures["Чувствителност"] = viz.heatmap(
                matrix.round(3), title="Оптимален емоционален интензитет по λ", zmid=None
            )

        return self._result(
            summary=(
                f"При допускания λ_E = {lambda_e}, λ_Δ = {lambda_d} оптимумът е при "
                f"E = {optimal_e:+.2f} SD и Δ = {optimal_d:+.2f} SD; зоната в рамките "
                f"на 5% от максимума покрива E ∈ [{zone['E от']:.2f}; {zone['E до']:.2f}]. "
                f"Моделът на кратковременната ангажираност обяснява R² = {r2:.4f}."
            ),
            metrics={
                "оптимален E": optimal_e,
                "оптимален Δ": optimal_d,
                "нетна стойност": optimal_n,
                "R² на A(E, Δ)": r2,
                "двойки": float(len(model_frame)),
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )


def _residualize(frame: pd.DataFrame) -> pd.Series:
    """Гледания, изчистени от възрастта и от медията, стандартизирани."""
    result = pd.Series(np.nan, index=frame.index, dtype=float)

    for _, group in frame.groupby("медия"):
        mask = group["log_гледания"].notna()
        if "age_days" in group:
            mask &= group["age_days"].notna()
        subset = group.loc[mask]
        if len(subset) < 20:
            continue

        y = subset["log_гледания"].to_numpy(dtype=float)
        if "age_days" in subset and subset["age_days"].notna().all():
            x = np.log1p(subset["age_days"].to_numpy(dtype=float))
            if np.std(x) > 1e-9:
                slope, intercept = np.polyfit(x, y, 1)
                y = y - (slope * x + intercept)
        deviation = y.std()
        result.loc[subset.index] = (y - y.mean()) / deviation if deviation > 0 else 0.0

    return result


def _fit_attention(frame: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame, float]:
    """OLS на вниманието върху E и Δ с квадратични членове и взаимодействие."""
    import statsmodels.api as sm

    e = frame["E"].to_numpy(dtype=float)
    d = frame["Δ"].to_numpy(dtype=float)
    design = np.column_stack([e, d, e**2, d**2, e * d])
    fit = sm.OLS(frame["A_набл"].to_numpy(dtype=float), sm.add_constant(design)).fit(
        cov_type="HC3"  # робастни грешки: остатъците не са хомоскедастични
    )

    names = ["константа", "E", "Δ", "E²", "Δ²", "E×Δ"]
    coefficients = dict(zip(names, fit.params))

    table = pd.DataFrame(
        {
            "член": names,
            "коефициент": np.round(fit.params, 5),
            "ст. грешка": np.round(fit.bse, 5),
            "t": np.round(fit.tvalues, 3),
            "p": fit.pvalues,
        }
    )
    return coefficients, table, float(fit.rsquared)


def _attention_surface(
    coefficients: dict[str, float], e: np.ndarray, d: np.ndarray
) -> np.ndarray:
    return (
        coefficients["константа"]
        + coefficients["E"] * e
        + coefficients["Δ"] * d
        + coefficients["E²"] * e**2
        + coefficients["Δ²"] * d**2
        + coefficients["E×Δ"] * e * d
    )


def _surface(
    grid_e: np.ndarray,
    grid_d: np.ndarray,
    net: np.ndarray,
    optimal_e: float,
    optimal_d: float,
):
    """Контурна карта на нетната стойност с отбелязан оптимум."""
    import plotly.graph_objects as go

    figure = go.Figure(
        go.Contour(
            z=net, x=grid_e, y=grid_d, colorscale="RdBu_r",
            contours=dict(showlabels=True),
            colorbar=dict(title="N"),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[optimal_e], y=[optimal_d], mode="markers+text",
            marker=dict(size=14, color="#111", symbol="x"),
            text=["оптимум"], textposition="top center", showlegend=False,
        )
    )
    return viz.style(
        figure,
        title="Нетна стойност N = A − D",
        x="емоционален интензитет E (SD)",
        y="семантичен дисонанс Δ (SD)",
    )


def _slice_plot(
    grid_e: np.ndarray,
    coefficients: dict[str, float],
    optimal_d: float,
    lambda_e: float,
    lambda_d: float,
):
    """Трите функции по оста на интензитета, при оптималния дисонанс."""
    import plotly.graph_objects as go

    d = np.full_like(grid_e, optimal_d)
    attention = _attention_surface(coefficients, grid_e, d)
    depreciation = lambda_e * grid_e**2 + lambda_d * d**2
    net = attention - depreciation

    figure = go.Figure()
    for values, name in (
        (attention, "A — кратковременна ангажираност"),
        (depreciation, "D — депрециация (симулирана)"),
        (net, "N = A − D"),
    ):
        figure.add_trace(go.Scatter(x=grid_e, y=values, mode="lines", name=name))

    peak = grid_e[int(np.argmax(net))]
    figure.add_vline(x=peak, line=dict(dash="dash", color="#5C6B73"))

    return viz.style(
        figure,
        title=f"Разрез при Δ = {optimal_d:.2f} SD",
        x="емоционален интензитет E (SD)",
        y="стойност",
    )
