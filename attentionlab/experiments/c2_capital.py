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
#:
#: Три скàли, защото първата има под: при 62.5% от свързаните заглавия нито един
#: от четирите маркера не присъства, тъй че E приема най-ниската си стойност и
#: медианата съвпада с пода — оста не е континуум, а „без маркери / с маркери“.
#:
#: * „4 маркера“ — първоначалната;
#: * „6 афективни“ — плюс превъзходна степен и повелително наклонение: всичко в
#:   лексиконите, което мери афект. Подът пада само до ~60%, защото двата нови
#:   маркера са редки (2–3% от заглавията). **Това е свойство на българските
#:   новинарски заглавия**, не на мярката: три пети от тях нямат нито един
#:   лексикален афективен маркер;
#: * „6 афективни + типографски“ — плюс думи изцяло с главни букви и дял главни
#:   букви. Подът пада до 0%, но **механично**: всяко заглавие започва с главна
#:   буква, а думите с главни в този корпус са съкращения (ДПС, ЕС, ЦСКА, НСО —
#:   30.7% от заглавията), не крясък. Скàлата е тук за сравнение, не за цитиране.
INTENSITY_SCALES: dict[str, list[str]] = {
    "4 маркера": ["t_arousal", "t_abs_valence", "t_intensifier", "t_exclamations"],
    "6 афективни": [
        "t_arousal", "t_abs_valence", "t_intensifier", "t_exclamations",
        "t_superlative", "t_imperative",
    ],
    "6 афективни + типографски": [
        "t_arousal", "t_abs_valence", "t_intensifier", "t_exclamations",
        "t_superlative", "t_imperative", "t_all_caps_words", "t_upper_share",
    ],
}
INTENSITY_FEATURES = INTENSITY_SCALES["6 афективни"]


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
            "intensity_scale",
            "Скàла на емоционалния интензитет",
            "select",
            default="6 афективни",
            options=list(INTENSITY_SCALES),
            help=(
                "Кои признаци образуват E. Всички три се смятат и се сравняват в "
                "таблицата „Скàла на интензитета“; моделът работи с избраната."
            ),
        ),
        Param(
            "intensity_aggregate",
            "Свеждане на съставките",
            "select",
            default="средно",
            options=["средно", "норма"],
            help=(
                "„Средно“ е първоначалното — средно от стандартизираните съставки. "
                "„Норма“ (дължина на афективния вектор) звучи по-правилно, но не "
                "работи с квадратичния модел: 99-ият ѝ квантил е 15 пъти медианата и "
                "оптимумът пада на ръба на мрежата при всяка скàла. Пробвано, отхвърлено."
            ),
        ),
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
        # Всички скàли се смятат, за да е сравнението в една таблица; моделът
        # работи с избраната. Подът се мери преди стандартизацията — колко
        # заглавия нямат нито един маркер — защото след нея той е просто
        # най-ниската стойност и не се вижда.
        скали: dict[str, pd.Series] = {}
        скала_редове: list[dict[str, object]] = []
        for име_скала, съставки in INTENSITY_SCALES.items():
            present = [c for c in съставки if c in features.columns]
            сурови = features[present].fillna(0.0)
            standardized = (сурови - сурови.mean()) / сурови.std().replace(0, np.nan)
            if options["intensity_aggregate"] == "норма":
                e = np.sqrt((standardized.fillna(0.0) ** 2).sum(axis=1))
            else:
                e = standardized.mean(axis=1)
            скали[име_скала] = e
            на_пода = (сурови.abs().sum(axis=1) == 0)
            скала_редове.append(
                {
                    "скàла": име_скала,
                    "съставки": len(present),
                    "дял на пода (без нито един маркер)": round(float(на_пода.mean()), 4),
                    "с ≥ 2 маркера": round(float(((сурови != 0).sum(axis=1) >= 2).mean()), 4),
                }
            )
        избрана = options["intensity_scale"]
        frame["E"] = скали[избрана].to_numpy()
        for ред in скала_редове:
            ред["корелация с избраната E"] = round(float(скали[ред["скàла"]].corr(скали[избрана])), 3)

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

        # Къде е оптимумът спрямо действителните публикации, не спрямо мрежата.
        # Мрежата е равномерна между 2-ия и 98-ия персентил, а публикациите не
        # са — половината от тях са на пода на скàлата. Затова „дял от площта“
        # (0.4%) и „дял от публикациите“ са две различни числа и текстът има
        # нужда от второто. Персентилът на E* казва колко публикации са под
        # оптимума; подът е E за заглавие без нито един маркер, в SD.
        e_набл = model_frame["E"].to_numpy(dtype=float)
        d_набл = model_frame["Δ"].to_numpy(dtype=float)
        n_набл = _attention_surface(coefficients, e_набл, d_набл) - (
            lambda_e * e_набл**2 + lambda_d * d_набл**2
        )
        под_e = float(e_набл.min())
        позиция = {
            "персентил на E*": float((e_набл <= optimal_e).mean()),
            "персентил на Δ*": float((d_набл <= optimal_d).mean()),
            "под на скàлата (SD)": под_e,
            "дял на публикациите на пода": float((e_набл <= под_e + 1e-9).mean()),
            # В зоната по правоъгълника на границите ѝ…
            "дял на публикациите в зоната (правоъгълник)": float(
                (
                    (e_набл >= zone["E от"]) & (e_набл <= zone["E до"])
                    & (d_набл >= zone["Δ от"]) & (d_набл <= zone["Δ до"])
                ).mean()
            ),
            # …и по самото правило за зоната — N в рамките на 5% от максимума.
            "дял на публикациите в зоната (по N)": float((n_набл >= threshold).mean()),
        }

        # Оптимумът под всяка скàла, при същите λ: показва дали резултатът на
        # оптимизацията зависи от това как е измерен интензитетът.
        for ред in скала_редове:
            алт = frame.assign(E=скали[ред["скàла"]].to_numpy()).dropna(subset=["E", "Δ", "A_набл"])
            if len(алт) < 200:
                continue
            коеф_алт, _, r2_алт = _fit_attention(алт)
            ge = np.linspace(алт["E"].quantile(0.02), алт["E"].quantile(0.98), 120)
            gd = np.linspace(алт["Δ"].quantile(0.02), алт["Δ"].quantile(0.98), 120)
            me, md = np.meshgrid(ge, gd)
            net_алт = _attention_surface(коеф_алт, me, md) - (lambda_e * me**2 + lambda_d * md**2)
            b = np.unravel_index(np.argmax(net_алт), net_алт.shape)
            ред["R² на A(E, Δ)"] = round(float(r2_алт), 4)
            ред["оптимален E (SD)"] = round(float(me[b]), 3)
            ред["оптимален Δ (SD)"] = round(float(md[b]), 3)
            ред["E на ръба на мрежата"] = bool(b[1] in (0, len(ge) - 1))
        скала_таблица = pd.DataFrame(скала_редове)

        tables: dict[str, pd.DataFrame] = {
            "Скàла на интензитета": скала_таблица,
            "Оценени коефициенти на A(E, Δ)": fit_table,
            "Оптимум и зона": pd.DataFrame(
                [
                    {"показател": "оптимален E (SD)", "стойност": round(optimal_e, 3)},
                    {"показател": "оптимален Δ (SD)", "стойност": round(optimal_d, 3)},
                    {"показател": "нетна стойност N", "стойност": round(optimal_n, 4)},
                    {"показател": "зона E", "стойност": f"[{zone['E от']:.2f}; {zone['E до']:.2f}]"},
                    {"показател": "зона Δ", "стойност": f"[{zone['Δ от']:.2f}; {zone['Δ до']:.2f}]"},
                    {"показател": "дял от площта в зоната", "стойност": f"{zone['дял от площта']:.1%}"},
                    {"показател": "дял на публикациите в зоната (правоъгълник)", "стойност": f"{позиция['дял на публикациите в зоната (правоъгълник)']:.1%}"},
                    {"показател": "дял на публикациите в зоната (N в рамките на 5%)", "стойност": f"{позиция['дял на публикациите в зоната (по N)']:.1%}"},
                    {"показател": "персентил на E* сред публикациите", "стойност": f"{позиция['персентил на E*']:.1%}"},
                    {"показател": "персентил на Δ* сред публикациите", "стойност": f"{позиция['персентил на Δ*']:.1%}"},
                    {"показател": "под на скàлата E (SD, без нито един маркер)", "стойност": round(под_e, 3)},
                    {"показател": "дял на публикациите на пода", "стойност": f"{позиция['дял на публикациите на пода']:.1%}"},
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

        под_избрана = float(скала_таблица.loc[скала_таблица["скàла"] == избрана, "дял на пода (без нито един маркер)"].iloc[0])
        под_стара = float(скала_таблица.loc[скала_таблица["скàла"] == "4 маркера", "дял на пода (без нито един маркер)"].iloc[0])
        notes = [
            f"Скàла на интензитета: „{избрана}“, сведена чрез „{options['intensity_aggregate']}“. "
            f"Дял на заглавията без нито един афективен маркер: {под_избрана:.1%} "
            f"(при първоначалните четири маркера — {под_стара:.1%}). "
            + (
                "Подът остава над една четвърт: това е свойство на българските новинарски "
                "заглавия, не на мярката — три пети от тях нямат нито един лексикален "
                "афективен маркер, тъй че по оста E те са неразличими помежду си и "
                "оптимизацията описва разликата между „без маркери“ и степените над това."
                if под_избрана >= 0.25
                else "Подът е под една четвърт — оста е континуум."
            ),
            "⚠ Скàлата „6 афективни + типографски“ сваля пода до нула механично: всяко "
            "заглавие започва с главна буква, а думите изцяло с главни в този корпус са "
            "съкращения (ДПС, ЕС, ЦСКА, НСО), не емфаза. Стои в таблицата за сравнение и "
            "не се цитира като интензитет.",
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
                    # търсенето: при малко λ_E стационарната точка на N(E, Δ)
                    # лежи далеч извън наблюдавания диапазон, тъй че максимумът
                    # пада на крайния персентил и би се чел като „оптимален
                    # интензитет“. Такива редове се маркират и не влизат в
                    # разброса. Самата стационарна точка се смята от текущите
                    # коефициенти — изписана на ръка, тя остаряваше при смяна
                    # на скàлата (Д-1 от сверката на 15.09.2026).
                    на_ръба = bool(
                        mesh_e[index] >= grid_e[-2] or mesh_e[index] <= grid_e[1]
                    )
                    стационарна = _stationary_point(coefficients, le, ld)
                    rows.append(
                        {
                            "λ_E": le,
                            "λ_Δ": ld,
                            "оптимален E": round(float(mesh_e[index]), 3),
                            "оптимален Δ": round(float(mesh_d[index]), 3),
                            "N в оптимума": round(float(surface[index]), 4),
                            "на ръба на мрежата": на_ръба,
                            "аналитичен E*": (
                                round(стационарна[0], 3) if стационарна else None
                            ),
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
                λ_на_ръба = sorted(на_ръба["λ_E"].unique())
                аналитични = на_ръба["аналитичен E*"].dropna()
                if len(λ_на_ръба) == 1:
                    къде = f"всичките при λ_E = {λ_на_ръба[0]:g}"
                else:
                    къде = "при λ_E = " + ", ".join(f"{λ:g}" for λ in λ_на_ръба)
                if аналитични.empty:
                    решение = "аналитичното решение няма вътрешен максимум"
                elif аналитични.nunique() == 1:
                    решение = f"аналитичното решение е E* = {аналитични.iloc[0]:+.2f} SD"
                else:
                    решение = (
                        f"аналитичното решение е E* от {аналитични.min():+.2f} до "
                        f"{аналитични.max():+.2f} SD според λ_Δ"
                    )
                notes.append(
                    f"⚠ {len(на_ръба)} от {len(sensitivity)} комбинации дават "
                    f"максимум на ръба на мрежата ({къде}, където {решение}, "
                    f"срещу наблюдаван диапазон до {grid_e[-1]:+.2f} SD). Тези "
                    "стойности не са оптимуми, а границата на търсенето, и не влизат "
                    "в разброса по-горе. Ако се броят, разликата изглежда почти "
                    "двойно по-голяма."
                )

            matrix = sensitivity.pivot(index="λ_E", columns="λ_Δ", values="оптимален E")
            figures["Чувствителност"] = viz.heatmap(
                matrix.round(3), title="Оптимален емоционален интензитет по λ", zmid=None
            )

        return self._result(
            summary=(
                f"При допускания λ_E = {lambda_e}, λ_Δ = {lambda_d} оптимумът е при "
                f"E = {optimal_e:+.2f} SD и Δ = {optimal_d:+.2f} SD; зоната в рамките "
                f"на 5% от максимума покрива E ∈ [{zone['E от']:.2f}; {zone['E до']:.2f}] — "
                f"{позиция['дял на публикациите в зоната (по N)']:.1%} от действителните "
                f"публикации; E* е на {позиция['персентил на E*']:.0%}-ия персентил, "
                f"а {позиция['дял на публикациите на пода']:.1%} са на пода на скàлата "
                f"({под_e:+.2f} SD). "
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


def _stationary_point(
    coefficients: dict[str, float], λ_e: float, λ_d: float
) -> tuple[float, float] | None:
    """Стационарната точка на N(E, Δ) = A(E, Δ) − λ_E·E² − λ_Δ·Δ².

    Решава ∂N/∂E = 0 и ∂N/∂Δ = 0 — линейна система 2×2:

        2(β_E² − λ_E)·E + β_E×Δ·Δ = −β_E
        β_E×Δ·E + 2(β_Δ² − λ_Δ)·Δ = −β_Δ

    Връща None при изродена система. Точката е максимум само ако хесианът е
    отрицателно определен; тук се ползва за диагностика на ръба на мрежата,
    не като препоръка.
    """
    a = np.array(
        [
            [2.0 * (coefficients["E²"] - λ_e), coefficients["E×Δ"]],
            [coefficients["E×Δ"], 2.0 * (coefficients["Δ²"] - λ_d)],
        ]
    )
    b = -np.array([coefficients["E"], coefficients["Δ"]])
    if abs(np.linalg.det(a)) < 1e-12:
        return None
    e_star, d_star = np.linalg.solve(a, b)
    return float(e_star), float(d_star)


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
