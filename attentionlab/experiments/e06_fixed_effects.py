"""E5 — Иконометричен спътник на предсказващия модел.

Изследователски въпрос: какъв е приносът на всеки признак към вниманието, когато
се контролира за медията и за момента, и колко устойчив е той?

E1 и E2 отговарят колко от вниманието е предсказуемо. Те обаче ползват градиентно
усилени дървета, които дават важност, но не и коефициент: няма посока, няма
величина в интерпретируеми единици, няма доверителен интервал. За икономическо
изследване това е недостатъчно — там твърдението „признак X добавя β стандартни
отклонения внимание“ иска оценка, а не ранг.

Затова тук същите данни минават през стълбица от спецификации:

    1. обединена       yᵢ = βxᵢ + εᵢ
    2. + оператор      yᵢ = αₒ + βxᵢ + εᵢ
    3. + оператор×месец yᵢ = αₒₜ + βxᵢ + εᵢ

Всяка следваща поглъща повече смутители. Трета сравнява публикации от **една и
съща медия в един и същ месец** — размерът на канала и новинарската конюнктура
изчезват едновременно. Устойчивостта на коефициента през трите спецификации е
стандартният начин да се защити оценка без експеримент: ако β не мърда, докато
контролите се затягат, обяснението „това е просто разлика между медиите“ отпада.

    4. + тема          yᵢ = αₒₜ + γₖ + βxᵢ + εᵢ

Четвъртото стъпало е фиксиран ефект по **тема** — сравнение как една и съща
новина е рамкирана различно. Темата е верига от заглавия по `topics.py`, същата
като в S5, запазена по `item_id`. Два едновременни ефекта (оператор×месец и
тема) не се поглъщат с едно центриране, защото не са вложени един в друг;
центрирането се редува между двата до сходимост (алтерниращи проекции).

Опората на резултата остава третото стъпало: подборът на петнайсетте признака,
„устойчиви“ и метриката за хетерогенността се смятат по него, както досега.
Четвъртото стои до него като отделна колона и отделен брой — така се вижда кои
коефициенти оцеляват и **избора на тема**, без числата, върху които вече стъпва
текстът, да се разместят под краката му.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import viz
from ..pipeline import AnalysisData
from ..topics import ПРАГ, ПРОЗОРЕЦ_Ч, assign_topics
from .base import Experiment, ExperimentResult, Param


class FixedEffectsExperiment(Experiment):
    id = "E5"
    title = "Фиксирани ефекти: интерпретируеми коефициенти за вниманието"
    question = (
        "Какъв е приносът на всеки признак към вниманието при контрол за "
        "медията и момента, и устойчив ли е той през спецификациите?"
    )
    modalities = ("текст", "изображение", "метаданни")
    construct = "иконометрична оценка"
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
                "Обединеният режим смесва Facebook и YouTube, за които `t_valence` "
                "излиза с противоположен знак. За чисто твърдение пусни по платформа."
            ),
        ),
        Param(
            "control_format",
            "Контрол за формата на публикацията",
            "bool",
            default=True,
            help=(
                "Снимка, връзка и видео имат различна механика на ангажираност, а "
                "съставът им се различава крайно между медиите. Без този контрол "
                "текстовите коефициенти поемат част от разликата между форматите."
            ),
        ),
        Param(
            "target",
            "Целева променлива",
            "select",
            default="y_age_adjusted",
            options=["y_age_adjusted", "y_relative", "y_log_engagement"],
        ),
        Param(
            "top_features",
            "Колко признака в таблицата",
            "int",
            default=15,
            minimum=5,
            maximum=40,
            step=5,
            help="Подредени по абсолютна стойност на коефициента в най-строгата спецификация.",
        ),
        Param(
            "max_vif",
            "Таван на VIF",
            "float",
            default=10.0,
            minimum=2.0,
            maximum=100.0,
            step=1.0,
            help=(
                "Признаци над този фактор на инфлация се отстраняват един по един. "
                "Оценими са и при висок VIF, но грешките им са раздути и знакът "
                "става нестабилен — точно това правеше „брой знаци“ и „брой думи“ "
                "с противоположни знаци и почти еднаква величина."
            ),
        ),
        Param(
            "min_cell",
            "Минимум публикации в клетка оператор×месец",
            "int",
            default=30,
            minimum=10,
            maximum=200,
            step=10,
            help="Клетка с малко наблюдения не носи информация след центриране.",
        ),
        Param(
            "topic_effects",
            "Четвърто стъпало: фиксиран ефект по тема",
            "bool",
            default=True,
            help=(
                "Поглъща и темата (верига от заглавия, както в S5) заедно с "
                "оператор×месец. Първото пускане вгражда заглавията и строи "
                "веригите — около четвърт час; после се четат от кеша."
            ),
        ),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        options = self.resolve_params(params)
        frame = data.frame

        if options.get("platform", "всички") != "всички":
            frame = frame[frame["platform"] == options["platform"]]
        target = options["target"]

        if target not in frame.columns or frame[target].notna().sum() < 500:
            return self._no_engagement()

        features = [
            c for c in data.feature_columns
            if c in frame.columns and frame[c].notna().any()
        ]
        if not features:
            return self._insufficient("няма признаци за оценка")

        # `platform` се влачи само за разбивката по платформи — не участва в
        # регресията, но без нея проверката за разминаване на знаците е невъзможна.
        допълнителни = [
            c for c in ("content_format", "platform", "item_id", "title") if c in frame.columns
        ]
        work = frame[
            [target, "outlet_name", "published_at"] + features + допълнителни
        ].dropna(subset=[target])
        work = work.copy()
        work["оператор"] = work["outlet_name"].astype(str)
        work["месец"] = (
            pd.to_datetime(work["published_at"], utc=True)
            .dt.tz_convert(self.config.project.timezone)
            .dt.strftime("%Y-%m")
        )
        # Платформата е част от единицата, не подробност. Без нея публикациите
        # на една медия във Facebook и в YouTube за един месец падат в ЕДНА
        # клетка и получават един фиксиран ефект — тоест допуска се, че двете ѝ
        # присъствия имат обща основа. Те нямат: обяснимостта се различава почти
        # двойно (E1: 0.21 срещу 0.13), а `t_valence` е с противоположен знак.
        #
        # Проличаваше по това, че обединеното пускане даваше СЪЩИТЕ 468 клетки
        # като само-Facebook: имената на медиите се препокриват между платформите.
        if "platform" in work.columns and work["platform"].nunique() > 1:
            work["оператор"] = work["оператор"] + " @ " + work["platform"].astype(str)
        work["клетка"] = work["оператор"] + " · " + work["месец"]

        # Клетки с малко наблюдения се изключват: след центриране те допринасят
        # почти нула вариация, но раздуват броя погълнати параметри.
        sizes = work.groupby("клетка")["клетка"].transform("size")
        work = work[sizes >= options["min_cell"]]

        if len(work) < 1000 or work["оператор"].nunique() < 3:
            return self._insufficient(
                f"остават само {len(work)} наблюдения от "
                f"{work['оператор'].nunique()} оператора"
            )

        # Форматът на публикацията влиза като контрол, не като признак за
        # тълкуване. Причината е измерена: медианният дял от показванията е
        # 0.62% при връзките и 0.96% при снимките, а съставът се различава
        # крайно между медиите — Труд е 67% снимки, bTV е 96% връзки. Без него
        # коефициентите на текстовите признаци поемат част от разликата между
        # форматите и се четат като редакционен стил.
        #
        # Фиктивните променливи се влачат през същото центриране като всичко
        # останало, но не се докладват: те не отговарят на въпроса на
        # експеримента, а само пазят отговора от замърсяване.
        # Признаците за формат идват от конвейера (`FORMAT_FEATURES`) и вече са
        # в `features`. Тук се само ОТБЕЛЯЗВАТ като контроли: остават в модела,
        # но не се докладват и не се броят за устойчивост.
        #
        # Първоначално ги строях наново тук от `content_format` — резултатът
        # беше два комплекта фиктивни за едно и също, точно колинеарни помежду
        # си. Проличаваше само по това, че водещият коефициент стана формат.
        формат_колони = [c for c in features if c.startswith("f_format_")]
        if not options["control_format"]:
            features = [c for c in features if not c.startswith("f_format_")]
            формат_колони = []

        # Признаците се стандартизират, за да са коефициентите съпоставими
        # помежду си: иначе „брой знаци“ и „дял главни букви“ са в различни мащаби.
        matrix = work[features].astype(float)
        # Липсващите се запълват с медианата — иначе всеки признак, който го
        # няма на едната платформа, би изтрил цялата ѝ част от регресията.
        # Цената е, че при обединено пускане коефициентът на такъв признак се
        # оценява само от малцинството редове, където той наистина варира, и
        # въпреки това стои в общата таблица. Затова покритието се отчита.
        покритие = matrix.notna().mean()
        matrix = matrix.fillna(matrix.median())
        usable = [c for c in features if matrix[c].std() > 1e-9]
        matrix = (matrix[usable] - matrix[usable].mean()) / matrix[usable].std()

        # Наборът признаци е проектиран за дървета, които са безразлични към
        # линейни зависимости. Регресията не е: `t_valence` е точно
        # `t_positive − t_negative`, `t_lix` е функция на дължинните признаци, а
        # `t_curiosity_index` е линейна комбинация от съставките си. Оставени
        # вътре, те правят матрицата сингулярна и коефициентите безсмислени.
        matrix, dependent = _independent_columns(matrix)
        matrix, inflated = _prune_vif(matrix, float(options["max_vif"]))
        dropped = dependent + inflated
        if matrix.shape[1] < 2:
            return self._insufficient("след премахване на зависимостите остават под 2 признака")

        outcome = work[target].astype(float)

        specifications = [
            ("обединена", None),
            ("+ оператор", work["оператор"]),
            ("+ оператор×месец", work["клетка"]),
        ]

        estimates: dict[str, pd.DataFrame] = {}
        fit_rows: list[dict[str, object]] = []

        for label, groups in specifications:
            if groups is None:
                y, x, absorbed = outcome, matrix, 0
            else:
                y = outcome - outcome.groupby(groups.to_numpy()).transform("mean")
                x = matrix.apply(
                    lambda column: column - column.groupby(groups.to_numpy()).transform("mean")
                )
                absorbed = int(groups.nunique())

            result = _cluster_ols(y, x, work["оператор"], absorbed=absorbed)
            estimates[label] = result["coefficients"]
            fit_rows.append(
                {
                    "спецификация": label,
                    "погълнати ефекти": absorbed,
                    "наблюдения": len(y),
                    "R² (в рамките)": round(result["r2"], 4),
                }
            )

        # Опората е третото стъпало — по него са подборът, устойчивостта и
        # метриката за хетерогенността. Четвъртото се добавя ДО него по-долу.
        strictest = estimates["+ оператор×месец"]
        опора = fit_rows[-1]

        # --- 4. + тема ------------------------------------------------------
        # Оператор×месец и тема не са вложени (една тема минава през много
        # медии и понякога през два месеца), тъй че едно центриране не поглъща
        # двата ефекта. Центрирането се редува между групите до сходимост —
        # алтерниращи проекции; при тези размери стигат няколко обиколки.
        теми_бележка = ""
        теми_редове = 0
        if options["topic_effects"] and {"item_id", "title"} <= set(work.columns):
            теми = self._теми(work)
            if теми is not None:
                с_тема = теми.notna()
                размер_тема = теми.groupby(теми).transform("size")
                # Тема с една публикация се центрира до нула — не носи нищо, но
                # и не вреди. Отчита се колко наблюдения наистина участват.
                теми_редове = int(((размер_тема > 1) & с_тема).sum())
                маска = с_тема.to_numpy()
                y4, x4 = _demean_two_way(
                    outcome[маска], matrix[маска], work["клетка"][маска], теми[маска]
                )
                absorbed4 = int(work["клетка"][маска].nunique() + теми[маска].nunique())
                result4 = _cluster_ols(y4, x4, work["оператор"][маска], absorbed=absorbed4)
                estimates["+ тема"] = result4["coefficients"]
                fit_rows.append(
                    {
                        "спецификация": "+ тема",
                        "погълнати ефекти": absorbed4,
                        "наблюдения": int(маска.sum()),
                        "R² (в рамките)": round(result4["r2"], 4),
                    }
                )
                теми_бележка = (
                    f"Четвъртото стъпало поглъща и {теми[маска].nunique():,} теми "
                    f"(вериги от заглавия при близост ≥ {ПРАГ}, прозорец {ПРОЗОРЕЦ_Ч} ч). "
                    f"От {int(маска.sum()):,} наблюдения {теми_редове:,} са в тема с повече "
                    "от една публикация — само те носят вариация след центрирането; "
                    "останалите са първи и единствени по темата си."
                ).replace(",", " ")

        # Контролите за формата се изваждат ПРЕДИ подбора на най-силните.
        # Иначе се конкурират за местата и изтласкват истински признаци: при
        # първото пускане „фмт_photos“ и „фмт_videos“ влязоха в петнайсетте, а
        # „публикацията е снимка“ не е решение за когнитивно кодиране.
        е_контрол_ред = strictest.index.astype(str).str.startswith("f_format_")
        за_подбор = strictest[~е_контрол_ред]
        order = за_подбор["коефициент"].abs().sort_values(ascending=False).index
        chosen = list(order[: options["top_features"]])
        контроли_оценки = strictest[е_контрол_ред]

        ladder = pd.DataFrame({"признак": chosen})
        for label, table in estimates.items():
            ladder[f"β · {label}"] = table.loc[chosen, "коефициент"].round(4).to_numpy()
        ladder["ст. грешка"] = strictest.loc[chosen, "ст. грешка"].round(4).to_numpy()
        ladder["p"] = strictest.loc[chosen, "p"].to_numpy()

        # Устойчивост: колко се мени коефициентът, докато контролите се затягат.
        # Мери се спрямо ТРЕТОТО стъпало — четвъртото има своя колона по-долу.
        first, last = ladder["β · обединена"], ladder["β · + оператор×месец"]
        ladder["промяна спрямо обединената"] = (last - first).round(4)
        ladder["сменя знак"] = (np.sign(first) != np.sign(last)) & (last.abs() > 1e-6)
        if "β · + тема" in ladder.columns:
            с_тема_β = ladder["β · + тема"]
            ladder["сменя знак с тема"] = (np.sign(last) != np.sign(с_тема_β)) & (
                с_тема_β.abs() > 1e-6
            )

        за_тълкуване = ladder
        контроли_таблица = контроли_оценки

        stable = за_тълкуване[
            (~за_тълкуване["сменя знак"])
            & (
                за_тълкуване["промяна спрямо обединената"].abs()
                < за_тълкуване["β · обединена"].abs() * 0.5
            )
        ]

        tables = {
            "Стълбица от спецификации": за_тълкуване.round(4),
            "Качество на спецификациите": pd.DataFrame(fit_rows),
            "Пълни оценки (най-строга спецификация)": strictest.reset_index().round(4),
            "Колинеарност": _collinearity_report(matrix, dropped),
        }
        if not контроли_таблица.empty:
            tables["Контроли за формата (не се тълкуват)"] = (
                контроли_таблица.reset_index().round(4)
            )
        if формат_колони:
            notes_формат = (
                f"Форматът влиза като контрол чрез {len(формат_колони)} фиктивни "
                "променливи (снимка, връзка, видео, албум…). Те не се докладват като "
                "коефициенти: „публикацията е снимка“ не е решение за когнитивно "
                "кодиране. Задачата им е коефициентите на текстовите признаци да не "
                "поемат разликата между форматите и да се четат като редакционен стил."
            )
        else:
            notes_формат = None

        figures = {
            "Коефициенти при най-строгия контрол": viz.horizontal_bar(
                strictest.loc[chosen, "коефициент"],
                title="β в стандартни отклонения, при погълнати оператор×месец",
                x_label="β",
            )
        }

        outlets = int(work["оператор"].nunique())
        notes = list(data.notes)
        оскъдни = [
            f"{име} ({дял:.0%})"
            for име, дял in покритие.items()
            if дял < 0.5 and име in usable
        ]
        if оскъдни:
            notes.append(
                "⚠ Признаци, налични за под половината наблюдения в този разрез: "
                + ", ".join(оскъдни)
                + ". Липсващото е запълнено с медианата, тъй че коефициентът им "
                "идва от малцинството редове, където признакът варира. В общата "
                "таблица той изглежда като общ ефект — чете се само от разреза "
                "на платформата, в която признакът съществува."
            )

        if dependent:
            notes.append(
                f"Премахнати {len(dependent)} линейно зависими признака: "
                + ", ".join(dependent)
                + ". Те са точни комбинации от останалите (например `t_valence` е "
                "`t_positive − t_negative`) и правят матрицата сингулярна. Дърветата "
                "в E1/E2 работят с тях без проблем — регресията не може."
            )
        if inflated:
            notes.append(
                f"Отстранени {len(inflated)} признака с VIF над {options['max_vif']:.0f}: "
                + ", ".join(inflated[:8])
                + ("…" if len(inflated) > 8 else "")
                + ". Те са оценими, но силно припокриващи се — раздуват стандартните "
                "грешки и правят знака нестабилен."
            )
        notes.append(
            "Признаците са стандартизирани, затова коефициентът се чете като "
            "„промяна в целевата променлива в стандартни отклонения при едно "
            "стандартно отклонение промяна в признака“."
        )
        notes.append(
            f"Третата спецификация поглъща {опора['погълнати ефекти']} "
            "ефекта оператор×месец: сравняват се публикации от една и съща медия в "
            "един и същ месец. Размерът на канала и новинарската конюнктура отпадат "
            "едновременно."
        )
        notes.append(
            f"⚠ Стандартните грешки са клъстерирани по оператор, а операторите са "
            f"{outlets}. Клъстерираната инференция при под 30 клъстера е известна със "
            "занижени грешки — интервалите са ориентировъчни. Затова тежест носи "
            "устойчивостта на коефициента през спецификациите, не отделната p-стойност."
        )
        notes.append(
            "⚠ Фиксираните ефекти не са идентификация. Те премахват постоянните "
            "разлики между медиите и общите за месеца сътресения, но не и избора на "
            "тема: редакцията подбира формулировката заедно със самата новина. "
            + (
                "Четвъртото стъпало поглъща и темата — виж колоната „β · + тема“ и "
                "„сменя знак с тема“."
                if теми_бележка
                else "Четвъртото стъпало (фиксиран ефект по тема) е изключено в това пускане."
            )
        )
        if теми_бележка:
            notes.append(теми_бележка)

        оцелели_темата = (
            int((~за_тълкуване["сменя знак с тема"]).sum())
            if "сменя знак с тема" in за_тълкуване.columns
            else None
        )
        summary = (
            f"При погълнати оператор×месец ({опора['погълнати ефекти']} клетки, "
            f"{опора['наблюдения']:,} наблюдения) вътрешният R² е "
            f"{опора['R² (в рамките)']:.4f}; "
            f"{len(stable)} от {len(за_тълкуване)} коефициента остават устойчиви през "
            "трите спецификации"
            + (
                f", а {оцелели_темата} от {len(за_тълкуване)} пазят знака си и при погълната тема."
                if оцелели_темата is not None
                else "."
            )
        ).replace(",", " ")

        if notes_формат:
            notes.append(notes_формат)

        # Разбивка по платформи за най-силния коефициент. Не се разчита на това
        # някой да се сети да я поиска: `t_valence` вече излезе с противоположен
        # знак на двете платформи и това беше записано като любопитство, вместо
        # като дисквалификация на обединеното число.
        if options.get("platform", "всички") == "всички" and not stable.empty:
            водещ = stable.iloc[0]["признак"]

            def наклон(част):
                y = част[target].astype(float)
                x = част[водещ].astype(float)
                маска = y.notna() & x.notna()
                if маска.sum() < 200 or x[маска].std() < 1e-9:
                    return None
                центриран = x[маска] - x[маска].mean()
                return float(
                    np.dot(центриран, y[маска] - y[маска].mean())
                    / max(np.dot(центриран, центриран), 1e-12)
                )

            разбивка, предупреждения = self.разбивка_по_платформи(
                work, наклон, име=f"β · {водещ}"
            )
            if not разбивка.empty:
                tables[f"Водещият признак по платформи ({водещ})"] = разбивка
            notes.extend(предупреждения)

        return self._result(
            summary=summary,
            metrics={
                "наблюдения": float(опора["наблюдения"]),
                "погълнати клетки": float(опора["погълнати ефекти"]),
                "оператори (клъстери)": float(outlets),
                "R² в рамките": float(опора["R² (в рамките)"]),
                "устойчиви коефициенти": float(len(stable)),
                "сменящи знак": float(int(за_тълкуване["сменя знак"].sum())),
                "контроли за формата": float(len(формат_колони)),
                **(
                    {
                        "R² в рамките · + тема": float(fit_rows[-1]["R² (в рамките)"]),
                        "погълнати теми": float(
                            fit_rows[-1]["погълнати ефекти"] - опора["погълнати ефекти"]
                        ),
                        "наблюдения в повторена тема": float(теми_редове),
                        "пазят знака и при тема": float(оцелели_темата),
                    }
                    if оцелели_темата is not None
                    else {}
                ),
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )

    def _теми(self, work: pd.DataFrame) -> pd.Series | None:
        """Номер на тема за всеки ред, от общия кеш на `topics.py`.

        Неуспехът (без модел за вграждане, без заглавия) не спира експеримента —
        стълбицата остава на три стъпала и това се отбелязва в бележките.
        """
        try:
            теми = assign_topics(work, self.config, progress=lambda m: None)
        except (KeyError, FileNotFoundError, RuntimeError):
            return None
        if теми.notna().sum() < 1000:
            return None
        return теми


def _demean_two_way(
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


def _independent_columns(matrix: pd.DataFrame, tolerance: float = 1e-8):
    """Максимално подмножество линейно независими колони, чрез QR с пивотиране.

    Връща подрязаната матрица и имената на изхвърлените. Изборът кои да останат
    следва реда на пивотиране, тоест запазват се тези с най-голям принос към
    ранга — обикновено суровите признаци, а не съставните индекси.
    """
    from scipy.linalg import qr

    values = matrix.to_numpy(dtype=float)
    _, r, pivot = qr(values, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r))
    rank = int((diagonal > tolerance * diagonal[0]).sum()) if diagonal.size else 0

    keep = sorted(pivot[:rank])
    kept = [matrix.columns[i] for i in keep]
    dropped = [c for c in matrix.columns if c not in set(kept)]
    return matrix[kept], dropped



def _prune_vif(matrix: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, list[str]]:
    """Маха признаци с фактор на инфлация над прага, един по един.

    Отстранява се винаги най-лошият, после VIF се преизчислява: припокриването
    е взаимно и махането на един признак често сваля няколко други под прага.
    """
    columns = list(matrix.columns)
    removed: list[str] = []

    while len(columns) > 2:
        try:
            inverse = np.linalg.inv(np.corrcoef(matrix[columns].to_numpy(dtype=float), rowvar=False))
        except np.linalg.LinAlgError:
            break
        vif = pd.Series(np.diag(inverse), index=columns)
        worst = vif.idxmax()
        if vif[worst] <= threshold:
            break
        columns.remove(worst)
        removed.append(worst)

    return matrix[columns], removed

def _collinearity_report(matrix: pd.DataFrame, dropped: list[str]) -> pd.DataFrame:
    """Фактор на инфлация на дисперсията за задържаните признаци.

    VIF над 10 е обичайният праг за тревога: коефициентът е оценим, но
    стандартната му грешка е раздута и знакът му става нестабилен.
    """
    values = matrix.to_numpy(dtype=float)
    rows: list[dict[str, object]] = []
    try:
        inverse = np.linalg.inv(np.corrcoef(values, rowvar=False))
        for name, vif in zip(matrix.columns, np.diag(inverse)):
            rows.append({"признак": name, "VIF": round(float(vif), 2),
                         "състояние": "задържан"})
    except np.linalg.LinAlgError:
        for name in matrix.columns:
            rows.append({"признак": name, "VIF": float("nan"), "състояние": "задържан"})

    for name in dropped:
        rows.append({"признак": name, "VIF": float("inf"), "състояние": "линейно зависим"})

    table = pd.DataFrame(rows)
    return table.sort_values("VIF", ascending=False).reset_index(drop=True)

def _cluster_ols(y: pd.Series, x: pd.DataFrame, clusters: pd.Series, *, absorbed: int = 0) -> dict:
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
