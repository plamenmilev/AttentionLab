"""S9 — Състав или поведение: проверка на агрегираните трендове.

Изследователски въпрос: когато общата месечна крива се движи, това промяна в
начина на писане ли е, или само разместване на дяловете между медиите?

Въпросът не е педантичен. В този корпус общата негативност в уеб не показва
никакъв тренд (p ≈ 0.6), докато десет от четиринайсет медии я увеличават, шест
от тях значимо. Причината е, че БТА — единствената със спад — утроява дела си
за периода и претегля обратно всички останали. Твърдението „негативността не се
променя“ би било подкрепено с висока p-стойност и би било невярно.

Методът е разлагане по смяна на дяловете (shift-share). Общата средна за месец
`t` е претеглена сума:

    M(t) = Σᵢ wᵢ(t) · xᵢ(t)

където `xᵢ(t)` е средното на медия `i`, а `wᵢ(t)` — делът ѝ в обема. Оттук се
строят две насрещни серии:

    поведенческа:  Σᵢ w̄ᵢ · xᵢ(t)   — дяловете замразени, медиите се променят
    съставова:     Σᵢ x̄ᵢ · wᵢ(t)   — медиите замразени, дяловете се променят

Наклоните им се събират до общия (с точност до взаимодействието). Ако
съставовата част носи по-голямата половина, общата крива описва промяна в
това коя медия публикува, а не в това как пише която и да е от тях.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import viz
from ..pipeline import AnalysisData, construct_scores
from ..stats import adjust_p_values
from .base import Experiment, ExperimentResult, Param


class CompositionExperiment(Experiment):
    id = "S9"
    title = "Състав или поведение: проверка на агрегираните трендове"
    question = (
        "Отразяват ли общите тенденции промяна в начина на писане, "
        "или само разместване на дяловете между медиите?"
    )
    modalities = ("текст", "изображение")
    construct = "валидност на агрегата"
    platform_scope = "кросплатформен"

    params = (
        Param(
            "platform",
            "Платформа",
            "select",
            default="всички",
            options=["всички", "web", "facebook", "youtube", "facebook (Content Library)"],
            help="Разлагането се прави поотделно за всяка платформа: смесването "
                 "им би добавило трети източник на разместване. „всички“ ги "
                 "обхожда една по една и слива резултатите в обща таблица.",
        ),
        Param(
            "min_months",
            "Минимум месеци на медия",
            "int",
            default=18,
            minimum=6,
            maximum=60,
            step=6,
            help="Медия с къса история внася скокове в дяловете, които не са промяна.",
        ),
        Param(
            "min_rows",
            "Минимум записи в клетка (медия × месец)",
            "int",
            default=30,
            minimum=10,
            maximum=200,
            step=10,
            help="Под този праг месечното средно на медията е шум.",
        ),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        options = self.resolve_params(params)
        frame = data.frame

        wanted = options["platform"]
        available = [p for p in ("web", "facebook", "youtube")
                     if (frame["platform"] == p).sum() >= 500]
        platforms = available if wanted == "всички" else [wanted]
        platforms = [p for p in platforms if (frame["platform"] == p).sum() >= 500]

        # Content Library не е платформа в таблицата, а отделен източник за
        # същата платформа: там данните никога не напускат средата на Meta и
        # локално разполагаме само с месечните средни по медия. Те обаче са
        # точно това, което разлагането изисква.
        external = wanted in ("всички", EXTERNAL_SOURCE)

        if not platforms and not external:
            return self._insufficient(
                f"платформа „{wanted}“ няма достатъчно записи за разлагане"
            )

        scores_all = construct_scores(data)

        parts: list[dict] = []
        skipped: list[str] = []
        for platform in platforms:
            outcome = self._decompose(frame, scores_all, platform, options)
            if isinstance(outcome, str):
                skipped.append(f"{platform}: {outcome}")
                continue
            parts.append(outcome)

        if external:
            outcome = self._decompose_external(options)
            if isinstance(outcome, str):
                skipped.append(f"{EXTERNAL_SOURCE}: {outcome}")
            else:
                parts.append(outcome)

        if not parts:
            return self._insufficient("; ".join(skipped) or "няма оценима платформа")

        decomposition = pd.concat([p["decomposition"] for p in parts], ignore_index=True)
        decomposition["p (коригирано)"] = adjust_p_values(
            decomposition["p (общ)"], self.config.stats.multiple_testing
        )
        shift = pd.concat([p["shift"] for p in parts], ignore_index=True)
        shares = pd.concat([p["shares"] for p in parts], ignore_index=True)

        tables = {
            "Разлагане на тренда": decomposition.round(4),
            "Промяна в дяловете": shift.round(2),
            "Дялове по месеци, %": shares.round(2),
        }

        figures: dict[str, object] = {}
        for part in parts:
            platform = part["platform"]
            long_form = part["decomposition"].melt(
                id_vars="конструкт",
                value_vars=["поведенчески", "съставов"],
                var_name="източник",
                value_name="SD/година",
            )
            figures[f"Поведение срещу състав ({platform})"] = viz.bar(
                long_form, "конструкт", "SD/година",
                title=f"Разлагане на годишния наклон — {platform}",
            )
            figures[f"Разместване на дяловете ({platform})"] = viz.horizontal_bar(
                part["shift"].set_index("медия")["промяна, пр. пункта"],
                title=f"Промяна в дела от обема — {platform}",
                x_label="пр. пункта",
            )
            # Съпоставката се показва за конструкта с най-голямо разминаване:
            # там разликата между двете криви се вижда, вместо да се твърди.
            worst = part["decomposition"].reindex(
                (part["decomposition"]["общ наклон (SD/год)"]
                 - part["decomposition"]["поведенчески"]).abs()
                .sort_values(ascending=False).index
            ).iloc[0]["конструкт"]
            comparison = part["series"][worst].melt(
                id_vars="месец", var_name="серия", value_name="z-стойност"
            )
            figures[f"Обща крива срещу замразени дялове — {worst} ({platform})"] = viz.line(
                comparison, "месец", "z-стойност", color="серия",
                title=f"{worst} в {platform}: какво остава, ако дяловете не се менят",
            )

        flipped = decomposition[decomposition["съставът обръща посоката"]]
        dominated = decomposition[decomposition["дял на състава"] > 0.5]

        notes = list(data.notes)
        notes.append(
            "Разлагането е описателно, не причинно: то показва каква част от "
            "движението на общата крива идва от разместване на дяловете, а не "
            "защо дяловете се разместват."
        )
        notes.append(
            "Общата крива не е „грешна“ — тя описва какво вижда средният "
            "читател. Поведенческата описва как пише средната медия. Двете са "
            "различни въпроси и в текста трябва да се разграничават явно."
        )
        if not flipped.empty:
            pairs = [f"{r['конструкт']} ({r['платформа']})" for _, r in flipped.iterrows()]
            notes.append(
                "Съставът обръща посоката при: " + ", ".join(pairs)
                + " — за тях общият наклон не бива да се цитира сам."
            )
        for message in skipped:
            notes.append("Пропусната платформа — " + message)

        if not flipped.empty:
            summary = (
                f"При {len(flipped)} от {len(decomposition)} двойки конструкт/платформа "
                "съставът обръща посоката на общата крива; "
                f"при {len(dominated)} носи над половината от наклона."
            )
        elif not dominated.empty:
            summary = (
                f"При {len(dominated)} от {len(decomposition)} двойки "
                "конструкт/платформа над половината от наклона идва от "
                "разместване на дяловете."
            )
        else:
            summary = (
                f"При всички {len(decomposition)} двойки общият наклон следва "
                "поведението на медиите; съставът не го изкривява."
            )

        return self._result(
            summary=summary,
            metrics={
                "платформи": float(len(parts)),
                "проверени двойки": float(len(decomposition)),
                "конструкти с обърната посока": float(len(flipped)),
                "конструкти с преобладаващ състав": float(len(dominated)),
                "най-голямо разместване (пр. пункта)": float(
                    shift["промяна, пр. пункта"].abs().max()
                ),
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )

    def _decompose(
        self,
        frame: pd.DataFrame,
        scores_all: pd.DataFrame,
        platform: str,
        options: dict,
    ) -> dict | str:
        """Разлагането за една платформа; при невъзможност — причината като текст."""
        mask = frame["platform"] == platform
        scores = scores_all.loc[mask]
        subset = frame.loc[mask]

        constructs = [c for c in scores.columns if scores[c].notna().any()]
        if not constructs:
            return "нито един конструкт няма стойности"

        # Форматира се направо в низ: `to_period` върху часова зона предупреждава,
        # че я изхвърля, а тук тя вече е приложена.
        month = (
            pd.to_datetime(subset["published_at"], utc=True)
            .dt.tz_convert(self.config.project.timezone)
            .dt.strftime("%Y-%m")
        )

        work = scores[constructs].copy()
        work["месец"] = month.to_numpy()
        work["медия"] = subset["outlet_name"].astype(str).to_numpy()

        sizes = work.groupby(["медия", "месец"]).size()
        # Медии с къса история се изключват: техните дялове скачат от нула,
        # а такъв скок е поява в корпуса, не промяна в поведението.
        months_per_outlet = sizes[sizes >= options["min_rows"]].groupby(level=0).size()
        keep = months_per_outlet[months_per_outlet >= options["min_months"]].index
        if len(keep) < 2:
            return (
                f"само {len(keep)} медии имат ≥{options['min_months']} месеца — "
                "разлагането изисква поне две"
            )

        work = work[work["медия"].isin(keep)]
        sizes = work.groupby(["медия", "месец"]).size()
        counts = sizes.unstack(level=0).fillna(0.0).sort_index()
        weights = counts.div(counts.sum(axis=1), axis=0)

        return _decompose_cells(
            platform=platform,
            counts=counts,
            levels_by_construct={
                construct: (
                    work.groupby(["медия", "месец"])[construct]
                    .mean()
                    .unstack(level=0)
                    .reindex(index=counts.index, columns=counts.columns)
                )
                for construct in constructs
            },
            sizes=sizes,
            min_rows=options["min_rows"],
        )


    def _decompose_external(self, options: dict) -> dict | str:
        """Разлагане върху агрегатите, внесени от Meta Content Library.

        Тук няма редове за прегрупиране: средните по медия и месец идват
        готови от средата, където са изчислени. Математиката е същата, само
        входът е друг — затова минава през същата функция.
        """
        from ..facebook_import import EXPERIMENT_ID

        folder = self.config.paths.resolved("tables")
        runs = sorted(folder.glob(f"{EXPERIMENT_ID}_*"), reverse=True)
        table = None
        for run in runs:
            # По префикс, не по точно име: веднъж заглавието на секцията понесе
            # уговорка („без 1 клетки под 30“) и файлът се преименува — а точното
            # име тихо върна предишното пускане на F1. Взима се само от
            # най-новото пускане, което изобщо има таблицата.
            candidates = sorted(run.glob("динамика_по_медия_и_месец*.csv"))
            if candidates:
                table = pd.read_csv(candidates[0], encoding="utf-8-sig")
                break
        if table is None:
            return (
                "няма внесена таблица — пусни "
                "`facebook_import.import_results()` след изнасяне от VRE"
            )

        if not {"страница", "месец", "n"} <= set(table.columns):
            return "внесената таблица няма очакваните колони"

        counts = (
            table.pivot(index="месец", columns="страница", values="n")
            .fillna(0.0)
            .sort_index()
        )
        constructs = [
            c for c in table.columns
            if c not in ("страница", "месец", "n") and table[c].notna().any()
        ]
        if not constructs:
            return "внесената таблица няма конструкти"

        levels = {
            EXTERNAL_CONSTRUCT_NAMES.get(c, c): table.pivot(
                index="месец", columns="страница", values=c
            ).reindex(index=counts.index, columns=counts.columns)
            for c in constructs
        }
        sizes = table.set_index(["страница", "месец"])["n"]

        return _decompose_cells(
            platform=EXTERNAL_SOURCE,
            counts=counts,
            levels_by_construct=levels,
            sizes=sizes,
            min_rows=options["min_rows"],
        )

#: Ноутбукът във VRE ползва по-кратки имена на конструктите. Привеждат се към
#: локалните, за да стоят на един ред в общата таблица.
EXTERNAL_CONSTRUCT_NAMES = {
    "натоварване": "когнитивно натоварване",
    "възбуда": "емоционална възбуда",
}

#: Как се нарича източникът в таблиците и фигурите.
EXTERNAL_SOURCE = "facebook (Content Library)"


def _decompose_cells(
    *,
    platform: str,
    counts: pd.DataFrame,
    levels_by_construct: dict[str, pd.DataFrame],
    sizes: pd.Series,
    min_rows: int,
) -> dict | str:
    """Разлагането по смяна на дяловете, независимо откъде идват клетките.

    Входът е винаги един и същ: брой записи и средна стойност за всяка двойка
    медия × месец. Дали са пресметнати тук, или донесени наготово от чужда
    среда, не променя сметката — и точно затова двата пътя не бива да имат
    отделни реализации.
    """
    weights = counts.div(counts.sum(axis=1), axis=0)
    size_matrix = sizes.unstack(level=0).reindex(
        index=counts.index, columns=counts.columns
    ).fillna(0)

    rows: list[dict[str, object]] = []
    series: dict[str, pd.DataFrame] = {}

    for construct, levels in levels_by_construct.items():
        levels = levels.reindex(index=counts.index, columns=counts.columns)
        # Клетка под прага не носи оценка; заместваме я със средното на
        # медията, за да не изтрие целия месец от разлагането.
        levels = levels.mask(size_matrix < min_rows)
        levels = levels.fillna(levels.mean())
        if levels.isna().all().all():
            continue

        mean_weights, mean_levels = weights.mean(), levels.mean()
        total = (weights * levels).sum(axis=1)
        behaviour = (levels * mean_weights).sum(axis=1)
        composition = (weights * mean_levels).sum(axis=1)

        slope_total = _slope_per_year(total.to_numpy())
        slope_behaviour = _slope_per_year(behaviour.to_numpy())
        slope_composition = _slope_per_year(composition.to_numpy())

        magnitude = abs(slope_behaviour["наклон"]) + abs(slope_composition["наклон"])
        share = (
            abs(slope_composition["наклон"]) / magnitude if magnitude > 0 else float("nan")
        )
        # Обръщане: съставът не просто отслабва поведението, а сменя знака,
        # който общата крива показва.
        flipped = bool(
            np.isfinite(slope_total["наклон"])
            and np.isfinite(slope_behaviour["наклон"])
            and np.sign(slope_total["наклон"]) != np.sign(slope_behaviour["наклон"])
            and abs(slope_behaviour["наклон"]) > 1e-6
        )

        rows.append(
            {
                "платформа": platform,
                "конструкт": construct,
                "общ наклон (SD/год)": slope_total["наклон"],
                "p (общ)": slope_total["p"],
                "поведенчески": slope_behaviour["наклон"],
                "p (поведенчески)": slope_behaviour["p"],
                "съставов": slope_composition["наклон"],
                "дял на състава": share,
                "съставът обръща посоката": flipped,
            }
        )
        series[construct] = pd.DataFrame(
            {"месец": total.index, "обща": total.to_numpy(),
             "при замразени дялове": behaviour.to_numpy()}
        )

    if not rows:
        return "нито един конструкт не даде оценима серия"

    share_frame = weights * 100
    edge = min(6, max(1, len(share_frame) // 6))
    shift = pd.DataFrame(
        {
            "платформа": platform,
            "медия": share_frame.columns,
            "дял в началото, %": share_frame.iloc[:edge].mean().to_numpy(),
            "дял в края, %": share_frame.iloc[-edge:].mean().to_numpy(),
        }
    )
    shift["промяна, пр. пункта"] = shift["дял в края, %"] - shift["дял в началото, %"]
    shift = shift.sort_values("промяна, пр. пункта", ascending=False)

    shares = share_frame.reset_index()
    shares.insert(0, "платформа", platform)

    return {
        "platform": platform,
        "decomposition": pd.DataFrame(rows),
        "shift": shift,
        "shares": shares,
        "series": series,
    }


def _slope_per_year(values: np.ndarray) -> dict[str, float]:
    """OLS наклон с Newey–West грешки — както в S2, за сравнимост."""
    import statsmodels.api as sm

    values = np.asarray(values, dtype=float)
    mask = np.isfinite(values)
    values = values[mask]
    if values.size < 6:
        return {"наклон": float("nan"), "p": float("nan")}

    design = sm.add_constant(np.arange(values.size, dtype=float))
    fit = sm.OLS(values, design).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
    return {"наклон": float(fit.params[1] * 12.0), "p": float(fit.pvalues[1])}
