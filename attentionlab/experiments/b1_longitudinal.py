"""B1 — Лонгитюден TF-IDF и ентропиен анализ на уеб заглавията.

Съответства на B1 от пътната карта: проверява подхипотезата
за усложняване на текстовите рамки и засилване на когнитивните стимулатори.

Три независими мерки, за да не виси изводът на една:

1. **TF-IDF по години** — кои термини набират тежест и кои я губят.
2. **Лексикална ентропия** — свива ли се речникът, или се разнообразява.
3. **Сензационни маркери** — расте ли делът на заглавията с кликбейт лексика.

Ентропията е нормализирана: суровата расте с размера на речника, а годините
имат различен брой публикации и без нормализация не са сравними.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import viz
from ..loaders import load_window
from ..nlp import lexical_stats, normalized_entropy, preprocess
from ..pipeline import AnalysisData
from ..timeutils import study_year, study_year_label
from .base import Experiment, ExperimentResult, Param

# Сензационни маркери — основи, търсени в оригиналното заглавие (не в лемите),
# защото ГЛАВНИТЕ БУКВИ са част от сигнала.
SENSATIONAL_MARKERS = [
    "шок", "потрес", "скандал", "ужас", "разкри", "сензац", "невероятн",
    "смая", "изумител", "апокалип", "кошмар", "трагед", "паник", "хаос",
    "взрив", "експлоз", "край на", "вижте", "гледайте", "внимание",
    "извънредн", "спешн", "последн минут", "не пропускайте", "ето защо",
    "ето как", "истинат за", "тайнат", "какво се случи",
]


class LongitudinalExperiment(Experiment):
    id = "B1"
    title = "Лонгитюден TF-IDF и ентропиен анализ по години"
    question = (
        "Усложняват ли се текстовите рамки във времето и засилват ли се "
        "когнитивните стимулатори в заглавията?"
    )
    modalities = ("текст",)
    construct = "усложняване на рамките"
    platform_scope = "една платформа"

    params = (
        Param(
            "platform",
            "Платформа",
            "select",
            default="web",
            options=["web", "facebook", "youtube"],
            help="Само уеб корпусът покрива пълните пет години.",
        ),
        Param(
            "top_terms",
            "Брой термини с най-голям ръст",
            "int",
            default=50,
            minimum=10,
            maximum=200,
            step=10,
        ),
        Param(
            "max_per_year",
            "Таван на записите за година",
            "int",
            default=570000,
            minimum=5000,
            maximum=800000,
            step=10000,
            help=(
                "Изравнява годините — иначе TF-IDF отразява обема, не езика. Затова "
                "таванът НЕ се маха, а се вдига до най-малката пълна година: 2021/22 "
                "има 572 843 записа. Това е максималното балансирано ползване на "
                "корпуса."
            ),
        ),
        Param("min_df", "Минимум документи за термин", "int", default=20, minimum=2, maximum=500, step=2),
        Param("by_outlet", "Добави разрез по медии", "bool", default=True),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        from sklearn.feature_extraction.text import TfidfVectorizer

        options = self.resolve_params(params)

        try:
            frame = load_window(options["platform"], self.config, months_back=600)
        except (KeyError, FileNotFoundError) as exc:
            return self._insufficient(str(exc))

        frame = frame.dropna(subset=["title", "published_at"])
        local = pd.to_datetime(frame["published_at"], utc=True).dt.tz_convert(
            self.config.project.timezone
        )

        # Годината тече от юли до юни (виж `timeutils.study_year`). Календарното
        # групиране правеше две половин години в двата края на регресията:
        # наклонът излизаше −0.0034 вместо −0.0028, а класациите по TF-IDF
        # сравняваха допълващи се полугодия. Половинките диктуваха и тавана
        # (261 145), тъй че изхвърляха близо половината корпус.
        frame["година"] = study_year(local)
        frame["период"] = [study_year_label(y) for y in frame["година"]]

        # Непълна година изкривява всяко сравнение. При групиране юли–юни това
        # хваща само евентуални остатъци извън периода на събиране.
        counts = frame["година"].value_counts().sort_index()
        complete = counts[counts >= counts.max() * 0.3].index
        frame = frame[frame["година"].isin(complete)]

        years = sorted(frame["година"].unique())
        if len(years) < 3:
            return self._insufficient(
                f"само {len(years)} пълни години — трендът не е оценим"
            )

        # Изравняване на годините. Задължително е за TTR и ентропията: и двете
        # зависят пряко от размера на извадката, тъй че при неравни години
        # просто не са сравними.
        #
        # За TF-IDF НЕ е нужно и това е проверено, а не предположено: годишното
        # тегло е средно по документите в годината, а средното не зависи от броя
        # им; IDF пък е един и същ множител за всички години на даден термин.
        # Сравнението „изравнени (2 850 000) срещу целия корпус (3 479 977)“
        # дава съвпадение 50/50 в топ-50 и за ръста, и за спада — разликата са
        # две съседни разменени места. Затова таванът се прилага веднъж, за
        # всички мерки, вместо да се вадят две извадки за един и същ резултат.
        cap = int(options["max_per_year"])
        seed = self.config.project.random_seed
        balanced = pd.concat(
            [
                group.sample(min(len(group), cap), random_state=seed)
                for _, group in frame.groupby("година")
            ],
            ignore_index=True,
        )

        titles = balanced["title"].astype(str).tolist()
        documents = [preprocess(title) for title in titles]
        balanced = balanced.assign(_леми=[" ".join(d) for d in documents])

        # --- 1. Ентропия и лексикален профил по години -----------------
        yearly_rows = []
        for year, group in balanced.groupby("година"):
            docs = [d.split() for d in group["_леми"]]
            stats = lexical_stats(docs)
            marker_share = float(
                group["title"].astype(str).str.lower().str.contains(
                    "|".join(SENSATIONAL_MARKERS), regex=True
                ).mean()
            )
            yearly_rows.append(
                {
                    "година": int(year),
                    # Без този стълб „2021“ се чете като календарната 2021.
                    "период": study_year_label(year),
                    "заглавия": int(stats["документи"]),
                    "средна дължина": round(stats["средна дължина"], 3),
                    "различни леми": int(stats["различни леми"]),
                    "type-token ratio": round(stats["type-token ratio"], 4),
                    "нормализирана ентропия": round(normalized_entropy(docs), 4),
                    "дял сензационни": round(marker_share, 4),
                }
            )
        yearly = pd.DataFrame(yearly_rows)

        # --- 1б. Същото, но изравнено по ТОКЕНИ ------------------------
        # Изравняването по брой заглавия не изравнява речника: заглавията
        # стават по-дълги (+0.23 токена на година), тъй че при еднакъв брой
        # заглавия по-новите години носят с 15% повече токени. TTR = типове /
        # токени пада механично, когато знаменателят расте по-бързо от
        # числителя — това е закон на Хийпс, не обедняване на речника.
        #
        # Затова се смята втора серия при общ бюджет от токени: всяка година
        # дава толкова заглавия, колкото да достигне бюджета на най-бедната.
        # Ако спадът оцелее там, той е реален.
        изравнени = _по_равен_бюджет_токени(balanced, seed=seed)

        # --- 2. TF-IDF по години и ръст на теглата ---------------------
        vectorizer = TfidfVectorizer(
            min_df=int(options["min_df"]), max_features=40_000, token_pattern=r"\S+"
        )
        matrix = vectorizer.fit_transform(balanced["_леми"])
        terms = np.array(vectorizer.get_feature_names_out())

        weights = {}
        for year in years:
            mask = (balanced["година"] == year).to_numpy()
            if mask.sum() == 0:
                continue
            weights[int(year)] = np.asarray(matrix[mask].mean(axis=0)).ravel()

        weight_frame = pd.DataFrame(weights, index=terms)
        first, last = min(weight_frame.columns), max(weight_frame.columns)

        growth = pd.DataFrame(
            {
                "термин": weight_frame.index,
                f"тегло {first}": weight_frame[first].to_numpy(),
                f"тегло {last}": weight_frame[last].to_numpy(),
            }
        )
        growth["промяна"] = growth[f"тегло {last}"] - growth[f"тегло {first}"]
        growth["относителна промяна"] = growth["промяна"] / (
            growth[f"тегло {first}"] + 1e-9
        )

        top_n = int(options["top_terms"])
        rising = growth.nlargest(top_n, "промяна").reset_index(drop=True)
        falling = growth.nsmallest(top_n, "промяна").reset_index(drop=True)

        tables: dict[str, pd.DataFrame] = {
            "Профил по години": yearly,
            f"Термини с най-голям ръст (топ {top_n})": rising.round(6),
            f"Термини с най-голям спад (топ {top_n})": falling.round(6),
        }

        if not изравнени.empty:
            tables["Профил при изравнени токени"] = изравнени

        # --- 3. Трендове на самите показатели --------------------------
        trend_rows = []
        серии: list[tuple[str, pd.DataFrame, str]] = [
            (c, yearly, c)
            for c in ["средна дължина", "type-token ratio", "нормализирана ентропия", "дял сензационни"]
        ]
        if not изравнени.empty:
            серии += [
                ("type-token ratio", изравнени, "type-token ratio (изравнени токени)"),
                ("различни леми", изравнени, "различни леми (изравнени токени)"),
            ]
        for column, източник, етикет in серии:
            slope, p_value, r2 = _linear_trend(
                източник["година"].to_numpy(), източник[column].to_numpy()
            )
            trend_rows.append(
                {
                    "показател": етикет,
                    "промяна за година": round(slope, 6),
                    "p": p_value,
                    "R²": round(r2, 4),
                    "посока": "нагоре" if slope > 0 else "надолу",
                }
            )
        trends = pd.DataFrame(trend_rows)
        tables["Трендове"] = trends

        figures: dict[str, object] = {
            "Ентропия по години": viz.line(
                yearly, "година", "нормализирана ентропия",
                title="Разнообразие на речника",
            ),
            "Сензационни маркери": viz.line(
                yearly, "година", "дял сензационни",
                title="Дял на заглавията със сензационна лексика",
            ),
            "Средна дължина": viz.line(
                yearly, "година", "средна дължина",
                title="Средна дължина на заглавието (леми)",
            ),
            "Най-растящи термини": viz.horizontal_bar(
                rising.head(25).set_index("термин")["промяна"],
                title=f"Ръст в TF-IDF теглото, {first} → {last}",
                x_label="промяна в теглото",
            ),
        }

        notes = [
            f"Годините са изравнени до най-много {cap} заглавия — иначе TF-IDF би "
            "отразявал обема на публикуване, а не езика.",
            "Ентропията е нормализирана спрямо максимално възможната за същия "
            "брой типове: суровата расте с размера на речника и годините не биха "
            "били сравними.",
            f"Сензационните маркери са {len(SENSATIONAL_MARKERS)} основи, търсени в "
            "оригиналното заглавие, не в лемите — главните букви са част от сигнала.",
            "⚠ Термините с най-голямо движение в TF-IDF отразяват преди всичко "
            "**смяна на дневния ред** (пандемия → война, вътрешна политика → "
            "геополитика), а не промяна в рамкирането. Не ги представяй като "
            "доказателство за усложняване на рамките — за това служат "
            "показателите в „Профил по години“ и „Трендове“, които са независими "
            "от темата.",
        ]

        # Сравнението между двете изравнявания е самото заключение за речника,
        # затова излиза като бележка, а не се чете от две съседни колони.
        суров = trends[trends["показател"] == "type-token ratio"]
        изравнен = trends[trends["показател"] == "type-token ratio (изравнени токени)"]
        if not суров.empty and not изравнен.empty:
            с, и = суров.iloc[0], изравнен.iloc[0]
            ако_значим = с["p"] < 0.05 and и["p"] >= 0.05
            notes.append(
                ("⚠ " if ако_значим else "")
                + f"TTR при изравнени заглавия: {с['промяна за година']:+.5f} "
                f"на година (p = {с['p']:.4f}); при изравнени **токени**: "
                f"{и['промяна за година']:+.5f} (p = {и['p']:.4f}). "
                + (
                    "Спадът не оцелява изравняването по токени. Изравняването по "
                    "брой заглавия не изравнява речника, защото заглавията се "
                    "удължават: същият брой заглавия носи повече токени, а TTR "
                    "пада механично, когато знаменателят расте по-бързо от "
                    "числителя. Броят различни леми е по-надеждният показател."
                    if ако_значим
                    else "Двете изравнявания дават един и същ отговор."
                )
            )

        if len(years) < 5:
            notes.append(
                f"Налични са {len(years)} пълни години вместо пет — частично "
                "покритите години са изключени."
            )

        # --- 4. По медии ------------------------------------------------
        if options["by_outlet"]:
            outlet_rows = []
            for (outlet, year), group in balanced.groupby(["outlet_name", "година"]):
                if len(group) < 200:
                    continue
                docs = [d.split() for d in group["_леми"]]
                outlet_rows.append(
                    {
                        "медия": outlet,
                        "година": int(year),
                        "нормализирана ентропия": round(normalized_entropy(docs), 4),
                        "дял сензационни": round(
                            float(
                                group["title"].astype(str).str.lower().str.contains(
                                    "|".join(SENSATIONAL_MARKERS), regex=True
                                ).mean()
                            ),
                            4,
                        ),
                    }
                )
            if outlet_rows:
                by_outlet = pd.DataFrame(outlet_rows)
                tables["По медии и години"] = by_outlet
                figures["Сензационност по медии"] = viz.line(
                    by_outlet, "година", "дял сензационни", color="медия",
                    title="Дял сензационни заглавия по медия",
                )

        notes.append(
            "Годината тече от юли до юни, а не по календар: корпусът обхваща точно "
            f"пет такива години. „{first}“ значи 07.{first} — 06.{first + 1}. "
            "По календар същите 60 месеца дават шест кошници, две от които са "
            "половинки в двата края на регресията — там наклонът на сензационната "
            "лексика излиза −0.0034 вместо −0.0028. За TF-IDF ефектът е по-голям: "
            "сравнението между първата и последната година ставаше между "
            "допълващи се полугодия, тъй че самите имена на месеците излизаха "
            "като най-движещи се термини (април и март „растяха“, септември и "
            "октомври „спадаха“). При пълни години сезонността се съкращава."
        )

        sensational = trends[trends["показател"] == "дял сензационни"].iloc[0]
        entropy_trend = trends[trends["показател"] == "нормализирана ентропия"].iloc[0]

        return self._result(
            summary=(
                f"Върху {len(years)} години юли–юни ({first}/{str(first + 1)[2:]} — "
                f"{last}/{str(last + 1)[2:]}): сензационната лексика "
                f"се променя с {sensational['промяна за година']:+.4f} за година "
                f"(p = {sensational['p']:.4f}), а лексикалната ентропия — с "
                f"{entropy_trend['промяна за година']:+.4f} (p = {entropy_trend['p']:.4f})."
            ),
            metrics={
                "години": float(len(years)),
                "анализирани заглавия": float(len(balanced)),
                "термини": float(len(terms)),
                "тренд сензационност": float(sensational["промяна за година"]),
                "тренд ентропия": float(entropy_trend["промяна за година"]),
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )


def _по_равен_бюджет_токени(
    balanced: pd.DataFrame, *, seed: int, повторения: int = 5
) -> pd.DataFrame:
    """Лексикален профил на всяка година при един и същ брой токени.

    Бюджетът е токените на най-бедната година. Всяка година се разбърква и се
    трупат заглавия, докато бюджетът се изчерпи; понеже изборът е случаен,
    процедурата се повтаря с няколко семена и се отчита средното със стандартно
    отклонение — иначе разликата между години може да е разликата между две
    разбърквания.
    """
    import numpy as np

    групи = {int(година): част["_леми"].tolist() for година, част in balanced.groupby("година")}
    if len(групи) < 3:
        return pd.DataFrame()

    налични = {г: sum(len(d.split()) for d in док) for г, док in групи.items()}
    бюджет = min(налични.values())

    редове = []
    for година, документи in групи.items():
        типове_по_семе, заглавия_по_семе = [], []
        for отместване in range(повторения):
            rng = np.random.default_rng(seed + отместване)
            редица = rng.permutation(len(документи))
            типове: set[str] = set()
            токени = 0
            брой = 0
            for индекс in редица:
                if токени >= бюджет:
                    break
                думи = документи[индекс].split()
                типове.update(думи)
                токени += len(думи)
                брой += 1
            типове_по_семе.append(len(типове))
            заглавия_по_семе.append(брой)
        средно_типове = float(np.mean(типове_по_семе))
        редове.append(
            {
                "година": година,
                "период": study_year_label(година),
                "токени (бюджет)": int(бюджет),
                "заглавия за бюджета": int(np.mean(заглавия_по_семе)),
                "различни леми": round(средно_типове, 1),
                "ст. откл. между семената": round(float(np.std(типове_по_семе)), 1),
                "type-token ratio": round(средно_типове / бюджет, 5),
            }
        )
    return pd.DataFrame(редове).sort_values("година").reset_index(drop=True)


def _linear_trend(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Наклон, p-стойност и R² на проста линейна регресия."""
    from scipy import stats as sp_stats

    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return float("nan"), float("nan"), float("nan")
    result = sp_stats.linregress(x[mask], y[mask])
    return float(result.slope), float(result.pvalue), float(result.rvalue**2)
