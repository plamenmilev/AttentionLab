"""S5 — Насищане, жизнен цикъл и лидерство по теми.

Изследователски въпрос: колко от публикуваното е ново и колко е повторение на
вече присъстваща в потока тема; коя медия задава темите и коя ги следва?

В икономика на вниманието повторението е стратегия: темата се преработва, докато
носи внимание. Тук се измерва без нужда от метрики — самата структура на потока
показва кое е ново, кое е ехо и колко живее една тема.

Темата се определя емпирично, чрез семантична близост в плъзгащ времеви прозорец,
а не чрез предварителен списък от рубрики.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import viz
from ..embeddings import TextEmbedder
from ..loaders import load_window
from ..pipeline import AnalysisData
from ..stats import describe_group_differences
from ..timeutils import epoch_seconds
from .base import Experiment, ExperimentResult, Param


class TopicDynamicsExperiment(Experiment):
    id = "S5"
    title = "Насищане, жизнен цикъл и лидерство по теми"
    question = (
        "Каква част от потока е нова и каква е повторение; коя медия задава "
        "темите и коя ги следва?"
    )
    modalities = ("текст",)
    construct = "хабитуация и стадност"
    platform_scope = "една платформа"
    requires = ("embeddings",)

    params = (
        Param(
            "platform",
            "Платформа",
            "select",
            default="web",
            options=["web", "facebook", "youtube"],
            help="Анализът е в рамките на една платформа — потоците не са съизмерими.",
        ),
        Param(
            "window_hours",
            "Прозорец на потока (часове)",
            "int",
            default=48,
            minimum=6,
            maximum=168,
            step=6,
        ),
        Param(
            "similarity_threshold",
            "Праг за „същата тема“",
            "float",
            default=0.80,
            minimum=0.4,
            maximum=0.99,
            step=0.01,
            help=(
                "Калибриран срещу нулево разпределение (`attentionlab.calibration`): "
                "само 0.01% от случайно подбраните двойки заглавия достигат 0.80, "
                "а 99.9-ият им квантил е 0.67. По-ниски прагове навлизат в "
                "случайното и сливат несвързани теми."
            ),
        ),
        Param(
            "duplicate_threshold",
            "Праг за „практически дубликат“",
            "float",
            default=0.97,
            minimum=0.9,
            maximum=1.0,
            step=0.01,
            help="Отчита се отделно: синдикираното съдържание не е повторение на тема.",
        ),
        Param(
            "months_back",
            "Период назад (месеци)",
            "int",
            default=3,
            minimum=1,
            maximum=24,
            help=(
                "Анализът се прави върху пълния поток за този период, а не върху "
                "глобалната извадка — иначе веригите от теми се разпадат."
            ),
        ),
        Param(
            "max_items",
            "Таван на записите",
            "int",
            default=200000,
            minimum=2000,
            maximum=200000,
            step=1000,
            help=(
                "Кодирането на CPU е около 370 заглавия в секунда и се кешира. Веригите "
                "от теми са редки събития — колкото по-плътен е потокът, толкова "
                "по-надеждни са жизненият цикъл и лидерството."
            ),
        ),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        options = self.resolve_params(params)

        # Нарочно се заобикаля глобалната извадка: този експеримент мери
        # структурата на потока, а разреденият поток няма същата структура.
        try:
            frame = load_window(
                options["platform"], self.config, months_back=int(options["months_back"])
            )
        except (KeyError, FileNotFoundError) as exc:
            return self._insufficient(str(exc))

        frame = frame.dropna(subset=["published_at", "title"])
        if len(frame) < 500:
            return self._insufficient(
                f"платформа „{options['platform']}“ има само {len(frame)} годни записа "
                f"за последните {options['months_back']} месеца"
            )

        truncated = False
        if len(frame) > options["max_items"]:
            # Отрязва се от началото, за да остане непрекъснат период.
            frame = frame.tail(int(options["max_items"]))
            truncated = True
        frame = frame.reset_index(drop=True)

        try:
            embedder = TextEmbedder(self.config)
            vectors = embedder.encode(frame["title"].astype(str).tolist())
        except RuntimeError as exc:
            return self._insufficient(str(exc))

        analysis = _topic_chains(
            vectors,
            frame["published_at"].to_numpy(),
            frame["outlet_name"].astype(str).to_numpy(),
            window_hours=int(options["window_hours"]),
            threshold=float(options["similarity_threshold"]),
        )
        frame = frame.assign(**analysis)

        # Практическите дубликати се отделят: препубликуван агенционен текст не е
        # „повторение на тема“, а синдикация, и смесването им би изкривило всичко.
        frame["дубликат"] = frame["новост"] <= (1.0 - float(options["duplicate_threshold"]))

        # --- 1. Ново срещу повторение по медии -------------------------
        by_outlet = (
            frame.groupby("outlet_name")
            .agg(
                записи=("item_id", "size"),
                дял_нови=("е_нова_тема", "mean"),
                дял_дубликати=("дубликат", "mean"),
                дял_собствено_ехо=("следва_себе_си", "mean"),
                медианно_закъснение_ч=("закъснение_ч", "median"),
            )
            .round(3)
            .sort_values("дял_нови", ascending=False)
            .reset_index()
            .rename(columns={"outlet_name": "медия"})
        )

        # --- 2. Жизнен цикъл на темите ---------------------------------
        chains = (
            frame[frame["тема"] >= 0]
            .groupby("тема")
            .agg(
                публикации=("item_id", "size"),
                медии=("outlet_name", "nunique"),
                живот_ч=("отместване_ч", "max"),
            )
        )
        # Животът се мери само за темите, които изобщо са били подхванати повторно —
        # иначе медианата е нула просто защото повечето публикации остават сами.
        recurring = chains[chains["публикации"] > 1]
        lifetime = float(recurring["живот_ч"].median()) if not recurring.empty else float("nan")

        lifecycle = pd.DataFrame(
            [
                {"показател": "теми с поне 2 публикации", "стойност": int(len(recurring))},
                {"показател": "среден брой публикации на тема", "стойност": round(float(chains["публикации"].mean()), 2)},
                {"показател": "медианен живот на повторена тема (часове)", "стойност": round(lifetime, 2)},
                {"показател": "най-дълго живяла тема (часове)", "стойност": round(float(chains["живот_ч"].max()), 1)},
                {"показател": "теми, подети от повече от една медия", "стойност": int((chains["медии"] > 1).sum())},
                {"показател": "дял нови публикации", "стойност": round(float(frame["е_нова_тема"].mean()), 3)},
                {"показател": "дял практически дубликати", "стойност": round(float(frame["дубликат"].mean()), 3)},
            ]
        )

        tables: dict[str, pd.DataFrame] = {
            "Ново срещу повторение по медии": by_outlet,
            "Жизнен цикъл на темите": lifecycle,
        }

        # --- 3. Лидерство: кой публикува пръв --------------------------
        multi = chains[chains["медии"] > 1].index
        if len(multi) >= 20:
            leaders = frame[frame["тема"].isin(multi)]
            first = leaders.loc[leaders.groupby("тема")["published_at"].idxmin()]
            leadership = (
                first["outlet_name"].value_counts(normalize=True).rename("дял пръв").round(3)
            )
            participation = (
                leaders.groupby("outlet_name")["тема"].nunique().rename("участия в теми")
            )
            leadership_table = (
                pd.concat([leadership, participation], axis=1)
                .fillna(0)
                .sort_values("дял пръв", ascending=False)
                .reset_index(names="медия")
            )
            tables["Лидерство по теми"] = leadership_table

        figures: dict[str, object] = {
            "Дял нови публикации": viz.horizontal_bar(
                by_outlet.set_index("медия")["дял_нови"],
                title="Дял на публикациите, които въвеждат нова тема",
                x_label="дял",
            ),
            "Разпределение на новостта": viz.distribution(
                frame["новост"].rename("новост (1 − близост)"),
                title="Колко различно е всяко заглавие от скорошните",
            ),
        }
        counts = chains["публикации"].clip(upper=15).value_counts().sort_index()
        size_distribution = pd.DataFrame(
            {"публикации в темата": counts.index.astype(int), "брой теми": counts.to_numpy()}
        )
        figures["Размер на темите"] = viz.bar(
            size_distribution, "публикации в темата", "брой теми",
            title="Колко публикации събира една тема",
        )

        start, end = frame["published_at"].min(), frame["published_at"].max()
        size = f"{len(frame):,}".replace(",", " ")
        notes = [
            f"Работи се върху **пълния** поток за периода {start:%Y-%m-%d} — "
            f"{end:%Y-%m-%d} ({size} записа), а не върху глобалната извадка: "
            "разреденият поток руши веригите от теми."
        ]
        if truncated:
            notes.append(
                f"Периодът е скъсен до последните {options['max_items']} записа "
                "заради тавана — увеличи го или намали месеците назад."
            )
        notes.append(
            f"Тема = верига от заглавия с косинусова близост ≥ "
            f"{options['similarity_threshold']:.2f} в рамките на "
            f"{options['window_hours']} часа (провайдър: {self.config.embeddings.provider})."
        )
        new_share = float(frame["е_нова_тема"].mean())
        if new_share > 0.95:
            notes.append(
                "Над 95% от публикациите се броят за нови — прагът е твърде висок "
                "и практически нищо не се разпознава като повторение."
            )
        elif new_share < 0.15:
            notes.append(
                "Под 15% нови публикации — прагът вероятно е твърде нисък и "
                "несвързани теми се сливат в една верига."
            )

        if frame["outlet_name"].nunique() <= 6:
            differences = describe_group_differences(
                frame, "новост", "outlet_name",
                n_permutations=min(self.config.stats.n_permutations, 500),
                alpha=self.config.stats.alpha,
                correction=self.config.stats.multiple_testing,
                seed=self.config.project.random_seed,
            )
            if not differences.empty:
                tables["Сравнение на новостта между медиите"] = differences

        return self._result(
            summary=(
                f"{new_share:.1%} от публикациите въвеждат нова тема; "
                f"медианният живот на повторена тема е {lifetime:.1f} часа, "
                f"а {int((chains['медии'] > 1).sum())} теми са подети от повече от една медия."
            ),
            metrics={
                "дял нови": new_share,
                "дял дубликати": float(frame["дубликат"].mean()),
                "медианен живот на повторена тема (ч)": lifetime,
                "среден размер на тема": float(chains["публикации"].mean()),
                "анализирани записи": float(len(frame)),
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )


def _topic_chains(
    vectors: np.ndarray,
    timestamps: np.ndarray,
    outlets: np.ndarray,
    *,
    window_hours: int,
    threshold: float,
) -> dict[str, np.ndarray]:
    """Свързва всяка публикация с най-близката ѝ предшественичка в прозореца.

    Обхожда потока веднъж, като поддържа плъзгащ прозорец — така сложността е
    линейна по броя публикации и квадратична само в рамките на един прозорец.
    Всяка верига получава номер на тема, наследен от първата си публикация.
    """
    n = len(vectors)
    novelty = np.ones(n, dtype=float)
    is_new = np.ones(n, dtype=bool)
    topic = np.full(n, -1, dtype=np.int64)
    lag_hours = np.full(n, np.nan, dtype=float)
    offset_hours = np.zeros(n, dtype=float)
    follows_self = np.zeros(n, dtype=bool)

    times = epoch_seconds(timestamps)
    window_seconds = window_hours * 3600.0

    next_topic = 0
    topic_start = {}
    start = 0

    for i in range(n):
        while times[i] - times[start] > window_seconds:
            start += 1

        if i > start:
            similarities = vectors[start:i] @ vectors[i]
            best = int(np.argmax(similarities))
            best_score = float(similarities[best])
            novelty[i] = 1.0 - best_score

            if best_score >= threshold:
                parent = start + best
                is_new[i] = False
                topic[i] = topic[parent]
                lag_hours[i] = (times[i] - times[parent]) / 3600.0
                offset_hours[i] = (times[i] - topic_start[topic[i]]) / 3600.0
                follows_self[i] = outlets[i] == outlets[parent]

        if is_new[i]:
            topic[i] = next_topic
            topic_start[next_topic] = times[i]
            next_topic += 1

    return {
        "новост": novelty,
        "е_нова_тема": is_new,
        "тема": topic,
        "закъснение_ч": lag_hours,
        "отместване_ч": offset_hours,
        "следва_себе_си": follows_self,
    }
