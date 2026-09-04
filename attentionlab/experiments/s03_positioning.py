"""S3 — Позициониране на медиите в пространството на стратегиите за внимание.

Изследователски въпрос: групират ли се медиите в различими стратегически
профили и съвпадат ли тези групи с обичайните представи (обществени срещу
таблоидни срещу агенции)?

Класификацията тук е емпирична, а не репутационна: медиите се подреждат по това
как **опаковат** съдържанието си, а не по това как ги наричат. Затова изводът е
проверим — може да излезе, че „сериозна“ медия стои до таблоид.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import viz
from ..pipeline import AnalysisData, construct_scores, construct_scores_frame
from ..stats import bootstrap_ci
from .base import Experiment, ExperimentResult, Param


class PositioningExperiment(Experiment):
    id = "S3"
    title = "Позициониране на медиите"
    question = (
        "Групират ли се медиите в различими профили по стратегиите си за "
        "привличане на внимание?"
    )
    modalities = ("текст", "изображение")
    construct = "стратегическо позициониране"
    platform_scope = "една платформа"

    params = (
        Param(
            "platform",
            "Платформа",
            "select",
            default="web",
            options=["web", "facebook", "youtube", "всички"],
        ),
        Param(
            "reference",
            "Спрямо какво се стандартизира",
            "select",
            default="разреза",
            options=["разреза", "целия корпус"],
            help=(
                "Конструктните индекси са z-стойности и нулата им е нечие средно. "
                "„Разреза“ значи средното на анализирания срез (по подразбиране), "
                "„целия корпус“ — средното на всички платформи заедно."
            ),
        ),
        Param(
            "unit",
            "Единица на анализа",
            "select",
            default="медия",
            options=["медия", "медия × платформа"],
            help="Второто показва дали една медия сменя профила си между платформите.",
        ),
        Param(
            "clusters",
            "Брой клъстери (0 = автоматично)",
            "int",
            default=0,
            minimum=0,
            maximum=8,
            help="При 0 се избира по силует.",
        ),
        Param("min_items", "Минимум записи на единица", "int", default=300, minimum=50, maximum=5000, step=50),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        from sklearn.metrics import silhouette_score

        options = self.resolve_params(params)
        frame = data.frame

        # Редът на двете стъпки е решение, не подробност. Стандартизацията
        # преди филтрирането прави нулата зависима от състава на ЦЕЛИЯ корпус:
        # при добавянето на Евроком във Facebook уеб профилите се разместиха с
        # до 0.011 SD, без нищо в уеб да се е променило. Малко, но не и нула —
        # а експериментът е обявен за „една платформа“ и числата му се цитират
        # като профил на уеб. Затова по подразбиране референцията е разрезът.
        ако_разрез = options["reference"] == "разреза"
        if not ако_разрез:
            scores = construct_scores(data)

        if options["platform"] != "всички":
            mask = (frame["platform"] == options["platform"]).to_numpy()
            frame = frame.loc[mask]
            if not ако_разрез:
                scores = scores.loc[mask]

        if ако_разрез:
            scores = construct_scores_frame(frame, data.feature_columns)

        if scores.empty:
            return self._insufficient("не може да се сглоби нито един конструктен индекс")

        key = (
            frame["outlet_name"].astype(str)
            if options["unit"] == "медия"
            else frame["outlet_name"].astype(str) + " · " + frame["platform"].astype(str)
        )

        work = scores.copy()
        work["_unit"] = key.to_numpy()

        sizes = work.groupby("_unit").size()
        keep = sizes[sizes >= options["min_items"]].index
        work = work[work["_unit"].isin(keep)]

        if work["_unit"].nunique() < 4:
            return self._insufficient(
                f"остават само {work['_unit'].nunique()} единици с достатъчно записи"
            )

        profile = work.groupby("_unit").mean(numeric_only=True)
        profile = profile.dropna(axis=1, how="all")
        constructs = list(profile.columns)
        matrix = profile.fillna(profile.mean()).to_numpy()

        # --- избор на брой клъстери -----------------------------------
        seed = self.config.project.random_seed
        chosen = int(options["clusters"])
        silhouettes = []
        if chosen == 0:
            for k in range(2, min(7, len(profile))):
                labels = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(matrix)
                silhouettes.append((k, float(silhouette_score(matrix, labels))))
            chosen = max(silhouettes, key=lambda pair: pair[1])[0] if silhouettes else 2

        labels = KMeans(n_clusters=chosen, n_init=20, random_state=seed).fit_predict(matrix)
        profile = profile.assign(клъстер=labels + 1)

        # --- индекс на таблоидност ------------------------------------
        # Съставен от конструктите, които литературата свързва с таблоидизация.
        #
        # „Въпросна рамка“ нарочно не участва, макар да е сигнал за любопитство:
        # въпросителното заглавие е и стандартният формат на обяснителната
        # журналистика. Включено, то извеждаше DW на второ място по таблоидност
        # при почти нулево недоизказване. Тук влиза само „подмамване“.
        tabloid_parts = [
            c for c in ["подмамване", "негативност", "емоционална възбуда", "забележимост"]
            if c in constructs
        ]
        if tabloid_parts:
            profile["индекс на таблоидност"] = profile[tabloid_parts].mean(axis=1).round(3)

        # --- проекция в две измерения ---------------------------------
        pca = PCA(n_components=2, random_state=seed)
        coordinates = pca.fit_transform(matrix)
        projection = pd.DataFrame(
            {
                "единица": profile.index,
                "PC1": coordinates[:, 0].round(3),
                "PC2": coordinates[:, 1].round(3),
                "клъстер": (labels + 1).astype(str),
            }
        )

        loadings = pd.DataFrame(
            pca.components_.T, index=constructs, columns=["PC1", "PC2"]
        ).round(3)

        tables: dict[str, pd.DataFrame] = {
            "Профил на единиците": profile.round(3).reset_index().rename(
                columns={"_unit": "единица"}
            ),
            "Приноси на конструктите (PCA)": loadings.reset_index(names="конструкт"),
        }
        if silhouettes:
            tables["Избор на брой клъстери"] = pd.DataFrame(
                silhouettes, columns=["клъстери", "силует"]
            ).round(4)

        if "индекс на таблоидност" in profile:
            ranking = (
                profile[["индекс на таблоидност", "клъстер"]]
                .sort_values("индекс на таблоидност", ascending=False)
                .reset_index()
                .rename(columns={"_unit": "единица"})
            )
            tables["Класация по таблоидност"] = ranking

        figures: dict[str, object] = {}
        import plotly.express as px

        figure = px.scatter(
            projection, x="PC1", y="PC2", color="клъстер", text="единица"
        )
        figure.update_traces(textposition="top center", marker=dict(size=12))
        figures["Карта на позиционирането"] = viz.style(
            figure,
            title=(
                f"PC1 обяснява {pca.explained_variance_ratio_[0]:.0%}, "
                f"PC2 — {pca.explained_variance_ratio_[1]:.0%} от вариацията"
            ),
            x="PC1",
            y="PC2",
        )
        figures["Профили по конструкти"] = viz.heatmap(
            profile[constructs].round(3), title="Средни z-стойности по единица"
        )
        if "индекс на таблоидност" in profile:
            figures["Индекс на таблоидност"] = viz.horizontal_bar(
                profile["индекс на таблоидност"],
                title="Съставен индекс на таблоидност",
                x_label="z-стойност",
            )

        notes = list(data.notes)
        notes.append(
            "Индексът на таблоидност е съставен от подмамване, негативност, "
            "възбуда и забележимост. Той описва форма, не съдържание или качество. "
            "„Въпросна рамка“ нарочно не участва — виж коментара при съставянето му."
        )
        separation = float(silhouette_score(matrix, labels)) if chosen > 1 else float("nan")

        # Единичен клъстер вдига силуета изкуствено: няма вътрешно разсейване, от
        # което да се дели разстоянието до съседа. Без тази бележка високата
        # стойност се чете като „намерени са две групи“, а тя означава обратното —
        # един отклонител и една маса.
        sizes = pd.Series(labels).value_counts()
        if (sizes == 1).any():
            singletons = [
                str(profile.index[labels == lab][0]) for lab in sizes[sizes == 1].index
            ]
            notes.append(
                f"⚠ Силует {separation:.2f}, но {len(singletons)} клъстер(а) съдържа(т) "
                f"по една единица ({', '.join(singletons)}). Високият силует идва от "
                "изолирането на отклонител, не от намирането на групи — не се цитира "
                "като доказателство за разделение по тип."
            )
        if np.isfinite(separation) and separation < 0.25:
            notes.append(
                f"Силует {separation:.2f} — клъстерите са слабо отделени. "
                "Медиите вероятно образуват континуум, а не отделни групи; "
                "класацията по индекс е по-честното представяне от клъстерите."
            )

        spread = None
        if "индекс на таблоидност" in profile:
            spread = bootstrap_ci(
                profile["индекс на таблоидност"].to_numpy(),
                statistic=lambda values: float(np.ptp(values)),
                n_bootstrap=self.config.stats.n_bootstrap,
                seed=seed,
            )

        return self._result(
            summary=(
                f"{len(profile)} единици в {chosen} клъстера (силует {separation:.2f}). "
                + (
                    f"Разликата между най-таблоидната и най-сдържаната медия е "
                    f"{spread.value:.2f} SD [{spread.ci_low:.2f}; {spread.ci_high:.2f}]."
                    if spread
                    else ""
                )
            ),
            metrics={
                "единици": float(len(profile)),
                "клъстери": float(chosen),
                "силует": separation,
                "обяснена вариация PC1+PC2": float(pca.explained_variance_ratio_[:2].sum()),
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )
