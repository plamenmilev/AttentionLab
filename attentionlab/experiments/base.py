"""Обща рамка за експериментите.

Всеки експеримент е клас с еднакъв интерфейс: описва параметрите си, получава
аналитичната таблица и връща метрики, таблици и фигури. Така уеб интерфейсът,
изнасянето на резултати и повторяемостта се пишат веднъж, а не за всеки
експеримент поотделно.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

from ..config import Config, get_config
from ..pipeline import AnalysisData


def брой(value: float | int) -> str:
    """Цяло число с интервал за хилядите: 49 443, не 49,443.

    Ползва се в бележките. Бележката е изречение и запетаите в него са
    пунктуация — форматира се числото, не текстът около него. Прилагането на
    ``.replace(",", " ")`` върху цялата бележка изтри запетаите в 22 бележки на
    E5 и E6 (Д-2 от сверката на 15.09.2026).
    """
    return f"{int(value):,}".replace(",", " ")

ParamKind = Literal["int", "float", "bool", "select", "multiselect", "text"]


@dataclass(frozen=True)
class Param:
    """Описание на един настройваем параметър — уеб интерфейсът го рисува сам."""

    name: str
    label: str
    kind: ParamKind
    default: Any
    options: list[Any] = field(default_factory=list)
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    help: str = ""


@dataclass
class ExperimentResult:
    """Всичко, което един пуснат експеримент произвежда."""

    experiment_id: str
    title: str

    #: Разрез, когато експериментът се пуска няколко пъти — напр. по платформа.
    #: Влиза в името на папката: без него пусканията са неразличими и всяка
    #: следваща проверка взима наслуки последното по време.
    variant: str = ""
    summary: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)

    def metrics_frame(self) -> pd.DataFrame:
        if not self.metrics:
            return pd.DataFrame()
        return pd.DataFrame(
            [(k, round(v, 4) if isinstance(v, float) else v) for k, v in self.metrics.items()],
            columns=["метрика", "стойност"],
        )


class Experiment(ABC):
    """Базов клас. Наследниците дефинират `id`, `title`, `question` и `run`."""

    id: str = ""
    title: str = ""
    question: str = ""
    modalities: tuple[str, ...] = ()
    construct: str = ""
    requires: tuple[str, ...] = ()  # напр. ("embeddings",), ("images",), ("claude",)

    #: Отношението на експеримента към платформите. Не е украса за интерфейса:
    #: от него зависи дали обединено число изобщо е смислено.
    #:
    #: * `"една платформа"` — въпросът е за една платформа; обединяване няма смисъл.
    #: * `"кросплатформен"` — сравнението МЕЖДУ платформите Е въпросът.
    #: * `"платформата е вътре"` — данните от няколко платформи се обединяват, но
    #:   платформата вече участва в самия анализ: или като измерение на разбивката
    #:   (S1 отчита профил по платформа), или като част от единицата на анализ
    #:   (S6 работи с двойки медия×платформа). Тук няма единично число, което да
    #:   смесва противоположни ефекти, тъй че обединяването е предметът, не риск.
    #: * `"обединен"` — въпросът не е за платформи, данните се смесват, и
    #:   резултатът е **едно число за всички**. **Тук живее опасността.**
    #: * `"по платформи"` — въпросът се задава поотделно във всяка платформа и
    #:   обединено число няма смисъл (S8: разпознава ли се медията по почерка си
    #:   *вътре* в платформа — обединено моделът би познавал платформата).
    #:   Пускачът го обхожда по платформи, без „всички“, и всяко пускане носи
    #:   варианта си; консолидацията не очаква „родител“ без вариант.
    #:
    #: Разликата между последните две не е стилистична. Списък с изключения по
    #: име („всички обединени освен S1 и S6“) би живял в пускача и би остарял
    #: тихо; декларацията стои при самия експеримент и се чете заедно с него.
    #:
    #: Facebook и YouTube дават противоположни резултати по валентност (E5) и по
    #: асиметрия на негативността (E4: −0.049 срещу +0.169). Обединено число
    #: върху тях е претеглена средна от два противоположни ефекта и не описва
    #: нито едната платформа. Всеки път това беше видимо в данните и всеки път
    #: го подминавах — три пъти, преди да стане очевидно.
    #:
    #: Затова обединените експерименти минават през `разбивка_по_платформи`,
    #: която смята величината и поотделно и вдига предупреждение при разминаване
    #: на знаците. Разбивката не зависи от това дали някой се е сетил да я поиска.
    platform_scope: str = "обединен"

    #: Параметри, показвани в интерфейса.
    params: tuple[Param, ...] = ()

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or get_config()

    def default_params(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.params}

    def resolve_params(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        values = self.default_params()
        values.update(overrides or {})
        return values

    @abstractmethod
    def run(self, data: AnalysisData, **params: Any) -> ExperimentResult:
        """Изпълнява експеримента върху подадената аналитична таблица."""

    # -- помощни ---------------------------------------------------------

    def _result(self, **kwargs: Any) -> ExperimentResult:
        return ExperimentResult(experiment_id=self.id, title=self.title, **kwargs)

    def _insufficient(self, reason: str) -> ExperimentResult:
        """Единен начин да се откаже изпълнение, без да се хвърля изключение."""
        return self._result(
            summary=f"Експериментът не може да се изпълни: {reason}",
            notes=[reason],
        )

    def разбивка_по_платформи(
        self,
        frame,
        величина,
        *,
        име: str = "величина",
        min_rows: int = 200,
    ) -> tuple[Any, list[str]]:
        """Смята `величина` за всяка платформа поотделно и проверява знаците.

        `величина` получава подтаблица и връща число (или None, ако не може).
        Връща таблица по платформи и списък бележки — празен, ако всичко е наред.

        Смисълът е да превърне „забравих да погледна разбивката“ в невъзможно
        състояние: при разминаване на знаците бележката излиза сама и влиза в
        експорта заедно с числото, което тя дисквалифицира.
        """
        import numpy as np
        import pandas as pd

        редове = []
        for платформа, част in frame.groupby("platform", dropna=False):
            if len(част) < min_rows:
                continue
            стойност = величина(част)
            if стойност is None or not np.isfinite(стойност):
                continue
            редове.append({"платформа": str(платформа), "наблюдения": len(част),
                           име: round(float(стойност), 4)})

        if len(редове) < 2:
            return pd.DataFrame(редове), []

        таблица = pd.DataFrame(редове)
        знаци = {int(np.sign(x)) for x in таблица[име] if abs(x) > 1e-9}
        бележки: list[str] = []
        if len(знаци) > 1:
            части = "; ".join(
                f"{r['платформа']} {r[име]:+.4f}" for _, r in таблица.iterrows()
            )
            бележки.append(
                f"⚠ „{име}“ е с **различен знак по платформи**: {части}. "
                "Обединената стойност е претеглена средна от противоположни ефекти "
                "и не описва нито едната платформа — цитира се по платформи, не общо."
            )
        return таблица, бележки

    def _needs_engagement(self, data: AnalysisData) -> ExperimentResult | None:
        """Отказва изпълнение, ако в корпуса няма измерена ангажираност.

        Връща `None`, когато всичко е наред — така проверката е един ред в
        началото на `run()`.
        """
        if data.has_engagement:
            return None
        return self._insufficient(
            "в корпуса няма метрики за ангажираност (гледания, реакции, коментари, "
            "споделяния). Този експеримент моделира получено внимание и без зависима "
            "променлива е безпредметен. Наличните данни описват предлагането на "
            "внимание — виж експериментите, които не изискват метрики."
        )
