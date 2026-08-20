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
