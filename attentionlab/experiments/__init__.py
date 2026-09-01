"""Регистър на експериментите.

Три групи:

* **A1, A2, B1, B2, C1, C2** — експериментите от първоначалния план на изследването.
* **S1–S10** — за **предлагането** на внимание: работят и без метрики за
  ангажираност, върху заглавия, метаданни и thumbnail-и.
* **E1–E7** — за **полученото** внимание. Изискват метрики (гледания, реакции,
  коментари) и се отказват с обяснение, докато такива липсват.

Добавянето на нов експеримент изисква нов клас и един ред в `_REGISTRY`.
"""

from __future__ import annotations

from ..config import Config
from .base import Experiment, ExperimentResult, Param

# --- по първоначалния план на изследването -----------------------------
from .a1_preprocessing import PreprocessingExperiment
from .a2_matching import MatchingExperiment
from .b1_longitudinal import LongitudinalExperiment
from .b2_divergence import DivergenceExperiment
from .c1_dissonance import DissonanceExperiment
from .c2_capital import CognitiveCapitalExperiment

# --- предлагане на внимание -------------------------------------------
from .s01_descriptive import DescriptiveExperiment
from .s02_escalation import EscalationExperiment
from .s03_positioning import PositioningExperiment
from .s04_crossplatform import CrossPlatformExperiment
from .s05_topics import TopicDynamicsExperiment
from .s06_rhythm import RhythmExperiment
from .s07_crossmodal import CrossModalExperiment
from .s08_modality import ModalityInformativenessExperiment
from .s09_composition import CompositionExperiment
from .s10_panel import SupplyPanelExperiment

# --- получено внимание (изискват метрики) ------------------------------
from .e02_prediction import PredictionExperiment
from .e03_ablation import AblationExperiment
from .e04_cognitive_load import CognitiveLoadExperiment
from .e05_affect_curiosity import AffectCuriosityExperiment
from .e06_fixed_effects import FixedEffectsExperiment
from .e08_mediation import MediationExperiment
from .e09_returns import VolumeReturnsExperiment

#: Експериментите от първоначалния план на изследването (A1, A2, B1, B2, C1, C2).
ROADMAP: tuple[type[Experiment], ...] = (
    PreprocessingExperiment,
    MatchingExperiment,
    LongitudinalExperiment,
    DivergenceExperiment,
    DissonanceExperiment,
    CognitiveCapitalExperiment,
)

SUPPLY_SIDE: tuple[type[Experiment], ...] = (
    DescriptiveExperiment,
    EscalationExperiment,
    PositioningExperiment,
    CrossPlatformExperiment,
    TopicDynamicsExperiment,
    RhythmExperiment,
    CrossModalExperiment,
    ModalityInformativenessExperiment,
    CompositionExperiment,
    SupplyPanelExperiment,
)

ENGAGEMENT_BASED: tuple[type[Experiment], ...] = (
    PredictionExperiment,
    AblationExperiment,
    CognitiveLoadExperiment,
    AffectCuriosityExperiment,
    FixedEffectsExperiment,
    MediationExperiment,
    VolumeReturnsExperiment,
)

_REGISTRY: tuple[type[Experiment], ...] = ROADMAP + SUPPLY_SIDE + ENGAGEMENT_BASED


def all_experiments(config: Config | None = None) -> list[Experiment]:
    """Инстанции на всички регистрирани експерименти, в реда от плана."""
    return [cls(config) for cls in _REGISTRY]


def supply_side(config: Config | None = None) -> list[Experiment]:
    """Само експериментите, изпълними без метрики за ангажираност."""
    return [cls(config) for cls in SUPPLY_SIDE]


def get_experiment(experiment_id: str, config: Config | None = None) -> Experiment:
    for cls in _REGISTRY:
        if cls.id.lower() == experiment_id.lower():
            return cls(config)
    known = ", ".join(cls.id for cls in _REGISTRY)
    raise KeyError(f"няма експеримент '{experiment_id}'; налични: {known}")


def catalogue() -> list[dict[str, str]]:
    """Табличен преглед на плана — ползва се на началната страница."""
    return [
        {
            "№": cls.id,
            "група": (
                "пътна карта"
                if cls in ROADMAP
                else "предлагане" if cls in SUPPLY_SIDE else "получено внимание"
            ),
            "експеримент": cls.title,
            "изследователски въпрос": cls.question,
            "модалности": ", ".join(cls.modalities),
            "конструкт": cls.construct,
            # Обхватът по платформи стои в каталога, защото от него зависи дали
            # обединеното число изобщо е смислено — а това е първото, което
            # човек трябва да види, преди да пусне експеримента.
            "платформи": cls.platform_scope,
            "изисква": ", ".join(cls.requires) or "—",
        }
        for cls in _REGISTRY
    ]


__all__ = [
    "Experiment",
    "ExperimentResult",
    "Param",
    "SUPPLY_SIDE",
    "ENGAGEMENT_BASED",
    "all_experiments",
    "supply_side",
    "get_experiment",
    "catalogue",
]
