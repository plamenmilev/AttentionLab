"""Изграждане на аналитичната таблица — веднъж, после се кешира.

Целта е всички експерименти да тръгват от една и съща матрица „наблюдение ×
признак“, за да са резултатите сравними и аблацията (E3) — коректна.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .config import Config, get_config
from .features.image import ALL_IMAGE_FEATURES, IMAGE_FEATURE_GROUPS, extract_image_features
from .features.temporal import TEMPORAL_FEATURE_GROUPS, extract_temporal_features
from .features.text import TEXT_FEATURE_GROUPS, extract_text_features
from .loaders import cache_processed, load_all, read_processed
from .schema import primary_engagement
from .stats import log1p_transform

PROCESSED_NAME = "analysis_frame"

#: Форматът на публикацията като признаци. Той е издателско решение, различно
#: от кодирането на текста: снимка, връзка, видео и албум имат различна механика
#: на ангажираност (медианен дял от показванията 0.62% при връзките, 0.96% при
#: снимките), а съставът се различава крайно между медиите.
#:
#: ⚠ Полето съществува само за Facebook. При обединен модел върху две платформи
#: тези признаци са нула за YouTube, тъй че моделът може да разпознае платформата
#: по тях. Същото важи и за `duration_s` и визуалните признаци, които са само за
#: YouTube — това е свойство на обединения модел, не на групата.
FORMAT_FEATURES: list[str] = [
    "f_format_links", "f_format_photos", "f_format_videos", "f_format_albums",
]

# Групите се ползват както за аблация по конструкт, така и за групиране в UI.
FEATURE_GROUPS: dict[str, list[str]] = {
    "формат · публикация": FORMAT_FEATURES,
    **{f"текст · {k}": v for k, v in TEXT_FEATURE_GROUPS.items()},
    **{f"време · {k}": v for k, v in TEMPORAL_FEATURE_GROUPS.items()},
    **{f"образ · {k}": v for k, v in IMAGE_FEATURE_GROUPS.items()},
}

# Групиране по модалност — това е разрезът, който иска E3.
MODALITY_GROUPS: dict[str, list[str]] = {
    "текст": [f for group in TEXT_FEATURE_GROUPS.values() for f in group],
    "изображение": ALL_IMAGE_FEATURES,
    "метаданни/време": [f for group in TEMPORAL_FEATURE_GROUPS.values() for f in group],
    "формат": FORMAT_FEATURES,
}

ALL_FEATURES: list[str] = [f for group in FEATURE_GROUPS.values() for f in group]


@dataclass
class AnalysisData:
    """Аналитичната таблица плюс метаданни за отчитане."""

    frame: pd.DataFrame
    feature_columns: list[str]
    target_column: str = "y_log_engagement"
    notes: list[str] = field(default_factory=list)

    @property
    def features(self) -> pd.DataFrame:
        return self.frame[self.feature_columns]

    @property
    def target(self) -> pd.Series:
        return self.frame[self.target_column]

    def usable(self) -> "AnalysisData":
        """Подмножеството редове с валидна целева променлива."""
        mask = self.frame[self.target_column].notna()
        return AnalysisData(
            frame=self.frame.loc[mask].reset_index(drop=True),
            feature_columns=self.feature_columns,
            target_column=self.target_column,
            notes=list(self.notes),
        )

    def modality_columns(self, modality: str) -> list[str]:
        return [c for c in MODALITY_GROUPS.get(modality, []) if c in self.feature_columns]

    @property
    def has_engagement(self) -> bool:
        """Дали изобщо има измерена ангажираност — целевата променлива.

        Корпус само със заглавия и дати описва **предлагането** на внимание.
        Без метрики (гледания, реакции, коментари) няма измерено **получено**
        внимание и всеки предсказващ експеримент е безпредметен.
        """
        for column in ("y_age_adjusted", "y_relative"):
            if column in self.frame.columns and self.frame[column].notna().sum() >= 30:
                return True
        return False

    def describe(self) -> pd.DataFrame:
        rows = [
            ("наблюдения", f"{len(self.frame):,}".replace(",", " ")),
            ("признаци", str(len(self.feature_columns))),
            ("платформи", ", ".join(sorted(self.frame["platform"].dropna().unique()))),
            ("източници", str(self.frame["outlet_name"].nunique())),
            ("метрики за ангажираност", "да" if self.has_engagement else "няма"),
        ]
        if self.frame["published_at"].notna().any():
            start = self.frame["published_at"].min()
            end = self.frame["published_at"].max()
            rows.append(("период", f"{start:%Y-%m-%d} — {end:%Y-%m-%d}"))
        return pd.DataFrame(rows, columns=["показател", "стойност"])


# Съставни индекси по конструкт — общият език на експериментите за предлагането.
# Всеки е средно на стандартизираните си съставки, така че стойностите са
# сравними между конструкти, медии и платформи.
#: Любопитството е разделено на две, защото сигналите му идват от две различни
#: редакционни решения, а сливането им дава невярна класация.
#:
#: DW задава въпрос в 19.4% от заглавията си („Кой е поръчал убийството…?“) —
#: обяснителен формат, при почти нулево недоизказване. Блиц прави обратното:
#: многоточия и показателни местоимения, въпроси в 2.3%. Слети в един индекс,
#: DW излизаше **втора по таблоидност** в S3, над Труд. Разделени, тя пада на
#: четвърто място, а Блиц застава начело.
#:
#: `t_curiosity_index` нарочно не влиза в нито един от двата: той е съставен от
#: сигнали и от двете половини и би слял обратно точно това, което разделяме.
#: `t_has_number` също отпада — в новинарски заглавия числото е най-често
#: фактическо (дата, брой), не примамка от рода на „5 неща, които…“.
INTERROGATIVE = ["t_has_question", "t_question_word"]
TEASING = [
    "t_deictic",
    "t_curiosity_lexicon",
    "t_second_person",
    "t_imperative",
    "t_superlative",
    "t_ellipsis",
]

CONSTRUCT_INDICES: dict[str, list[str]] = {
    "когнитивно натоварване": TEXT_FEATURE_GROUPS["load"],
    # Трудност, не дължина (З-9): отделен конструкт, до стария — сравнение, не
    # замяна. Съставките са в `features/text.py`, група „difficulty“.
    "когнитивна трудност": TEXT_FEATURE_GROUPS["difficulty"],
    "въпросна рамка": INTERROGATIVE,
    "подмамване": TEASING,
    "негативност": ["t_negative"],
    "положителност": ["t_positive"],
    "емоционална възбуда": ["t_arousal"],
    "забележимост": TEXT_FEATURE_GROUPS["salience"],
    "визуална изпъкналост": IMAGE_FEATURE_GROUPS["perceptual"],
}


def construct_scores(data: "AnalysisData") -> pd.DataFrame:
    """Стандартизирани съставни индекси за аналитичната таблица."""
    return construct_scores_frame(data.frame, data.feature_columns)


def construct_scores_frame(
    frame: pd.DataFrame, feature_columns: list[str]
) -> pd.DataFrame:
    """Стандартизирани съставни индекси, един стълб на конструкт.

    Стандартизацията е върху подадената таблица като цяло, а не вътре в групите —
    иначе сравнението между медии би било невъзможно (всяка щеше да има средно 0).

    Изнесено е като отделна функция, защото експериментите, които зареждат
    собствен времеви срез (S4, S5), не минават през общата аналитична таблица.
    """
    scores = pd.DataFrame(index=frame.index)
    for name, columns in CONSTRUCT_INDICES.items():
        present = [c for c in columns if c in feature_columns and c in frame.columns]
        if not present:
            continue
        block = frame[present]
        standardized = (block - block.mean()) / block.std().replace(0, np.nan)
        scores[name] = standardized.mean(axis=1)
    return scores


def build_analysis_frame(
    config: Config | None = None,
    *,
    use_cache: bool = True,
    image_root: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> AnalysisData:
    """Зарежда данните, извлича всички признаци и подготвя целевата променлива."""
    config = config or get_config()

    if use_cache:
        cached = read_processed(PROCESSED_NAME, config)
        if cached is not None:
            # Същият подбор като при пресмятане от нулата — иначе кешираният
            # път допуска константни/празни признаци, които чупят моделите.
            columns, dropped = _select_feature_columns(cached)
            notes = ["заредено от кеш"]
            if dropped:
                notes.append(f"изключени константни признаци: {', '.join(dropped)}")
            return AnalysisData(cached, columns, notes=notes)

    frame, _ = load_all(config)
    if frame.empty:
        return AnalysisData(frame, [], notes=["няма налични данни"])

    notes: list[str] = []
    if config.project.period_from or config.project.period_to:
        notes.append(
            f"Период на изследването: {config.project.period_from or '…'} — "
            f"{config.project.period_to or '…'} (изключващо горната граница), "
            "приложен върху всички датасети."
        )
    if config.sampling.enabled:
        notes.append(
            f"Работи се върху извадка ({config.sampling.describe()}). "
            "За окончателните числа сложи `sampling.enabled: false` в config.yaml."
        )
    frame = frame.reset_index(drop=True)

    say = progress or (lambda _message: None)

    say("текстови признаци…")
    # Форматът е категория в данните; тук става числови признаци, за да влиза в
    # аблацията наравно с останалите групи.
    if "content_format" in frame.columns:
        формат = frame["content_format"].astype(str).str.lower()
        for колона in FORMAT_FEATURES:
            вид = колона.removeprefix("f_format_")
            frame[колона] = (формат == вид).astype(float)

    text_features = extract_text_features(frame)
    say("времеви признаци…")
    temporal_features = extract_temporal_features(
        frame, timezone=config.project.timezone
    )
    say("признаци от изображения…")
    image_features = extract_image_features(
        frame,
        root=image_root or config.paths.resolved("raw"),
        config=config,
        progress=say,
    )

    image_coverage = float(image_features[ALL_IMAGE_FEATURES[0]].notna().mean())
    if image_coverage < 0.05:
        notes.append(
            "признаци от изображения на практика липсват "
            f"(покритие {image_coverage:.1%}) — E8 ще работи само с наличното подмножество"
        )

    combined = pd.concat([frame, text_features, temporal_features, image_features], axis=1)
    combined = _add_targets(combined)

    feature_columns, dropped = _select_feature_columns(combined)
    if dropped:
        notes.append(f"изключени константни признаци: {', '.join(dropped)}")

    cache_processed(combined, PROCESSED_NAME, config)
    return AnalysisData(combined, feature_columns, notes=notes)


def _select_feature_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Признаците, годни за моделиране, и списък на отпадналите.

    Отпадат константните и изцяло празните колони: те не носят информация,
    чупят стандартизацията и правят аблацията безсмислена (група от само празни
    признаци би изглеждала като „модалност без принос“, вместо като липсващи данни).
    """
    candidates = [c for c in ALL_FEATURES if c in frame.columns]
    usable, dropped = [], []
    for column in candidates:
        series = frame[column]
        if series.notna().sum() == 0 or series.nunique(dropna=True) <= 1:
            dropped.append(column)
        else:
            usable.append(column)
    return usable, dropped


def invalidate_cache(config: Config | None = None) -> None:
    """Изтрива кешираната аналитична таблица (след смяна на данни или признаци)."""
    config = config or get_config()
    path = config.paths.resolved("processed") / f"{PROCESSED_NAME}.parquet"
    path.unlink(missing_ok=True)


def _age_adjusted(frame: pd.DataFrame) -> pd.Series:
    """Ангажираност, изчистена от възрастта на публикацията, по източник.

    Вътре във всеки източник log(1+гледания) се регресира върху log(възраст) и
    се взимат остатъците, след което се стандартизират. Резултатът отговаря на
    въпроса „колко добре се представи тази публикация спрямо очакваното за
    възрастта си и за тази медия“ — точно контрафактуалното, което иска
    моделът за когнитивен капитал.
    """
    result = pd.Series(np.nan, index=frame.index, dtype=float)

    for _, group in frame.groupby(["platform", "outlet_name"], dropna=False):
        mask = group["y_log_engagement"].notna() & group["age_days"].notna()
        if mask.sum() < 30:
            continue

        subset = group.loc[mask]
        x = np.log1p(subset["age_days"].to_numpy(dtype=float))
        y = subset["y_log_engagement"].to_numpy(dtype=float)
        if np.std(x) < 1e-9:
            continue

        slope, intercept = np.polyfit(x, y, 1)
        residuals = y - (slope * x + intercept)
        deviation = residuals.std()
        result.loc[subset.index] = (
            residuals / deviation if deviation > 0 else residuals
        )

    return result


def _add_targets(frame: pd.DataFrame) -> pd.DataFrame:
    """Добавя целевите променливи за моделиране.

    Суровата ангажираност е несравнима между платформи и източници — YouTube
    канал с милион абонати винаги бие регионален сайт. Затова основната цел е
    z-стандартизиран log на ангажираността **вътре в източника**: тя измерва
    „колко добре се е представила тази публикация спрямо обичайното за този
    източник“, което е точно въпросът за вниманието.
    """
    frame = frame.copy()
    raw = primary_engagement(frame)
    frame["y_engagement_raw"] = raw
    frame["y_log_engagement"] = log1p_transform(raw)

    grouped = frame.groupby(["platform", "outlet_name"], dropna=False)["y_log_engagement"]
    mean = grouped.transform("mean")
    std = grouped.transform("std")
    frame["y_relative"] = (frame["y_log_engagement"] - mean) / std.replace(0, np.nan)

    # Гледанията са моментна снимка: видео отпреди две години е трупало внимание
    # два пъти по-дълго от видео отпреди година. Без корекция за възрастта
    # моделът ще „открие“, че старото съдържание е по-успешно — което е артефакт
    # на измерването, не находка. Затова се вади и възрастово изчистена цел.
    if "age_days" in frame.columns and frame["age_days"].notna().any():
        frame["y_age_adjusted"] = _age_adjusted(frame)

    # Бинарна цел за класификационните варианти: горен спрямо долен терцил
    # в рамките на източника.
    def _tercile(series: pd.Series) -> pd.Series:
        if series.notna().sum() < 6:
            return pd.Series(np.nan, index=series.index)
        try:
            return pd.qcut(series, 3, labels=[0, 1, 2], duplicates="drop").astype(float)
        except ValueError:
            return pd.Series(np.nan, index=series.index)

    tercile = grouped.transform(_tercile)
    frame["y_high_attention"] = np.where(
        tercile.isna(), np.nan, (tercile == 2).astype(float)
    )
    return frame
