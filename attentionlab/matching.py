"""Кросплатформено свързване: уеб статия ↔ YouTube видео.

Съответства на A2 от пътната карта. Три филтъра, в този ред:

1. **Време** — само публикации на същата медия в прозорец от ±N часа.
2. **Именувани обекти** — припокриване по Jaccard между множествата имена.
3. **Семантична близост** — косинусово сходство между заглавията.

Редът не е произволен и не е само методологичен: първите два филтъра са
евтини и свиват кандидатите с няколко порядъка, така че скъпото кодиране се
прави само върху оцелелите. Обратният ред би изисквал кодиране на 1.4 млн.
уеб заглавия — часове вместо минути.

**За именуваните обекти се ползва евристика по регистър, не невронен NER.**
Причината е емпирична: популярните многоезични NER модели (WikiNEuRal,
Davlan/…-hrl) не покриват българския, а специализираните за български имат
пренебрежимо използване и никаква публикувана оценка. Прозрачна евристика,
чиито грешки се виждат, е по-добра от модел, чиито грешки не се знаят.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .config import Config, get_config
from .embeddings import TextEmbedder
from .nlp import clean, looks_like_proper_noun
from .timeutils import epoch_seconds

MATCHED_NAME = "matched_pairs"

# Думи, които се пишат с главна буква, без да са имена — началото на изречение
# ги хваща и без изключването им Jaccard-ът се пълни с шум.
_NOT_ENTITIES = {
    "видео", "снимки", "снимка", "живо", "ексклузивно", "новини", "новина",
    "ето", "как", "какво", "защо", "кой", "коя", "кога", "къде", "колко",
}


@dataclass
class MatchSettings:
    """Праговете на трите филтъра."""

    window_hours: float = 24.0
    min_jaccard: float = 0.20
    min_similarity: float = 0.60
    max_candidates: int = 8       # най-добри кандидати по Jaccard, които се кодират
    min_entities: int = 1         # заглавия без нито едно име не участват


@dataclass
class MatchReport:
    """Фунията на филтрите — основната таблица за методологичната глава."""

    left_items: int = 0
    right_items: int = 0
    after_time: int = 0
    after_entities: int = 0
    after_similarity: int = 0
    matched: int = 0
    skipped_no_entities: int = 0
    encoded_titles: int = 0
    notes: list[str] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        def share(value: int) -> str:
            return f"{value / self.left_items:.1%}" if self.left_items else "—"

        rows = [
            ("YouTube видеа", f"{self.right_items:,}".replace(",", " "), ""),
            ("уеб статии", f"{self.left_items:,}".replace(",", " "), ""),
            ("след филтър 1 (време)", f"{self.after_time:,}".replace(",", " "), share(self.after_time)),
            ("след филтър 2 (имена)", f"{self.after_entities:,}".replace(",", " "), share(self.after_entities)),
            ("след филтър 3 (близост)", f"{self.after_similarity:,}".replace(",", " "), share(self.after_similarity)),
            ("свързани двойки", f"{self.matched:,}".replace(",", " "), share(self.matched)),
            ("без разпознати имена", str(self.skipped_no_entities), ""),
            ("кодирани заглавия", f"{self.encoded_titles:,}".replace(",", " "), ""),
        ]
        return pd.DataFrame(rows, columns=["стъпка", "брой", "дял от видеата"])


def extract_entities(title: str) -> set[str]:
    """Именувани обекти по регистър: главна буква извън началото или изцяло главни.

    Върнатите форми са в долен регистър, за да не зависи сравнението от начина
    на изписване. Съседните имена **не** се слепват: „Стара Загора“ дава
    {„стара“, „загора“}, което е достатъчно за Jaccard и е устойчиво на
    различен словоред между платформите.
    """
    from .nlp import _TOKEN  # споделен токенизатор — без дублиране на правилото

    entities = set()
    for position, token in enumerate(_TOKEN.findall(clean(title))):
        if not looks_like_proper_noun(token, position):
            continue
        lowered = token.lower()
        if len(lowered) < 3 or lowered in _NOT_ENTITIES:
            continue
        entities.add(lowered)
    return entities


def jaccard(left: set[str], right: set[str]) -> float:
    """Дял на общите имена спрямо обединението."""
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    return intersection / len(left | right) if intersection else 0.0


def match_platforms(
    web: pd.DataFrame,
    youtube: pd.DataFrame,
    *,
    settings: MatchSettings | None = None,
    config: Config | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, MatchReport]:
    """Свързва всеки запис от втората платформа с най-близкия от първата.

    Наименованията на аргументите са исторически (`web`, `youtube`), но
    процедурата е обща: `web` е платформата-източник, `youtube` — платформата,
    за която се търси съответствие. B2 я ползва за уеб ↔ Facebook.
    """
    settings = settings or MatchSettings()
    config = config or get_config()
    say = progress or (lambda _message: None)
    report = MatchReport(left_items=len(web), right_items=len(youtube))

    web = web.dropna(subset=["published_at", "title"]).sort_values("published_at")
    youtube = youtube.dropna(subset=["published_at", "title"]).sort_values("published_at")
    if web.empty or youtube.empty:
        return pd.DataFrame(), report

    say("извличане на именувани обекти…")
    web_entities = [extract_entities(t) for t in web["title"].astype(str)]
    youtube_entities = [extract_entities(t) for t in youtube["title"].astype(str)]

    web_time = epoch_seconds(web["published_at"])
    youtube_time = epoch_seconds(youtube["published_at"])
    window = settings.window_hours * 3600.0

    # --- филтри 1 и 2: време и имена -------------------------------
    say("филтри по време и имена…")
    candidates: list[tuple[int, int, float]] = []  # (индекс видео, индекс статия, jaccard)

    for i in range(len(youtube)):
        entities = youtube_entities[i]
        if len(entities) < settings.min_entities:
            report.skipped_no_entities += 1
            continue

        start = int(np.searchsorted(web_time, youtube_time[i] - window, side="left"))
        end = int(np.searchsorted(web_time, youtube_time[i] + window, side="right"))
        if end <= start:
            continue
        report.after_time += 1

        scored = [
            (j, jaccard(entities, web_entities[j]))
            for j in range(start, end)
        ]
        scored = [pair for pair in scored if pair[1] >= settings.min_jaccard]
        if not scored:
            continue
        report.after_entities += 1

        scored.sort(key=lambda pair: pair[1], reverse=True)
        for j, score in scored[: settings.max_candidates]:
            candidates.append((i, j, score))

    if not candidates:
        report.notes.append(
            "нито една двойка не мина филтъра по имена — намали `min_jaccard` "
            "или разшири времевия прозорец"
        )
        return pd.DataFrame(), report

    # --- филтър 3: семантична близост ------------------------------
    # Кодират се само оцелелите заглавия, и то по веднъж.
    video_indices = sorted({i for i, _, _ in candidates})
    article_indices = sorted({j for _, j, _ in candidates})
    say(
        f"кодиране на {len(video_indices)} видео и {len(article_indices)} уеб заглавия…"
    )

    embedder = TextEmbedder(config)
    video_vectors = embedder.encode(
        youtube.iloc[video_indices]["title"].astype(str).tolist()
    )
    article_vectors = embedder.encode(
        web.iloc[article_indices]["title"].astype(str).tolist()
    )
    report.encoded_titles = len(video_indices) + len(article_indices)

    video_row = {index: position for position, index in enumerate(video_indices)}
    article_row = {index: position for position, index in enumerate(article_indices)}

    best: dict[int, tuple[int, float, float]] = {}
    for i, j, entity_score in candidates:
        similarity = float(
            video_vectors[video_row[i]] @ article_vectors[article_row[j]]
        )
        if similarity < settings.min_similarity:
            continue
        current = best.get(i)
        if current is None or similarity > current[1]:
            best[i] = (j, similarity, entity_score)

    report.after_similarity = len(best)
    report.matched = len(best)

    if not best:
        report.notes.append(
            "двойки минаха филтъра по имена, но нито една не достигна прага за "
            "семантична близост — намали `min_similarity`"
        )
        return pd.DataFrame(), report

    rows = []
    for i, (j, similarity, entity_score) in sorted(best.items()):
        video = youtube.iloc[i]
        article = web.iloc[j]
        rows.append(
            {
                "yt_id": video["item_id"],
                "pub_id": article["item_id"],
                "медия": video["outlet_name"],
                "yt_published": video["published_at"],
                "web_published": article["published_at"],
                "разлика_часове": (
                    youtube_time[i] - web_time[j]
                ) / 3600.0,
                "jaccard": round(entity_score, 4),
                "близост": round(similarity, 4),
                "yt_title": video["title"],
                "web_title": article["title"],
                "image_path": video.get("image_path", ""),
                "views": video.get("views", np.nan),
                "age_days": video.get("age_days", np.nan),
            }
        )

    return pd.DataFrame(rows), report


def match_web_to_youtube(*args, **kwargs):
    """Съвместимо име за уеб ↔ YouTube; същата процедура като `match_platforms`."""
    return match_platforms(*args, **kwargs)


def save_matched_pairs(frame: pd.DataFrame, config: Config | None = None) -> Path:
    config = config or get_config()
    path = config.paths.resolved("interim") / f"{MATCHED_NAME}.parquet"
    frame.to_parquet(path, index=False)
    return path


def load_matched_pairs(config: Config | None = None) -> pd.DataFrame | None:
    config = config or get_config()
    path = config.paths.resolved("interim") / f"{MATCHED_NAME}.parquet"
    return pd.read_parquet(path) if path.exists() else None
