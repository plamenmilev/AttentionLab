"""Канонична схема на единица съдържание.

Трите платформи (уеб публикации, Facebook страници, YouTube канали) имат
различни полета, но всички се свеждат до един и същ ред тук. Всичко след
зареждането — признаци, модели, статистика — работи само с тази схема.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Ключове на каноничната схема, групирани по роля.
IDENTITY_COLUMNS = ["item_id", "platform", "dataset", "outlet_name", "lang"]
TIME_COLUMNS = ["published_at"]
#: `content_format` е форматът на публикацията, доколкото платформата го обявява:
#: снимка, връзка, видео, албум във Facebook. Не е украса — медианният дял от
#: показванията е 0.62% при връзките и 0.96% при снимките, а съставът се
#: различава крайно между медиите (Труд 67% снимки, bTV 96% връзки). Без този
#: контрол сравненията между медиите смесват формат с редакционен стил.
#: YouTube има свой аналог в `duration_s`; уеб няма такова понятие.
CONTENT_COLUMNS = ["title", "text", "url", "image_path", "duration_s", "content_format"]
ENGAGEMENT_COLUMNS = ["views", "likes", "comments", "shares", "reactions"]

#: Разбивка на реакциите по вид — само Facebook я предоставя. Тя е причината
#: Content Library да е нещо повече от още един източник: позволява
#: негативността да се измери **от страната на публиката**, а не само от текста.
#: Без нея веригата „негативен текст → гневен отклик → внимание“ не може да се
#: разложи на пряк и косвен ефект.
REACTION_COLUMNS = [
    "fb_like", "fb_love", "fb_haha", "fb_wow", "fb_sad", "fb_angry", "fb_care",
]

#: Възраст на публикацията към момента на измерване на метриките, в дни.
#: Не е метрика за ангажираност, а задължителният контрол към нея: гледанията
#: са моментна снимка и се натрупват с времето.
MEASUREMENT_COLUMNS = ["age_days"]

CANONICAL_COLUMNS = (
    IDENTITY_COLUMNS
    + TIME_COLUMNS
    + CONTENT_COLUMNS
    + ENGAGEMENT_COLUMNS
    + REACTION_COLUMNS
    + MEASUREMENT_COLUMNS
)

REQUIRED_COLUMNS = ["item_id", "platform", "outlet_name", "published_at"]

# Кой сигнал за ангажираност е основен за коя платформа. Използва се, когато
# експеримент иска една целева променлива, а не вектор от метрики.
PRIMARY_ENGAGEMENT: dict[str, str] = {
    "web": "views",
    "facebook": "reactions",
    "youtube": "views",
}

_NUMERIC_COLUMNS = ENGAGEMENT_COLUMNS + REACTION_COLUMNS + MEASUREMENT_COLUMNS + ["duration_s"]
_STRING_COLUMNS = [
    "item_id",
    "platform",
    "dataset",
    "outlet_name",
    "lang",
    "title",
    "text",
    "url",
    "image_path",
    "content_format",
]


@dataclass(frozen=True)
class ValidationReport:
    """Резултат от проверката на един датасет след привеждане към схемата."""

    dataset: str
    n_rows: int
    n_duplicate_ids: int
    missing_columns: list[str]
    empty_share: dict[str, float]
    time_range: tuple[pd.Timestamp, pd.Timestamp] | None
    problems: list[str]

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_frame(self) -> pd.DataFrame:
        rows = [
            ("датасет", self.dataset),
            ("редове", f"{self.n_rows:,}".replace(",", " ")),
            ("дублирани id", str(self.n_duplicate_ids)),
            ("липсващи колони", ", ".join(self.missing_columns) or "—"),
        ]
        if self.time_range:
            start, end = self.time_range
            rows.append(("период", f"{start:%Y-%m-%d} — {end:%Y-%m-%d}"))
        for column, share in sorted(self.empty_share.items()):
            rows.append((f"празни · {column}", f"{share:.1%}"))
        return pd.DataFrame(rows, columns=["показател", "стойност"])


def empty_frame() -> pd.DataFrame:
    """Празна таблица с пълния набор канонични колони и правилни типове."""
    frame = pd.DataFrame({column: pd.Series(dtype="object") for column in CANONICAL_COLUMNS})
    return coerce_types(frame)


def coerce_types(frame: pd.DataFrame) -> pd.DataFrame:
    """Привежда колоните към очакваните типове, без да губи редове."""
    frame = frame.copy()

    for column in CANONICAL_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan

    for column in _STRING_COLUMNS:
        frame[column] = frame[column].astype("object")
        mask = frame[column].notna()
        frame.loc[mask, column] = frame.loc[mask, column].astype(str).str.strip()

    for column in _NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if not pd.api.types.is_datetime64_any_dtype(frame["published_at"]):
        frame["published_at"] = pd.to_datetime(
            frame["published_at"], errors="coerce", utc=True
        )

    return frame[CANONICAL_COLUMNS]


def validate(frame: pd.DataFrame, dataset: str) -> ValidationReport:
    """Проверява един приведен датасет и описва какво липсва."""
    problems: list[str] = []

    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        problems.append(f"липсват задължителни колони: {', '.join(missing)}")

    n_duplicates = 0
    if "item_id" in frame.columns:
        n_duplicates = int(frame["item_id"].duplicated().sum())
        if n_duplicates:
            problems.append(f"{n_duplicates} дублирани `item_id`")

    if "published_at" in frame.columns and frame["published_at"].isna().any():
        n_bad = int(frame["published_at"].isna().sum())
        problems.append(f"{n_bad} реда с неразчетена дата")

    empty_share: dict[str, float] = {}
    for column in ["title", "text", "image_path"] + ENGAGEMENT_COLUMNS:
        if column not in frame.columns:
            continue
        series = frame[column]
        if series.dtype == object:
            empty = series.isna() | (series.astype(str).str.strip() == "")
        else:
            empty = series.isna()
        empty_share[column] = float(empty.mean()) if len(frame) else 1.0

    if empty_share.get("title", 1.0) > 0.5:
        problems.append("над половината заглавия са празни — текстовите признаци ще са слаби")

    time_range = None
    if "published_at" in frame.columns and frame["published_at"].notna().any():
        time_range = (frame["published_at"].min(), frame["published_at"].max())

    return ValidationReport(
        dataset=dataset,
        n_rows=len(frame),
        n_duplicate_ids=n_duplicates,
        missing_columns=missing,
        empty_share=empty_share,
        time_range=time_range,
        problems=problems,
    )


def primary_engagement(frame: pd.DataFrame) -> pd.Series:
    """Основната метрика за ангажираност, избрана според платформата на реда.

    Ако платформената метрика липсва за даден ред, се пада към първата налична
    от `ENGAGEMENT_COLUMNS`, за да не се губят наблюдения без нужда.
    """
    result = pd.Series(np.nan, index=frame.index, dtype=float)

    for platform, column in PRIMARY_ENGAGEMENT.items():
        mask = frame["platform"] == platform
        if column in frame.columns:
            result.loc[mask] = frame.loc[mask, column]

    still_missing = result.isna()
    if still_missing.any():
        available = [c for c in ENGAGEMENT_COLUMNS if c in frame.columns]
        if available:
            fallback = frame.loc[still_missing, available].bfill(axis=1).iloc[:, 0]
            result.loc[still_missing] = fallback

    return result
