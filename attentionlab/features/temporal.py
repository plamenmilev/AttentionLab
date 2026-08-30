"""Времеви и контекстни признаци.

Вниманието е ограничен ресурс: същата публикация се конкурира с различен брой
други публикации в зависимост от часа и от това колко е публикувал източникът.
Тези признаци улавят точно конкуренцията за внимание, а не съдържанието.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TEMPORAL_FEATURE_GROUPS: dict[str, list[str]] = {
    "circadian": ["t_hour_sin", "t_hour_cos", "t_dow_sin", "t_dow_cos", "t_is_weekend"],
    "competition": [
        "t_outlet_load_24h",
        "t_platform_load_1h",
        "t_since_prev_post_h",
        "t_burst_position",
    ],
}

ALL_TEMPORAL_FEATURES: list[str] = [
    f for group in TEMPORAL_FEATURE_GROUPS.values() for f in group
]


def extract_temporal_features(frame: pd.DataFrame, *, timezone: str = "Europe/Berlin") -> pd.DataFrame:
    """Изчислява времевите признаци. Очаква сортирана по `published_at` таблица."""
    published = pd.to_datetime(frame["published_at"], utc=True)
    local = published.dt.tz_convert(timezone)

    features = pd.DataFrame(index=frame.index)

    # Часът и денят от седмицата са циклични — синус/косинус кодирането пази
    # близостта между 23ч и 0ч, което one-hot не прави.
    hour = local.dt.hour + local.dt.minute / 60.0
    dow = local.dt.dayofweek.astype(float)
    features["t_hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    features["t_hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    features["t_dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    features["t_dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    features["t_is_weekend"] = (dow >= 5).astype(float)

    # Товарът на медията се брои **в рамките на платформата**, не общо.
    #
    # Групиране само по медия смесва потоците: уеб статия на БТА броеше и
    # facebook публикациите ѝ в същия прозорец. Тогава признакът мери не
    # „колко публикува тази медия“, а „колко от нея сме събрали“ — и уеб
    # експериментите се променят, когато Facebook порасне. При разширението от
    # 6 на 13 медии във Facebook точно това стана: разпознаваемостта в S8 падна
    # от 0.45 на 0.33 при непроменен уеб корпус.
    #
    # Публикацията се конкурира с останалите в СВОЯ поток: читателят на сайта
    # не вижда Facebook страницата в същия момент.
    features["t_outlet_load_24h"] = _rolling_count(
        frame, published, ["outlet_name", "platform"], "24h"
    )
    features["t_platform_load_1h"] = _rolling_count(frame, published, ["platform"], "1h")

    # Време от предишната публикация на същия източник — паузата определя
    # колко „свежа“ е аудиторията.
    order = published.sort_values(kind="stable").index
    ordered = frame.loc[order]
    delta = (
        published.loc[order]
        .groupby([ordered["outlet_name"], ordered["platform"]], sort=False)
        .diff()
        .dt.total_seconds()
        / 3600.0
    )
    features["t_since_prev_post_h"] = delta.reindex(frame.index).fillna(24.0).clip(0, 168)

    # Позиция в серия („burst“): колко публикации на същия източник вече са
    # излезли в рамките на 2 часа преди тази.
    features["t_burst_position"] = _rolling_count(
        frame, published, ["outlet_name", "platform"], "2h"
    )

    return features[ALL_TEMPORAL_FEATURES].astype(float)


def _rolling_count(
    frame: pd.DataFrame, published: pd.Series, by: list[str], window: str
) -> pd.Series:
    """Брой предходни публикации в плъзгащ прозорец, по групи."""
    work = pd.DataFrame({"ts": published})
    for column in by:
        work[column] = frame[column].astype(str)

    counts = pd.Series(0.0, index=frame.index)
    for _, group in work.groupby(by, sort=False):
        ordered = group.sort_values("ts", kind="stable")
        series = pd.Series(1.0, index=pd.DatetimeIndex(ordered["ts"]))
        rolled = series.rolling(window, closed="left").count().fillna(0.0)
        counts.loc[ordered.index] = rolled.to_numpy()
    return counts
