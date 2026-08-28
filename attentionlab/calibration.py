"""Калибриране на праговете за семантична близост.

Прагът 0.80 за „същата тема“ и 0.97 за „практически дубликат“ се ползват в S5,
S4 и B2. Дълго време бяха обосновани с твърдението, че медианната близост до
най-близкото друго заглавие е 0.80 — то се оказа невярно (реално 0.86) и освен
това не е валидна обосновка: разпределението на най-близкия съсед описва колко
повтарящ се е потокът, а не къде минава границата между свързано и несвързано.

Правилната отправна точка е **нулевото разпределение**: близостта между случайно
подбрани двойки заглавия. Праг, който случайните двойки почти никога не достигат,
разделя; праг под тях — не.

Заявките се извадкуват, индексът — не. Най-близкият съсед зависи от плътността
на потока: в разредена извадка той е по-далеч, отколкото е в действителност.

    python -m attentionlab.calibration [--platform web] [--queries 25000]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .config import Config, get_config
from .console import writable_console
from .embeddings import TextEmbedder
from .loaders import load_window
from .timeutils import epoch_seconds

WINDOW_HOURS = 48.0
THRESHOLDS = (0.80, 0.90, 0.97)


def measure(
    platform: str = "web",
    *,
    config: Config | None = None,
    months_back: int = 3,
    max_items: int = 200_000,
    queries: int = 25_000,
    null_pairs: int = 400_000,
) -> dict[str, pd.DataFrame]:
    """Нулево разпределение и разпределение на най-близкия съсед."""
    config = config or get_config()

    frame = load_window(platform, config, months_back=months_back)
    frame = frame.dropna(subset=["published_at", "title"]).tail(max_items)
    frame = (
        frame.assign(ts=pd.to_datetime(frame["published_at"], utc=True))
        .sort_values("ts")
        .reset_index(drop=True)
    )

    vectors = np.asarray(
        TextEmbedder(config).encode(frame["title"].astype(str).tolist()), dtype=np.float32
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
    times = epoch_seconds(frame["ts"])
    total = len(frame)

    rng = np.random.default_rng(config.project.random_seed)

    # --- нулево разпределение --------------------------------------------
    left = rng.integers(0, total, null_pairs)
    right = rng.integers(0, total, null_pairs)
    keep = left != right
    null = np.einsum("ij,ij->i", vectors[left[keep]], vectors[right[keep]])

    # --- най-близък съсед -------------------------------------------------
    sample = np.sort(rng.choice(total, size=min(queries, total), replace=False))
    block = vectors[sample]

    nearest = np.full(len(sample), -1.0, dtype=np.float32)
    for start in range(0, total, 20_000):
        scores = block @ vectors[start : start + 20_000].T
        local = sample - start
        inside = (local >= 0) & (local < scores.shape[1])
        scores[np.where(inside)[0], local[inside]] = -1.0  # без самия себе си
        np.maximum(nearest, scores.max(axis=1), out=nearest)

    span = WINDOW_HOURS * 3600.0
    low = np.searchsorted(times, times[sample] - span, "left")
    high = np.searchsorted(times, times[sample] + span, "right")
    nearby = np.empty(len(sample), dtype=np.float32)
    for slot, (index, first, last) in enumerate(zip(sample, low, high)):
        scores = vectors[first:last] @ vectors[index]
        scores[index - first] = -1.0
        nearby[slot] = scores.max()

    def describe(values: np.ndarray, label: str) -> dict[str, object]:
        row: dict[str, object] = {
            "разпределение": label,
            "медиана": round(float(np.median(values)), 3),
            "кв. 25": round(float(np.quantile(values, 0.25)), 3),
            "кв. 75": round(float(np.quantile(values, 0.75)), 3),
            "кв. 99.9": round(float(np.quantile(values, 0.999)), 3),
        }
        for threshold in THRESHOLDS:
            row[f"дял ≥ {threshold:.2f}"] = round(float((values >= threshold).mean()), 4)
        return row

    distributions = pd.DataFrame(
        [
            describe(null, "случайни двойки (нула)"),
            describe(nearest, f"най-близък съсед ({max_items // 1000}k прозорец)"),
            describe(nearby, f"най-близък съсед (±{WINDOW_HOURS:.0f} ч)"),
        ]
    )

    verdict = pd.DataFrame(
        [
            {
                "праг": threshold,
                "дял случайни двойки над него": f"{(null >= threshold).mean():.4%}",
                "дял заглавия със съсед над него": f"{(nearby >= threshold).mean():.1%}",
                "разделя ли": "да" if (null >= threshold).mean() < 0.005 else "не",
            }
            for threshold in THRESHOLDS
        ]
    )

    return {"Разпределения": distributions, "Праговете срещу нулата": verdict}


def main(argv: list[str] | None = None) -> int:
    writable_console()
    parser = argparse.ArgumentParser(description="калибриране на праговете за близост")
    parser.add_argument("--platform", default="web")
    parser.add_argument("--queries", type=int, default=25_000)
    parser.add_argument("--months-back", type=int, default=3)
    args = parser.parse_args(argv)

    tables = measure(
        args.platform, queries=args.queries, months_back=args.months_back
    )
    for title, table in tables.items():
        print(f"\n=== {title} ===")
        print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
