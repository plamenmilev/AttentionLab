"""Признаци от изображения (thumbnail / водеща снимка).

Смятат се само нискоравнищни перцептивни характеристики — те са евтини и са
това, което литературата свързва с ранното (pre-attentive) внимание: яркост,
контраст, наситеност, цветова сложност, плътност на ръбовете.

Семантиката на изображението се хваща отделно, чрез CLIP ембединги (E8).

Това е единствената стъпка от конвейера, която чете от диска за всеки ред,
затова тук има кеш и паралелно декодиране: 65 хиляди thumbnail-а поединично
отнемат над 20 минути, а с кеш второто пускане е моментално.
"""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from ..config import Config, get_config

IMAGE_FEATURE_GROUPS: dict[str, list[str]] = {
    "perceptual": [
        "i_brightness",
        "i_contrast",
        "i_saturation",
        "i_colorfulness",
        "i_edge_density",
        "i_warm_ratio",
        "i_aspect_ratio",
    ]
}

ALL_IMAGE_FEATURES: list[str] = [f for group in IMAGE_FEATURE_GROUPS.values() for f in group]

_MAX_SIDE = 192  # признаците са глобални статистики — по-голям размер не носи нищо


class ImageFeatureCache:
    """Кеш на диска: път до файла → изчислените признаци."""

    def __init__(self, path: Path) -> None:
        self._connection = sqlite3.connect(path, check_same_thread=False)
        columns = ", ".join(f"{name} REAL" for name in ALL_IMAGE_FEATURES)
        self._connection.execute(
            f"CREATE TABLE IF NOT EXISTS image_features (path TEXT PRIMARY KEY, {columns})"
        )
        self._connection.commit()

    def get_many(self, paths: Sequence[str]) -> dict[str, dict[str, float]]:
        found: dict[str, dict[str, float]] = {}
        for start in range(0, len(paths), 500):
            chunk = paths[start : start + 500]
            placeholders = ",".join("?" * len(chunk))
            rows = self._connection.execute(
                f"SELECT path, {', '.join(ALL_IMAGE_FEATURES)} FROM image_features "
                f"WHERE path IN ({placeholders})",
                chunk,
            ).fetchall()
            for row in rows:
                found[row[0]] = dict(zip(ALL_IMAGE_FEATURES, row[1:]))
        return found

    def put_many(self, items: dict[str, dict[str, float]]) -> None:
        if not items:
            return
        placeholders = ",".join("?" * (len(ALL_IMAGE_FEATURES) + 1))
        self._connection.executemany(
            f"INSERT OR REPLACE INTO image_features "
            f"(path, {', '.join(ALL_IMAGE_FEATURES)}) VALUES ({placeholders})",
            [
                (path, *[values.get(name) for name in ALL_IMAGE_FEATURES])
                for path, values in items.items()
            ],
        )
        self._connection.commit()


def extract_image_features(
    frame: pd.DataFrame,
    *,
    path_column: str = "image_path",
    root: Path | None = None,
    config: Config | None = None,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Изчислява перцептивните признаци за всички редове с налично изображение."""
    config = config or get_config()
    settings = config.features.images
    say = progress or (lambda _message: None)

    if not settings.enabled:
        return _empty(frame.index)

    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        return _empty(frame.index)

    paths = frame.get(path_column)
    if paths is None:
        return _empty(frame.index)

    normalized = [
        value.strip() if isinstance(value, str) and value.strip() else ""
        for value in paths
    ]
    wanted = sorted({p for p in normalized if p})
    if not wanted:
        return _empty(frame.index)

    cache = (
        ImageFeatureCache(config.paths.resolved("cache") / "image_features.sqlite")
        if settings.cache
        else None
    )
    known = cache.get_many(wanted) if cache else {}

    pending = [p for p in wanted if p not in known]
    if settings.max_images is not None:
        pending = pending[: settings.max_images]

    if pending:
        say(f"обработка на {len(pending)} изображения…")
        root = root or config.paths.resolved("raw")
        computed = _compute_parallel(pending, root, settings.workers, say)
        known.update(computed)
        if cache:
            cache.put_many(computed)

    records = [known.get(path, _nan_record()) if path else _nan_record() for path in normalized]
    features = pd.DataFrame.from_records(records, index=frame.index)
    for column in ALL_IMAGE_FEATURES:
        if column not in features.columns:
            features[column] = np.nan
    return features[ALL_IMAGE_FEATURES].astype(float)


def coverage(features: pd.DataFrame) -> float:
    """Дял на редовете с реално изчислени признаци — за отчитане в текста."""
    if features.empty:
        return 0.0
    return float(features[ALL_IMAGE_FEATURES[0]].notna().mean())


def _compute_parallel(
    paths: list[str], root: Path, workers: int, say: Callable[[str], None]
) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    done = 0
    step = max(1000, len(paths) // 10)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for path, values in zip(paths, pool.map(lambda p: _features_for(p, root), paths)):
            results[path] = values
            done += 1
            if done % step == 0:
                say(f"  {done}/{len(paths)} изображения")
    return results


def _features_for(value: str, root: Path) -> dict[str, float]:
    from PIL import Image

    path = Path(value)
    if not path.is_absolute():
        path = root / path
    if not path.exists():
        return _nan_record()

    try:
        with Image.open(path) as image:
            width, height = image.size
            # `draft` кара JPEG декодера да чете директно намален размер —
            # многократно по-бързо от пълно декодиране и последващо смаляване.
            image.draft("RGB", (_MAX_SIDE, _MAX_SIDE))
            image = image.convert("RGB")
            image.thumbnail((_MAX_SIDE, _MAX_SIDE))
            pixels = np.asarray(image, dtype=np.float32) / 255.0
    except Exception:
        return _nan_record()

    red, green, blue = pixels[..., 0], pixels[..., 1], pixels[..., 2]
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue

    maximum = pixels.max(axis=-1)
    minimum = pixels.min(axis=-1)
    saturation = np.where(maximum > 0, (maximum - minimum) / np.maximum(maximum, 1e-6), 0.0)

    # Hasler & Süsstrunk (2003) — проста и добре валидирана мярка за „цветност“.
    rg = red - green
    yb = 0.5 * (red + green) - blue
    colorfulness = float(
        np.sqrt(rg.std() ** 2 + yb.std() ** 2)
        + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    )

    gradient_y, gradient_x = np.gradient(luminance)

    return {
        "i_brightness": float(luminance.mean()),
        "i_contrast": float(luminance.std()),
        "i_saturation": float(saturation.mean()),
        "i_colorfulness": colorfulness,
        "i_edge_density": float(np.mean(np.hypot(gradient_x, gradient_y))),
        "i_warm_ratio": float((red > blue).mean()),
        "i_aspect_ratio": float(width / max(height, 1)),
    }


def _nan_record() -> dict[str, float]:
    return {column: np.nan for column in ALL_IMAGE_FEATURES}


def _empty(index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(
        {column: np.full(len(index), np.nan) for column in ALL_IMAGE_FEATURES}, index=index
    )
