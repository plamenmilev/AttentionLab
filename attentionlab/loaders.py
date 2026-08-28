"""Зареждане на суровите датасети и привеждането им към каноничната схема.

Съответствието колона→поле идва изцяло от `config.yaml`, така че нов файл
или преименувана колона не изискват промяна в кода.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config, DatasetConfig, get_config
from .schema import CANONICAL_COLUMNS, ValidationReport, coerce_types, validate


def read_raw(dataset: DatasetConfig) -> pd.DataFrame:
    """Чете суровия файл така, както е на диска — без преименувания."""
    path = dataset.full_path
    if not path.exists():
        raise FileNotFoundError(
            f"датасет '{dataset.name}': липсва файл {path}. "
            "Постави го там или генерирай демо данни от страница „Данни“."
        )

    options = dict(dataset.read_options)
    match dataset.format:
        case "csv":
            options.setdefault("encoding", "utf-8")
            return pd.read_csv(path, **options)
        case "parquet":
            return pd.read_parquet(path, **options)
        case "json":
            return pd.read_json(path, **options)
        case "jsonl":
            options.setdefault("lines", True)
            return pd.read_json(path, **options)
        case "xlsx":
            return pd.read_excel(path, **options)

    raise ValueError(f"неподдържан формат: {dataset.format}")


def parse_timestamps(series: pd.Series, dataset: DatasetConfig) -> pd.Series:
    """Превръща колоната с време в UTC-осъзнати timestamps."""
    kind = dataset.timestamp.kind
    tz = dataset.timestamp.timezone

    if kind == "unix_s":
        return pd.to_datetime(pd.to_numeric(series, errors="coerce"), unit="s", utc=True)
    if kind == "unix_ms":
        return pd.to_datetime(pd.to_numeric(series, errors="coerce"), unit="ms", utc=True)

    parsed = pd.to_datetime(series, errors="coerce")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        return parsed.dt.tz_convert("UTC")
    # Наивни времена се тълкуват в зоната, обявена за датасета.
    return parsed.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")


def map_columns(raw: pd.DataFrame, dataset: DatasetConfig) -> pd.DataFrame:
    """Прилага съответствието колона→поле и разчита времето. Без привеждане на типове.

    Разделено е от `coerce_types`, защото привеждането на типове е скъпо, а
    извадката се взима между двете стъпки — няма смисъл да чистим 3.5 млн.
    реда, за да задържим 120 хиляди.
    """
    frame = pd.DataFrame(index=raw.index)

    for canonical, source in dataset.mapping.items():
        if canonical not in CANONICAL_COLUMNS:
            raise KeyError(
                f"датасет '{dataset.name}': '{canonical}' не е поле от каноничната схема"
            )
        if source not in raw.columns:
            raise KeyError(
                f"датасет '{dataset.name}': колоната '{source}' липсва във файла. "
                f"Налични колони: {', '.join(map(str, raw.columns[:20]))}…"
            )
        frame[canonical] = raw[source]

    frame["platform"] = dataset.platform
    frame["dataset"] = dataset.name
    frame["lang"] = _resolve_language(raw, dataset)
    frame["published_at"] = parse_timestamps(frame["published_at"], dataset)
    return frame


def to_canonical(raw: pd.DataFrame, dataset: DatasetConfig) -> pd.DataFrame:
    """Пълно привеждане към каноничната схема (без извадка)."""
    return finalize(map_columns(raw, dataset), dataset)


def finalize(frame: pd.DataFrame, dataset: DatasetConfig) -> pd.DataFrame:
    """Привежда типовете и прави идентификаторите уникални между датасетите."""
    frame = coerce_types(frame)
    frame["item_id"] = dataset.name + ":" + frame["item_id"].astype(str)
    return frame


def load_dataset(name: str, config: Config | None = None) -> pd.DataFrame:
    """Зарежда един датасет, приведен към схемата."""
    config = config or get_config()
    dataset = config.dataset(name)
    return to_canonical(read_raw(dataset), dataset)


def load_all(
    config: Config | None = None, *, skip_missing: bool = True
) -> tuple[pd.DataFrame, list[ValidationReport]]:
    """Зарежда и слепва всички описани датасети.

    Връща обединената таблица и по един доклад от валидацията за датасет.
    Липсващите файлове се пропускат (по подразбиране), за да може проектът да
    се ползва и когато е налична само част от данните.
    """
    config = config or get_config()
    frames: list[pd.DataFrame] = []
    reports: list[ValidationReport] = []

    for dataset in config.datasets:
        try:
            frame = map_columns(read_raw(dataset), dataset)
        except FileNotFoundError:
            if skip_missing:
                continue
            raise
        # Извадката се взима преди привеждането на типовете — виж `map_columns`.
        frame = finalize(apply_sampling(frame, config), dataset)
        frames.append(frame)
        reports.append(validate(frame, dataset.name))

    if not frames:
        from .schema import empty_frame

        return empty_frame(), reports

    combined = pd.concat(frames, ignore_index=True)
    combined = apply_study_period(combined, config)
    combined = combined.sort_values("published_at", kind="stable").reset_index(drop=True)
    return combined, reports


def load_window(
    platform: str,
    config: Config | None = None,
    *,
    months_back: int | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> pd.DataFrame:
    """Пълен, **несемплиран** срез от една платформа за ограничен период.

    Нужен е за експериментите, които зависят от плътността на потока — вериги
    от теми, кросплатформени съответствия, лидерство. Върху разредена извадка
    те дават артефакти: тема с десет публикации се появява с една и веригата
    изчезва. Затова тук глобалната извадка се заобикаля нарочно и цената се
    плаща с по-къс период вместо с по-рядък поток.
    """
    config = config or get_config()
    dataset = next((d for d in config.datasets if d.platform == platform), None)
    if dataset is None:
        raise KeyError(f"няма датасет за платформа '{platform}'")

    frame = map_columns(read_raw(dataset), dataset)
    published = pd.to_datetime(frame["published_at"], utc=True)

    if months_back is not None and date_from is None:
        end = pd.Timestamp(date_to, tz="UTC") if date_to else published.max()
        date_from = str((end - pd.DateOffset(months=months_back)).date())

    if date_from:
        frame = frame[published >= pd.Timestamp(date_from, tz="UTC")]
        published = published.loc[frame.index]
    if date_to:
        frame = frame[published <= pd.Timestamp(date_to, tz="UTC")]

    frame = apply_study_period(finalize(frame, dataset), config)
    return frame.sort_values("published_at", kind="stable").reset_index(drop=True)


def apply_study_period(frame: pd.DataFrame, config: Config | None = None) -> pd.DataFrame:
    """Отрязва записите извън периода на изследването.

    Прилага се и на двата пътя към данните — общата таблица и прозореца на
    отделна платформа — защото B1 и S5 минават през втория и иначе биха видели
    друг период от останалите експерименти.

    Границата е по **местно** време: месечните кошници също са местни, тъй че
    рязане в UTC би преместило част от последния ден в съседен месец.
    """
    config = config or get_config()
    start, end = config.project.period_from, config.project.period_to
    if frame.empty or not (start or end):
        return frame

    zone = config.project.timezone
    published = pd.to_datetime(frame["published_at"], utc=True).dt.tz_convert(zone)
    keep = pd.Series(True, index=frame.index)
    if start:
        keep &= published >= pd.Timestamp(start, tz=zone)
    if end:
        keep &= published < pd.Timestamp(end, tz=zone)
    return frame[keep]


def apply_sampling(frame: pd.DataFrame, config: Config | None = None) -> pd.DataFrame:
    """Ограничава един датасет според `sampling` в конфигурацията.

    Стратифицираната извадка пази пропорциите по източник и месец. Това е
    важно: проста случайна извадка от 3.5 млн. записа би затрупала малките
    медии (DW има 15 хил. записа срещу 870 хил. на БТА), а анализът по
    източници става безсмислен.
    """
    config = config or get_config()
    settings = config.sampling
    if not settings.enabled or frame.empty:
        return frame

    published = pd.to_datetime(frame["published_at"], utc=True)
    if settings.date_from:
        frame = frame[published >= pd.Timestamp(settings.date_from, tz="UTC")]
    if settings.date_to:
        frame = frame[published <= pd.Timestamp(settings.date_to, tz="UTC")]

    limit = settings.max_rows_per_dataset
    if len(frame) <= limit:
        return frame.reset_index(drop=True)

    seed = config.project.random_seed

    match settings.strategy:
        case "latest":
            return frame.nlargest(limit, "published_at").reset_index(drop=True)
        case "random":
            return frame.sample(limit, random_state=seed).reset_index(drop=True)

    # Стратифицирана извадка без `groupby.apply`: на всеки ред се дава случаен
    # ключ, редовете се нареждат вътре в своя слой и се взимат първите
    # `дял × размер на слоя`. Векторизирано е и не зависи от броя слоеве —
    # тук те са хиляди (източник × месец за пет години).
    #
    # Слоят е цяло число, а не низ: конкатенация на 3.5 млн. низа отнема
    # минути, докато същото с целочислени кодове е под секунда.
    outlet_codes = pd.factorize(frame["outlet_name"])[0].astype(np.int64)
    published = pd.to_datetime(frame["published_at"], utc=True)
    month_index = published.dt.year.to_numpy() * 12 + published.dt.month.to_numpy()
    strata = pd.Series(outlet_codes * 100_000 + month_index, index=frame.index)

    fraction = limit / len(frame)

    rng = np.random.default_rng(seed)
    order = pd.Series(rng.random(len(frame)), index=frame.index)
    rank_in_stratum = order.groupby(strata).rank(method="first")
    stratum_size = strata.map(strata.value_counts())
    quota = np.maximum(1, np.round(stratum_size * fraction))

    sampled = frame[rank_in_stratum <= quota]
    if len(sampled) > limit:
        sampled = sampled.sample(limit, random_state=seed)
    return sampled.sort_values("published_at", kind="stable").reset_index(drop=True)


def cache_processed(frame: pd.DataFrame, name: str, config: Config | None = None) -> Path:
    """Записва междинен резултат в `data/processed`, за да не се смята пак."""
    config = config or get_config()
    path = config.paths.resolved("processed") / f"{name}.parquet"
    frame.to_parquet(path, index=False)
    return path


def read_processed(name: str, config: Config | None = None) -> pd.DataFrame | None:
    """Чете междинен резултат, ако съществува."""
    config = config or get_config()
    path = config.paths.resolved("processed") / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else None


def _resolve_language(raw: pd.DataFrame, dataset: DatasetConfig) -> pd.Series | str:
    """Езикът е или константа, или колона, зададена като `col:<име>`."""
    spec = dataset.language
    if spec.startswith("col:"):
        column = spec[4:]
        if column not in raw.columns:
            raise KeyError(f"датасет '{dataset.name}': липсва колона за език '{column}'")
        return raw[column]
    return spec
