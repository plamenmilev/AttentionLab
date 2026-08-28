"""Четене и валидация на `config.yaml`.

Конфигурацията е единственото място, което знае за конкретните файлове с
данни. Кодът работи само с каноничната схема, затова смяната на датасет
не изисква промяна в нито един модул.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

Platform = Literal["web", "facebook", "youtube"]
TimestampKind = Literal["iso", "unix_s", "unix_ms"]
FileFormat = Literal["csv", "parquet", "json", "jsonl", "xlsx"]

# Коренът на проекта е родителят на пакета.
ROOT = Path(__file__).resolve().parent.parent


class ProjectConfig(BaseModel):
    name: str = "AttentionLab"
    random_seed: int = 42
    timezone: str = "Europe/Berlin"

    # Периодът на изследването, прилаган върху всички датасети наведнъж:
    # `period_from <= published_at < period_to` по местно време. Събирането
    # оставя единични записи извън обявените граници — 55 от 3.7 млн. Обемът им
    # е нищожен, но те образуват МЕСЕЦ: юли 2026 влизаше в месечните серии с 48
    # записа до месеци с 60 000, и то в самия край, където лостът на всяка
    # регресия е най-голям. В S9 това изкривяваше и дяловете — делът на bTV за
    # „последния месец“ се смяташе от седем публикации.
    #
    # Дотук всеки експеримент се пазеше сам и различно: S2 с праг спрямо
    # медианата, S10 с минимум наблюдения в клетка, B1 с правилото за пълни
    # години. S9 нямаше защита. Границата се заявява веднъж тук.
    period_from: str | None = None
    period_to: str | None = None


class PathsConfig(BaseModel):
    raw: Path = Path("data/raw")
    interim: Path = Path("data/interim")
    processed: Path = Path("data/processed")
    cache: Path = Path("data/cache")
    figures: Path = Path("outputs/figures")
    tables: Path = Path("outputs/tables")

    def resolved(self, name: str) -> Path:
        """Абсолютен път спрямо корена на проекта; папката се създава при нужда."""
        path = getattr(self, name)
        full = path if path.is_absolute() else ROOT / path
        full.mkdir(parents=True, exist_ok=True)
        return full


class TimestampConfig(BaseModel):
    kind: TimestampKind = "iso"
    timezone: str = "Europe/Berlin"


class DatasetConfig(BaseModel):
    name: str
    platform: Platform
    path: Path
    format: FileFormat = "csv"
    demo: bool = False
    read_options: dict[str, Any] = Field(default_factory=dict)
    mapping: dict[str, str] = Field(default_factory=dict)
    timestamp: TimestampConfig = Field(default_factory=TimestampConfig)
    language: str = "de"

    @field_validator("mapping")
    @classmethod
    def _require_core_columns(cls, mapping: dict[str, str]) -> dict[str, str]:
        missing = {"item_id", "outlet_name", "published_at"} - set(mapping)
        if missing:
            raise ValueError(
                f"липсват задължителни съответствия в `mapping`: {sorted(missing)}"
            )
        return mapping

    @property
    def full_path(self) -> Path:
        return self.path if self.path.is_absolute() else ROOT / self.path

    def exists(self) -> bool:
        return self.full_path.exists()


class ImageFeaturesConfig(BaseModel):
    """Признаци от изображения — единствената стъпка, която чете от диска per ред."""

    enabled: bool = True
    #: Таван на броя обработени изображения (`null` = без ограничение).
    max_images: int | None = None
    #: Декодирането на JPEG освобождава GIL, затова нишките дават реално ускорение.
    workers: int = 8
    cache: bool = True


class FeaturesConfig(BaseModel):
    images: ImageFeaturesConfig = Field(default_factory=ImageFeaturesConfig)


class SamplingConfig(BaseModel):
    """Ограничаване на извадката — корпусът е милиони записи."""

    enabled: bool = False
    max_rows_per_dataset: int = 120_000
    strategy: Literal["stratified", "random", "latest"] = "stratified"
    date_from: str | None = None
    date_to: str | None = None

    def describe(self) -> str:
        if not self.enabled:
            return "пълен корпус"
        parts = [f"до {self.max_rows_per_dataset:,} реда/датасет".replace(",", " ")]
        parts.append(f"стратегия „{self.strategy}“")
        if self.date_from or self.date_to:
            parts.append(f"период {self.date_from or '…'} → {self.date_to or '…'}")
        return ", ".join(parts)


class EmbeddingsConfig(BaseModel):
    provider: Literal["local", "tfidf", "voyage"] = "local"
    text_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    # Кросмодалната двойка: изображенията се кодират с оригиналния CLIP, а
    # текстът — с многоезичния енкодер, подравнен към същото пространство.
    # Оригиналният CLIP текстов енкодер е само за английски и на кирилица дава шум.
    clip_image_model: str = "sentence-transformers/clip-ViT-B-32"
    clip_text_model: str = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
    batch_size: int = 32
    normalize: bool = True
    cache: bool = True


class AnnotationConfig(BaseModel):
    enabled: bool = False
    model: str = "claude-opus-5"
    use_batch_api: bool = True
    max_items: int = 1500
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    cache: bool = True

    @property
    def api_key(self) -> str | None:
        return os.environ.get("ANTHROPIC_API_KEY") or None


class StatsConfig(BaseModel):
    n_bootstrap: int = 2000
    n_permutations: int = 2000
    alpha: float = 0.05
    multiple_testing: Literal["bonferroni", "fdr_bh", "none"] = "fdr_bh"
    cv_folds: int = 5
    split: Literal["temporal", "random", "by_outlet"] = "temporal"
    test_size: float = 0.25


class Config(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    datasets: list[DatasetConfig] = Field(default_factory=list)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    annotation: AnnotationConfig = Field(default_factory=AnnotationConfig)
    stats: StatsConfig = Field(default_factory=StatsConfig)

    def dataset(self, name: str) -> DatasetConfig:
        for ds in self.datasets:
            if ds.name == name:
                return ds
        known = ", ".join(d.name for d in self.datasets)
        raise KeyError(f"няма датасет '{name}'; налични: {known}")


def load_config(path: str | Path | None = None) -> Config:
    """Чете конфигурацията от диска. Пътят по подразбиране е `<корен>/config.yaml`."""
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"липсва конфигурационен файл: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config.model_validate(raw)


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Кеширана конфигурация — за да не се чете файлът при всяко извикване."""
    _load_dotenv()
    return load_config()


def _load_dotenv() -> None:
    """Зарежда `.env`, ако е наличен. Липсата му не е грешка."""
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())
