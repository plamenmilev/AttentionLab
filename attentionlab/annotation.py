"""Анотация на съдържание с Claude — за конструкти, които лексиконите не хващат.

Тук Claude се използва за това, за което е подходящ: съждения върху смисъл
(рамкиране, тип на информационната празнина, обещана срещу доставена стойност),
а не за ембединги — Anthropic не предлага embeddings endpoint.

Работи през Batch API (50% от цената), с кеш на диска, така че повторните
пускания не струват нищо. Резултатите са структурирани по JSON схема, което
прави анотацията директно използваема като признаци.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import pandas as pd

from .config import Config, get_config

# Кодовата книга е и материалът за методологичната глава: същата дефиниция,
# която би се дала на човешки кодировчик.
CODEBOOK = """\
Ти си кодировчик в изследване по комуникационни науки върху икономиката на \
вниманието. Кодираш заглавия на новинарски публикации по фиксирана кодова книга. \
Не оценяваш дали публикацията е добра или лоша — само описваш формалните ѝ \
характеристики.

Определения:

- information_gap: доколко заглавието обещава информация, която нарочно задържа \
  (0 = напълно информативно заглавие; 1 = чиста примамка без съдържание).
- emotional_valence: емоционален знак (-1 = силно отрицателно; 0 = неутрално; \
  1 = силно положително).
- emotional_arousal: активационен заряд, независим от знака (0 = спокойно; \
  1 = силно активиращо).
- personal_relevance: доколко заглавието се обръща към личния интерес на \
  читателя (0 = абстрактно/институционално; 1 = пряко засяга ежедневието).
- concreteness: доколко твърдението е проверимо и конкретно (0 = мъгляво; \
  1 = конкретни лица, числа, места).
- frame: доминираща рамка — една от: conflict, human_interest, economic, \
  morality, responsibility, other.

Кодирай въздържано: използвай крайните стойности само когато случаят е ясен."""

ANNOTATION_SCHEMA = {
    "type": "object",
    "properties": {
        "information_gap": {"type": "number"},
        "emotional_valence": {"type": "number"},
        "emotional_arousal": {"type": "number"},
        "personal_relevance": {"type": "number"},
        "concreteness": {"type": "number"},
        "frame": {
            "type": "string",
            "enum": [
                "conflict",
                "human_interest",
                "economic",
                "morality",
                "responsibility",
                "other",
            ],
        },
    },
    "required": [
        "information_gap",
        "emotional_valence",
        "emotional_arousal",
        "personal_relevance",
        "concreteness",
        "frame",
    ],
    "additionalProperties": False,
}

ANNOTATION_COLUMNS = [
    "a_information_gap",
    "a_emotional_valence",
    "a_emotional_arousal",
    "a_personal_relevance",
    "a_concreteness",
    "a_frame",
]


@dataclass
class AnnotationRun:
    """Отчет за едно пускане — влиза в приложението на дисертацията."""

    requested: int
    from_cache: int
    annotated: int
    failed: int
    batch_id: str | None = None
    model: str = ""
    cost_note: str = ""


class AnnotationCache:
    """SQLite кеш: sha256(модел + кодова книга + текст) → JSON с кодовете."""

    def __init__(self, path: Path) -> None:
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS annotations (
                key     TEXT PRIMARY KEY,
                model   TEXT NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        self._connection.commit()

    def get_many(self, keys: Sequence[str]) -> dict[str, dict]:
        found: dict[str, dict] = {}
        for start in range(0, len(keys), 500):
            chunk = keys[start : start + 500]
            placeholders = ",".join("?" * len(chunk))
            rows = self._connection.execute(
                f"SELECT key, payload FROM annotations WHERE key IN ({placeholders})", chunk
            ).fetchall()
            found.update({key: json.loads(payload) for key, payload in rows})
        return found

    def put_many(self, items: dict[str, dict], model: str) -> None:
        if not items:
            return
        self._connection.executemany(
            "INSERT OR REPLACE INTO annotations (key, model, payload) VALUES (?, ?, ?)",
            [(k, model, json.dumps(v, ensure_ascii=False)) for k, v in items.items()],
        )
        self._connection.commit()


def annotate(
    frame: pd.DataFrame,
    config: Config | None = None,
    *,
    text_column: str = "title",
    progress: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, AnnotationRun]:
    """Кодира заглавията и връща таблица с колони `a_*` плюс отчет.

    Редовете, които вече са в кеша, не се изпращат повторно. Ако API ключ
    липсва или анотацията е изключена, се връщат само кешираните стойности.
    """
    config = config or get_config()
    settings = config.annotation

    texts = frame[text_column].fillna("").astype(str).tolist()
    keys = [_cache_key(t, settings.model) for t in texts]

    cache_path = config.paths.resolved("cache") / "annotations.sqlite"
    cache = AnnotationCache(cache_path) if settings.cache else None
    cached = cache.get_many(keys) if cache else {}

    pending = [i for i, key in enumerate(keys) if key not in cached and texts[i].strip()]
    pending = pending[: settings.max_items]

    run = AnnotationRun(
        requested=len(texts),
        from_cache=len(cached),
        annotated=0,
        failed=0,
        model=settings.model,
    )

    if not settings.enabled:
        run.cost_note = "анотацията е изключена в config.yaml — ползвани са само кеширани кодове"
    elif not settings.api_key:
        run.cost_note = "липсва ANTHROPIC_API_KEY — ползвани са само кеширани кодове"
    elif pending:
        fresh, batch_id, failed = _call_claude(
            [texts[i] for i in pending], settings, progress=progress
        )
        run.batch_id = batch_id
        run.failed = failed
        run.annotated = len(fresh)
        new_items = {keys[i]: fresh[j] for j, i in enumerate(pending) if j < len(fresh)}
        cached.update(new_items)
        if cache:
            cache.put_many(new_items, settings.model)
        run.cost_note = (
            f"{len(fresh)} нови анотации през {'Batch API (−50%)' if settings.use_batch_api else 'Messages API'}"
        )

    records = [_to_columns(cached.get(key)) for key in keys]
    return pd.DataFrame.from_records(records, index=frame.index), run


def _call_claude(
    texts: list[str], settings, *, progress: Callable[[str], None] | None
) -> tuple[list[dict], str | None, int]:
    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError("липсва пакет anthropic (pip install anthropic)") from exc

    client = anthropic.Anthropic(api_key=settings.api_key)
    say = progress or (lambda _msg: None)

    common = dict(
        model=settings.model,
        max_tokens=1024,
        system=[{"type": "text", "text": CODEBOOK, "cache_control": {"type": "ephemeral"}}],
        output_config={
            "effort": settings.effort,
            "format": {"type": "json_schema", "schema": ANNOTATION_SCHEMA},
        },
    )

    if not settings.use_batch_api:
        results: list[dict] = []
        failed = 0
        for i, text in enumerate(texts):
            try:
                response = client.messages.create(
                    **common, messages=[{"role": "user", "content": _prompt(text)}]
                )
                results.append(_parse(response.content))
            except Exception:
                failed += 1
                results.append({})
            if i % 25 == 0:
                say(f"анотирани {i}/{len(texts)}")
        return results, None, failed

    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    requests = [
        Request(
            custom_id=f"item-{i:06d}",
            params=MessageCreateParamsNonStreaming(
                **common, messages=[{"role": "user", "content": _prompt(text)}]
            ),
        )
        for i, text in enumerate(texts)
    ]

    batch = client.messages.batches.create(requests=requests)
    say(f"партида {batch.id} изпратена ({len(requests)} заявки)")

    while True:
        batch = client.messages.batches.retrieve(batch.id)
        if batch.processing_status == "ended":
            break
        say(f"партида {batch.id}: {batch.processing_status}")
        time.sleep(20)

    # Резултатите се връщат в произволен ред — подреждат се по custom_id.
    by_id: dict[str, dict] = {}
    failed = 0
    for result in client.messages.batches.results(batch.id):
        if result.result.type == "succeeded":
            by_id[result.custom_id] = _parse(result.result.message.content)
        else:
            failed += 1
            by_id[result.custom_id] = {}

    ordered = [by_id.get(f"item-{i:06d}", {}) for i in range(len(texts))]
    return ordered, batch.id, failed


def _prompt(text: str) -> str:
    return f"Кодирай следното заглавие според кодовата книга:\n\n<заглавие>\n{text}\n</заглавие>"


def _parse(content: Iterable) -> dict:
    for block in content:
        if getattr(block, "type", None) == "text":
            try:
                return json.loads(block.text)
            except json.JSONDecodeError:
                return {}
    return {}


def _to_columns(payload: dict | None) -> dict[str, object]:
    payload = payload or {}
    return {
        "a_information_gap": payload.get("information_gap"),
        "a_emotional_valence": payload.get("emotional_valence"),
        "a_emotional_arousal": payload.get("emotional_arousal"),
        "a_personal_relevance": payload.get("personal_relevance"),
        "a_concreteness": payload.get("concreteness"),
        "a_frame": payload.get("frame"),
    }


def _cache_key(text: str, model: str) -> str:
    material = f"{model}\x00{hashlib.sha256(CODEBOOK.encode()).hexdigest()[:16]}\x00{text}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def agreement_with_lexicon(
    annotations: pd.DataFrame, features: pd.DataFrame
) -> pd.DataFrame:
    """Съгласуваност между кодовете на Claude и лексиконните признаци.

    Това е валидационната таблица: ако двата независими подхода се съгласуват,
    признаците мерят конструкта, а не шум.
    """
    from scipy.stats import spearmanr

    pairs = [
        ("a_emotional_valence", "t_valence", "валентност"),
        ("a_emotional_arousal", "t_arousal", "възбуда"),
        ("a_information_gap", "t_curiosity_index", "информационна празнина"),
    ]

    rows = []
    for annotation_column, feature_column, label in pairs:
        if annotation_column not in annotations or feature_column not in features:
            continue
        left = pd.to_numeric(annotations[annotation_column], errors="coerce")
        right = pd.to_numeric(features[feature_column], errors="coerce")
        mask = left.notna() & right.notna()
        if mask.sum() < 20:
            continue
        rho, p_value = spearmanr(left[mask], right[mask])
        rows.append(
            {
                "конструкт": label,
                "n": int(mask.sum()),
                "Spearman ρ": round(float(rho), 4),
                "p": float(p_value),
                "Claude": annotation_column,
                "лексикон": feature_column,
            }
        )
    return pd.DataFrame(rows)
