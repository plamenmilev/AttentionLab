"""Генератор на демонстрационни данни.

Служи за две неща:

1. Проектът да е изпълним от първото пускане, преди истинските датасети да са
   на мястото си.
2. Проверка на самите процедури — данните се генерират с **известни** ефекти
   (обърнато-U за когнитивното натоварване, положителен ефект на любопитството,
   насищане при повторение на тема), така че ако някой експеримент не ги открие,
   грешката е в кода, а не в данните.

Не използвай тези данни за твърдения в дисертацията.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config, get_config

# Истинските коефициенти, вградени в генератора — очакваните резултати.
GROUND_TRUTH = {
    "оптимално когнитивно натоварване (LIX)": 42.0,
    "ефект на любопитството": 0.35,
    "асиметрия на негативността": 0.25,
    "спад при повторение на тема": -0.18,
    "пик на денонощния ритъм (час)": 19,
}

_OUTLETS = {
    "web": ["Tagesschau", "ZDF heute", "WELT", "Bild", "Berliner Zeitung", "Tagesspiegel"],
    "facebook": ["Tagesschau", "ZDF heute", "WELT", "Bild", "rbb24"],
    "youtube": ["Tagesschau", "ZDF heute", "WELT", "DW News", "Euronews"],
}

_TOPICS = [
    ("Bundestag", ["Debatte", "Abstimmung", "Koalition", "Haushalt", "Reform"]),
    ("Energie", ["Strompreis", "Gasspeicher", "Windkraft", "Netzausbau", "Heizung"]),
    ("Wirtschaft", ["Inflation", "Arbeitsmarkt", "Export", "Zinsen", "Insolvenz"]),
    ("Klima", ["Hitzewelle", "Emissionen", "Gletscher", "Dürre", "Gipfel"]),
    ("Sport", ["Bundesliga", "Transfer", "Verletzung", "Finale", "Rekord"]),
    ("Ausland", ["Gipfeltreffen", "Sanktionen", "Wahl", "Krise", "Abkommen"]),
]

_TEMPLATES = [
    "{topic}: {term} sorgt für {tone}",
    "{term} im {topic} — was jetzt wichtig ist",
    "Das ist der Grund, warum {term} plötzlich alle betrifft",
    "{term}: {number} Fakten, die Sie kennen sollten",
    "Warum {term} das {topic}-Jahr verändert",
    "Neue Zahlen zu {term} im Bereich {topic}",
    "{term} — die wichtigsten Entwicklungen im Überblick",
    "Nach {term}: {tone} bei Experten",
]

_TONES_POS = ["Zuversicht", "Hoffnung", "Erfolg", "Fortschritt"]
_TONES_NEG = ["Kritik", "Sorge", "Streit", "Schock", "Warnung"]


def generate_all(config: Config | None = None, *, n_per_platform: int = 1200) -> dict[str, int]:
    """Генерира и записва демо файлове за всички датасети с `demo: true`."""
    config = config or get_config()
    rng = np.random.default_rng(config.project.random_seed)
    written: dict[str, int] = {}

    for dataset in config.datasets:
        if not dataset.demo:
            continue
        frame = _generate_platform(dataset.platform, n_per_platform, rng, dataset.mapping)
        path = dataset.full_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if dataset.format == "csv":
            frame.to_csv(path, index=False, encoding="utf-8")
        else:
            frame.to_parquet(path, index=False)
        written[dataset.name] = len(frame)

    return written


def _generate_platform(
    platform: str, n: int, rng: np.random.Generator, mapping: dict[str, str]
) -> pd.DataFrame:
    outlets = _OUTLETS.get(platform, ["Demo Outlet"])
    start = pd.Timestamp("2025-01-01", tz="UTC")

    # Часовете на публикуване следват реалистичен дневен ритъм.
    hour_weights = np.array(
        [1, 1, 1, 1, 2, 4, 8, 12, 14, 13, 12, 11, 12, 11, 10, 10, 11, 13, 15, 14, 11, 8, 5, 3],
        dtype=float,
    )
    hour_weights /= hour_weights.sum()

    rows = []
    topic_history: list[tuple[int, pd.Timestamp]] = []

    for i in range(n):
        day = int(rng.integers(0, 300))
        hour = int(rng.choice(24, p=hour_weights))
        minute = int(rng.integers(0, 60))
        published = start + pd.Timedelta(days=day, hours=hour, minutes=minute)

        topic_index = int(rng.integers(0, len(_TOPICS)))
        topic, terms = _TOPICS[topic_index]
        term = str(rng.choice(terms))

        is_negative = bool(rng.random() < 0.45)
        tone = str(rng.choice(_TONES_NEG if is_negative else _TONES_POS))
        template = str(rng.choice(_TEMPLATES))
        title = template.format(
            topic=topic, term=term, tone=tone, number=int(rng.integers(3, 12))
        )

        # Сигнали за любопитство се добавят нарочно към част от заглавията.
        curiosity = 0.0
        if rng.random() < 0.25:
            title = title.rstrip(".") + "?"
            curiosity += 0.5
        if rng.random() < 0.15:
            title = f"{title} …"
            curiosity += 0.3

        # Дължината на текста управлява LIX — така се вгражда обърнатото U.
        target_lix = float(rng.normal(42.0, 12.0))
        body = _make_body(rng, target_lix, topic, term)

        # --- вграден истински модел на вниманието ---
        load_penalty = -0.0012 * (target_lix - GROUND_TRUTH["оптимално когнитивно натоварване (LIX)"]) ** 2
        curiosity_effect = GROUND_TRUTH["ефект на любопитството"] * curiosity
        negativity_effect = GROUND_TRUTH["асиметрия на негативността"] * float(is_negative)
        circadian = 0.30 * np.cos(
            2 * np.pi * (hour - GROUND_TRUTH["пик на денонощния ритъм (час)"]) / 24.0
        )

        recent = sum(
            1 for t_index, t_time in topic_history
            if t_index == topic_index and (published - t_time).total_seconds() < 48 * 3600
        )
        saturation = GROUND_TRUTH["спад при повторение на тема"] * min(recent, 5)
        topic_history.append((topic_index, published))
        if len(topic_history) > 400:
            topic_history = topic_history[-400:]

        outlet = str(rng.choice(outlets))
        outlet_scale = 1.0 + 0.6 * (outlets.index(outlet) / max(len(outlets) - 1, 1))

        latent = (
            load_penalty + curiosity_effect + negativity_effect + circadian + saturation
            + float(rng.normal(0, 0.55))
        )
        base = {"web": 9.2, "facebook": 6.4, "youtube": 10.1}[platform]
        engagement = float(np.exp(base * outlet_scale / 1.6 + latent))

        rows.append(
            {
                "_id": f"{platform}-{i:06d}",
                "_outlet": outlet,
                "_published": published.isoformat(),
                "_title": title,
                "_text": body,
                "_url": f"https://example.invalid/{platform}/{i}",
                "_engagement": engagement,
                "_topic": topic,
            }
        )

    frame = pd.DataFrame(rows)
    return _to_platform_columns(frame, platform, mapping, rng)


def _to_platform_columns(
    frame: pd.DataFrame, platform: str, mapping: dict[str, str], rng: np.random.Generator
) -> pd.DataFrame:
    """Преименува към имената на колоните, които конфигурацията очаква."""
    engagement = frame["_engagement"].to_numpy()
    output = pd.DataFrame()

    def put(canonical: str, values) -> None:
        column = mapping.get(canonical)
        if column:
            output[column] = values

    put("item_id", frame["_id"])
    put("outlet_name", frame["_outlet"])
    put("published_at", frame["_published"])
    put("title", frame["_title"])
    put("text", frame["_text"])
    put("url", frame["_url"])
    put("image_path", "")  # демо данните нямат изображения

    put("views", np.round(engagement).astype(np.int64))
    put("likes", np.round(engagement * rng.uniform(0.02, 0.06, len(frame))).astype(np.int64))
    put("comments", np.round(engagement * rng.uniform(0.002, 0.01, len(frame))).astype(np.int64))
    put("shares", np.round(engagement * rng.uniform(0.005, 0.02, len(frame))).astype(np.int64))
    put("reactions", np.round(engagement * rng.uniform(0.03, 0.09, len(frame))).astype(np.int64))
    if platform == "youtube":
        put("duration_s", rng.integers(45, 1800, len(frame)))

    return output


def _make_body(rng: np.random.Generator, target_lix: float, topic: str, term: str) -> str:
    """Съставя текст с приблизително зададена четимост (LIX)."""
    # LIX ≈ думи/изречение + 100 · дял дълги думи. Управляваме и двете.
    words_per_sentence = float(np.clip(target_lix * 0.45, 6, 34))
    long_word_share = float(np.clip((target_lix - words_per_sentence) / 100.0, 0.05, 0.6))

    short_words = ["der", "und", "ist", "auf", "mit", "für", "das", "ein", "hat", "wird"]
    long_words = [
        "Entwicklung", "Verantwortung", "Zusammenarbeit", "Gesetzgebung",
        "Herausforderung", "Untersuchung", "Möglichkeiten", "Auswirkungen",
    ]

    sentences = []
    for _ in range(int(rng.integers(3, 7))):
        n_words = max(4, int(rng.normal(words_per_sentence, 2)))
        words = [
            str(rng.choice(long_words)) if rng.random() < long_word_share
            else str(rng.choice(short_words))
            for _ in range(n_words)
        ]
        words[0] = words[0].capitalize()
        sentences.append(" ".join(words) + ".")

    return f"{topic}: {term}. " + " ".join(sentences)


def ground_truth_frame() -> pd.DataFrame:
    """Вградените ефекти — за сравнение с това, което експериментите намират."""
    return pd.DataFrame(
        [{"параметър": k, "истинска стойност": v} for k, v in GROUND_TRUTH.items()]
    )
