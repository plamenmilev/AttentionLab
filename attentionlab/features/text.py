"""Текстови признаци — операционализация на когнитивните конструкти.

Всяка група тук съответства на конструкт от теоретичната рамка, а не на
„каквото се смята лесно“. Това е важно за аблацията: тя се прави по групи.

* `load`      — когнитивно натоварване при обработка (дължини, четимост, TTR)
* `curiosity` — информационна празнина / clickbait сигнали (Loewenstein)
* `affect`    — валентност и възбуда (лексиконен подход, без обучение)
* `salience`  — повърхностни маркери за привличане на внимание

Езикът се взима от колоната `lang`; лексиконите са в `lexicons.py`. Мерките са
нормализирани (дялове, а не броеве, където има смисъл), за да са сравними между
езици и между платформи с различна дължина на текста.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

from . import lexicons

TEXT_FEATURE_GROUPS: dict[str, list[str]] = {
    "load": [
        "t_chars",
        "t_words",
        "t_avg_word_len",
        "t_avg_sent_len",
        "t_long_word_share",
        "t_type_token_ratio",
        "t_lix",
        "t_comma_density",
        "t_subordination",
    ],
    # Трудност, не дължина (З-9). „Натоварването“ по-горе е дължинно — LIX,
    # дълги думи, изречения; то не улавя понятийната трудност и отпадането на
    # обърнатото U при него не бива да се чете като отпадане на явлението. Тук
    # са трите мерки за трудност, изпълними с наличното: гъстота на числа, дати
    # и мерни единици; гъстота на собствени имена (евристика по главна буква
    # извън началото — не е разпознаване на именувани обекти); дял леми извън
    # ядрото на речника на корпуса (`lemma_frequency.ЯДРО`). Двете неизпълними
    # без външни ресурси — абстрактни съществителни и дълбочина на подчиненост —
    # не са тук и това е записано в задачата, не премълчано.
    "difficulty": [
        "t_numeric_density",
        "t_proper_density",
        "t_rare_lemma_share",
    ],
    # Разделено на две, както конструктите в `pipeline.CONSTRUCT_INDICES`:
    # въпросителното заглавие е стандартният формат на обяснителната
    # журналистика, а недоизказването е примамка. Слети, те дават невярна
    # класация — виж S3 и случая DW.
    #
    # Разликата с конструктите: тук групите служат за **аблация**, тоест
    # въпросът е какво допринася блок признаци, а не какво мери индексът.
    # Затова `t_curiosity_index` и `t_has_number` остават — първият е съставен
    # предимно от сигнали за подмамване (шест от осемте му съставки), вторият
    # носи листиконното „5 неща, които…“. И двата участват в моделите:
    # `t_has_number` е в топ 20 по важност със спад в R² = 0.014.
    "въпросна рамка": [
        "t_has_question",
        "t_question_word",
    ],
    "подмамване": [
        "t_deictic",
        "t_curiosity_lexicon",
        "t_second_person",
        "t_imperative",
        "t_superlative",
        "t_ellipsis",
        "t_has_number",
        "t_curiosity_index",
    ],
    "affect": [
        "t_positive",
        "t_negative",
        "t_valence",
        "t_abs_valence",
        "t_arousal",
        "t_negation",
        "t_intensifier",
    ],
    "salience": [
        "t_upper_share",
        "t_all_caps_words",
        "t_exclamations",
        "t_emoji_count",
        "t_media_marker",
        "t_attribution",
        "t_quote_marks",
        "t_punct_density",
    ],
}

ALL_TEXT_FEATURES: list[str] = [f for group in TEXT_FEATURE_GROUPS.values() for f in group]

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_SENTENCE_RE = re.compile(r"[.!?…]+(?:\s|$)")
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F900-\U0001F9FF"
    "]",
    flags=re.UNICODE,
)
# Числа, дати, проценти и мерни единици: „5,3%“, „12 млн. лв.“, „2024 г.“, „150 km“.
_NUMERIC = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:%|лв\.?|евро|€|\$|млн\.?|млрд\.?|хил\.?|км|km|м\b|кг|kg|"
    r"г\.|ч\.|мин\.?|сек\.?|°|градус[аи]?)?|\b\d{1,2}[./]\d{1,2}(?:[./]\d{2,4})?\b",
    re.IGNORECASE | re.UNICODE,
)
# Дума с главна буква, която не е в началото на изречение, или изцяло с главни
# (ДПС, НАТО). Евристика за собствено име — същата, която лематизацията в A1
# ползва, за да подмине имената. Не е разпознаване на именувани обекти.
_CAPITALISED = re.compile(r"(?<![.!?…]\s)(?<!^)\b[А-ЯA-Z][а-яa-z]{2,}\b|\b[А-ЯA-Z]{2,}\b", re.UNICODE)

# Подчинителни съюзи — груб, но езиково-агностичен индикатор за сложен синтаксис.
_SUBORDINATORS = re.compile(
    r"(?<!\w)(?:който|която|което|които|че|защото|тъй като|въпреки|ако|докато|"
    r"which|that|because|although|while|if|"
    r"welche|dass|weil|obwohl|während|wenn)(?!\w)",
    re.IGNORECASE | re.UNICODE,
)


#: Колко знака от тялото участват в мерките за натоварване.
#
# Ограничението не е техническо, а методологично: уеб записите нямат тяло,
# YouTube имат описание, а Facebook публикациите стигат до няколко хиляди знака.
# Без таван „четимостта“ би измервала преди всичко дължината на публикацията и
# щеше да е несравнима между платформите. Първите ~600 знака съответстват на
# това, което читателят вижда, преди да разгъне текста.
BODY_CHAR_LIMIT = 600


def extract_text_features(
    frame: pd.DataFrame,
    *,
    title_column: str = "title",
    text_column: str = "text",
    default_language: str = "bg",
    body_limit: int = BODY_CHAR_LIMIT,
) -> pd.DataFrame:
    """Изчислява текстовите признаци за таблица в каноничната схема."""
    titles = frame.get(title_column, pd.Series("", index=frame.index)).fillna("")
    bodies = (
        frame.get(text_column, pd.Series("", index=frame.index))
        .fillna("")
        .astype(str)
        .str.slice(0, body_limit)
    )
    languages = (
        frame["lang"].fillna(default_language)
        if "lang" in frame.columns
        else pd.Series(default_language, index=frame.index)
    )

    records = [
        _features_for(str(title), str(body), str(language))
        for title, body, language in zip(titles, bodies, languages)
    ]
    features = pd.DataFrame.from_records(records, index=frame.index)

    for column in ALL_TEXT_FEATURES:
        if column not in features.columns:
            features[column] = 0.0
    return features[ALL_TEXT_FEATURES].astype(float)


def _features_for(title: str, body: str, language: str) -> dict[str, float]:
    # Натоварването се мери върху заглавие + тяло: самото заглавие е твърде
    # къса извадка, за да е стабилна оценката за четимост.
    full = f"{title}. {body}".strip() if body and body != title else title

    title_words = _WORD_RE.findall(title)
    full_words = _WORD_RE.findall(full)
    lowered_title = [w.lower() for w in title_words]
    lowered_full = [w.lower() for w in full_words]

    n_title_words = max(len(title_words), 1)
    n_words = max(len(full_words), 1)
    n_sentences = max(len(_SENTENCE_RE.findall(full)), 1)

    long_words = sum(1 for w in full_words if len(w) > 6)
    letters = sum(1 for ch in full if ch.isalpha())
    uppercase = sum(1 for ch in full if ch.isupper())

    positive = _stem_share(title, language, "positive", n_title_words)
    negative = _stem_share(title, language, "negative", n_title_words)

    question_words = lexicons.word_set(language, "question_word")
    deictic_words = lexicons.word_set(language, "deictic")
    second_person_words = lexicons.word_set(language, "second_person")
    negation_words = lexicons.word_set(language, "negation")

    features: dict[str, float] = {
        # --- когнитивно натоварване ---
        "t_chars": float(len(title)),
        "t_words": float(len(title_words)),
        "t_avg_word_len": float(np.mean([len(w) for w in full_words])) if full_words else 0.0,
        "t_avg_sent_len": n_words / n_sentences,
        "t_long_word_share": long_words / n_words,
        "t_type_token_ratio": len(set(lowered_full)) / n_words,
        # LIX е езиково-агностичен и работи еднакво за кирилица и латиница.
        "t_lix": n_words / n_sentences + 100.0 * long_words / n_words,
        "t_comma_density": full.count(",") / n_sentences,
        "t_subordination": len(_SUBORDINATORS.findall(full)) / n_sentences,
        # --- трудност (З-9): върху заглавието, на дума ---
        "t_numeric_density": len(_NUMERIC.findall(title)) / n_title_words,
        "t_proper_density": _proper_density(title, n_title_words),
        "t_rare_lemma_share": _rare_lemma_share(title),
        # --- любопитство / информационна празнина ---
        "t_has_question": float("?" in title),
        "t_question_word": sum(1 for w in lowered_title if w in question_words) / n_title_words,
        "t_deictic": sum(1 for w in lowered_title if w in deictic_words) / n_title_words,
        "t_curiosity_lexicon": _stem_share(title, language, "curiosity", n_title_words),
        "t_second_person": (
            _stem_share(title, language, "second_person", n_title_words)
            + sum(1 for w in lowered_title if w in second_person_words) / n_title_words
        ),
        "t_imperative": float(len(lexicons.BG_IMPERATIVE.findall(title))) / n_title_words,
        "t_superlative": float(len(lexicons.SUPERLATIVE.findall(title))) / n_title_words,
        "t_ellipsis": float(title.count("…") + title.count("...")),
        "t_has_number": float(any(ch.isdigit() for ch in title)),
        # --- афект ---
        "t_positive": positive,
        "t_negative": negative,
        "t_valence": positive - negative,
        "t_abs_valence": abs(positive - negative),
        "t_arousal": _stem_share(title, language, "arousal", n_title_words),
        "t_negation": (
            _stem_share(full, language, "negation", n_words)
            + sum(1 for w in lowered_full if w in negation_words) / n_words
        ),
        "t_intensifier": _stem_share(full, language, "intensifier", n_words),
        # --- повърхностна забележимост ---
        "t_upper_share": uppercase / max(letters, 1),
        "t_all_caps_words": float(sum(1 for w in title_words if len(w) > 2 and w.isupper())),
        "t_exclamations": float(title.count("!")),
        "t_emoji_count": float(len(_EMOJI_RE.findall(title))),
        "t_media_marker": _stem_share(title, language, "media_marker", n_title_words),
        "t_attribution": float(bool(lexicons.ATTRIBUTION.match(title))),
        "t_quote_marks": float(sum(title.count(q) for q in "\"«»„“”")),
        "t_punct_density": sum(
            1 for ch in title if unicodedata.category(ch).startswith("P")
        ) / max(len(title), 1),
    }

    # Съставен индекс на любопитството: средно на нормализирани сигнали за
    # информационна празнина. Всеки компонент е ограничен до 1, за да не може
    # един силен сигнал да доминира целия индекс.
    features["t_curiosity_index"] = float(
        np.mean(
            [
                features["t_has_question"],
                min(features["t_question_word"] * 4.0, 1.0),
                min(features["t_deictic"] * 4.0, 1.0),
                min(features["t_curiosity_lexicon"] * 4.0, 1.0),
                min(features["t_second_person"] * 4.0, 1.0),
                min(features["t_imperative"] * 4.0, 1.0),
                min(features["t_superlative"] * 4.0, 1.0),
                min(features["t_ellipsis"], 1.0),
            ]
        )
    )
    return features


def _proper_density(title: str, n_title_words: int) -> float:
    """Дял думи с главна буква извън началото на изречение (или изцяло главни)."""
    if not title:
        return 0.0
    хитове = _CAPITALISED.findall(title)
    # Първата дума на заглавието е с главна буква по правило — не се брои,
    # освен ако е изцяло с главни (съкращение).
    първа = title.split()[0] if title.split() else ""
    if първа in хитове and not (len(първа) >= 2 and първа.isupper()):
        хитове.remove(първа)
    return len(хитове) / n_title_words


def _rare_lemma_share(title: str) -> float:
    """Дял на лемите в заглавието извън ядрото на речника на корпуса."""
    from ..lemma_frequency import лематизирай, ядро

    леми = лематизирай(title)
    if not леми:
        return 0.0
    ядрени = ядро()
    return sum(1 for л in леми if л not in ядрени) / len(леми)


def _stem_share(text: str, language: str, category: str, n_words: int) -> float:
    """Дял на думите, чиято основа е в дадения лексикон."""
    matcher = lexicons.stem_matcher(language, category)
    if matcher is None:
        return 0.0
    return len(matcher.findall(text)) / n_words
