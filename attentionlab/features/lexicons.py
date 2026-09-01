"""Лексикони за афект, любопитство и внимание.

Български е основният език на корпуса. Заради богатата морфология съвпадението
е по **основа**, не по цяла словоформа: основата `криз` покрива „кризата“,
„кризи“, „кризисен“ без да се изброяват всички форми. Това е компромис — дава
малко фалшиви съвпадения, но покритието е несравнимо по-добро от списък с точни
форми, а лексиконът остава четим и проверим, което за изследването е важно.

Основите са подбрани така, че да са по-дълги от 3 знака — по-късите създават
твърде много случайни съвпадения.
"""

from __future__ import annotations

import re
from functools import lru_cache

# --------------------------------------------------------------------------
#  Български
# --------------------------------------------------------------------------

BG_NEGATIVE = [
    # смърт, насилие, бедствия
    "смърт", "умря", "почина", "загин", "убий", "уби", "убит", "жертв", "ранен",
    "катастроф", "инцидент", "пожар", "наводнен", "земетресен", "бедстви",
    "трагед", "изгор", "удави", "самоуби",
    # конфликт и престъпност
    "война", "воен", "конфликт", "атак", "нападен", "обстрел", "бомб", "терор",
    "скандал", "корупц", "измам", "кражб", "обир", "арест", "задържан",
    "присъд", "прокурор", "разследван", "обвинен", "престъпл", "мафи", "подкуп",
    "насили", "заплах", "изнудв", "контрабанд",
    # обществено недоволство
    "протест", "недоволств", "гняв", "яд", "скара", "спор", "критик", "напрежен",
    "оставк", "уволн", "бойкот", "стачк",
    # страх и риск
    "страх", "тревог", "опасн", "риск", "предупрежд", "паник", "заплаш",
    # икономика и провал
    "срив", "спад", "фалит", "безработ", "инфлац", "поскъпван", "поскъпва",
    "дълг", "провал", "грешк", "проблем", "загуб", "щет", "криз", "рецеси",
    "обедня", "бедност", "недостиг", "дефицит",
    # здраве
    "болест", "заболя", "епидем", "зараз", "вирус", "инфекц", "рак", "тумор",
    "смъртн", "болниц", "интензивн",
    # ограничения
    "забран", "блокир", "санкц", "глоб", "наказан", "ограничен", "спиран",
    "отмен", "прекъсван", "авари",
]

BG_POSITIVE = [
    "успех", "успя", "побед", "спечели", "печалб", "награ", "отлич", "рекорд",
    "ръст", "растеж", "повишен", "поевтин", "подобрен", "напредък", "постижен",
    "надежд", "радост", "щастлив", "щастие", "празник", "честит", "поздрав",
    "спасен", "спаси", "помощ", "подкрепа", "дарен", "дарител", "благодар",
    "откритие", "иновац", "инвестиц", "разви", "шампион", "триумф", "класира",
    "лидер", "признан", "възстанов", "решен", "споразумен", "договор",
    "облекчен", "стабилн", "сигурн", "модерн", "качествен",
]

# Възбуда: активационен заряд независимо от знака.
BG_AROUSAL = [
    "извънредн", "спешн", "шок", "шокира", "потрес", "взрив", "експлоз",
    "паник", "драм", "сензац", "светкавичн", "хаос", "ярост", "бяс", "ужас",
    "кошмар", "невероятн", "изумител", "смая", "изумен", "стъписа", "смразява",
    "жесток", "страховит", "потресаващ", "разтърс", "апокалип", "катаклизъм",
]

BG_INTENSIFIERS = [
    "много", "изключител", "крайно", "напълно", "абсолютно", "тотално",
    "страшно", "ужасно", "невероятно", "огромн", "масов", "драстичн", "рязк",
    "сериозн", "значител", "внушител", "рекордн", "безпрецедентн", "истинск",
]

BG_NEGATIONS = [
    "нито", "никога", "никак", "никой", "нищо", "няма", "липсв", "отказ",
    "невъзможн", "нежелан", "недостатъчн",
]

# Кратките отрицания се проверяват като точни думи, не като основи.
BG_NEGATION_WORDS = {"не", "без", "ни"}

BG_SECOND_PERSON = [
    "твой", "твоя", "твое", "твои", "вашия", "вашата", "вашето", "вашите",
]
BG_SECOND_PERSON_WORDS = {"ти", "теб", "тебе", "вие", "вас", "ваш", "ваша"}

# Информационна празнина: думи, които обещават разкритие напред в текста.
BG_CURIOSITY = [
    "разкри", "разкрити", "тайн", "истинат", "причинат", "решениет", "оказа",
    "оказва", "изненад", "неочакван", "загадъч", "мистери", "сензацион",
    "скрит", "недоказан", "издаде", "проговори", "призна", "призов",
    "предупреди", "обяви", "прогноз", "очаква", "предстои",
]

# Въпросителни и указателни думи — ядрото на „празнината“ в заглавието.
BG_QUESTION_WORDS = {
    "какво", "как", "защо", "кой", "коя", "кое", "кои", "кога", "къде",
    "колко", "каква", "какъв", "какви", "докъде", "дали", "чий",
}
BG_DEICTIC_WORDS = {"ето", "това", "този", "тази", "тези", "тъй", "така"}

# Маркери за формат, които медиите слагат в заглавието, за да привлекат клик.
BG_MEDIA_MARKERS = [
    "видео", "снимки", "снимка", "на живо", "ексклузивно", "първо пред",
    "галери", "аудио", "запис", "документ",
]

# --------------------------------------------------------------------------
#  Английски и немски (за многоезични корпуси)
# --------------------------------------------------------------------------

EN_NEGATIVE = [
    "crisis", "dead", "death", "kill", "victim", "war", "attack", "scandal",
    "corrupt", "fraud", "arrest", "protest", "fear", "danger", "risk", "warn",
    "crash", "loss", "fail", "problem", "disease", "ban", "shock",
]
EN_POSITIVE = [
    "success", "win", "victory", "record", "growth", "improve", "hope", "joy",
    "award", "rescue", "support", "breakthrough", "invest", "solution",
]
EN_AROUSAL = ["breaking", "urgent", "shock", "explos", "panic", "chaos", "horror"]

DE_NEGATIVE = [
    "krise", "tot", "getötet", "opfer", "krieg", "angriff", "skandal",
    "korruption", "betrug", "protest", "angst", "gefahr", "risiko", "warn",
    "verlust", "problem", "krank", "verbot", "schock",
]
DE_POSITIVE = [
    "erfolg", "sieg", "rekord", "wachstum", "verbesser", "hoffnung", "freude",
    "auszeichnung", "rettung", "unterstütz", "durchbruch", "lösung",
]
DE_AROUSAL = ["eilmeldung", "dringend", "schock", "explosion", "panik", "chaos"]


# --------------------------------------------------------------------------
#  Достъп
# --------------------------------------------------------------------------

_STEM_LEXICONS: dict[str, dict[str, list[str]]] = {
    "bg": {
        "negative": BG_NEGATIVE,
        "positive": BG_POSITIVE,
        "arousal": BG_AROUSAL,
        "intensifier": BG_INTENSIFIERS,
        "negation": BG_NEGATIONS,
        "second_person": BG_SECOND_PERSON,
        "curiosity": BG_CURIOSITY,
        "media_marker": BG_MEDIA_MARKERS,
    },
    "en": {
        "negative": EN_NEGATIVE,
        "positive": EN_POSITIVE,
        "arousal": EN_AROUSAL,
        "intensifier": ["very", "extremely", "totally", "absolutely", "massive"],
        "negation": ["never", "without", "none"],
        "second_person": ["your"],
        "curiosity": ["reveal", "secret", "truth", "reason", "surprise", "unexpected"],
        "media_marker": ["video", "photos", "live", "exclusive"],
    },
    "de": {
        "negative": DE_NEGATIVE,
        "positive": DE_POSITIVE,
        "arousal": DE_AROUSAL,
        "intensifier": ["sehr", "extrem", "völlig", "absolut", "massiv"],
        "negation": ["nicht", "kein", "niemals", "ohne"],
        "second_person": ["dein", "ihre", "euer"],
        "curiosity": ["enthüll", "geheim", "wahrheit", "grund", "überrasch"],
        "media_marker": ["video", "fotos", "live", "exklusiv"],
    },
}

_WORD_LEXICONS: dict[str, dict[str, set[str]]] = {
    "bg": {
        "negation": BG_NEGATION_WORDS,
        "second_person": BG_SECOND_PERSON_WORDS,
        "question_word": BG_QUESTION_WORDS,
        "deictic": BG_DEICTIC_WORDS,
    },
    "en": {
        "negation": {"no", "not"},
        "second_person": {"you", "yours"},
        "question_word": {"what", "why", "how", "who", "when", "where"},
        "deictic": {"this", "these", "here"},
    },
    "de": {
        "negation": {"nicht", "kein"},
        "second_person": {"du", "sie", "ihr"},
        "question_word": {"was", "warum", "wie", "wer", "wann", "wo"},
        "deictic": {"dies", "diese", "hier"},
    },
}

# Суперлатив: „най-“ в български, -ste/-sten в немски, best/most в английски.
SUPERLATIVE = re.compile(
    r"(?<!\w)(?:най-\w+|best|worst|most|least|\w+ste[nrms]?)(?!\w)", re.IGNORECASE | re.UNICODE
)

# Повелително наклонение, 2 л. мн.ч. — „вижте“, „научете“, „проверете“.
BG_IMPERATIVE = re.compile(r"(?<!\w)\w{3,}(?:ете|йте)(?!\w)", re.UNICODE)

# Атрибуция в заглавието: „Проф. Георги Рачев: …“ — типичен български модел.
ATTRIBUTION = re.compile(r"^[^:]{3,60}:\s", re.UNICODE)


@lru_cache(maxsize=64)
def stem_matcher(language: str, category: str) -> re.Pattern | None:
    """Компилиран израз, който брои думите, започващи с основа от лексикона."""
    stems = _STEM_LEXICONS.get(language, _STEM_LEXICONS["bg"]).get(category)
    if not stems:
        return None
    # Дългите основи са първи, за да съвпаднат преди по-късите си префикси.
    ordered = sorted((re.escape(s) for s in stems), key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(ordered) + r")\w*", re.IGNORECASE | re.UNICODE)


def word_set(language: str, category: str) -> set[str]:
    """Точни словоформи — за кратки думи, при които основа би дала шум."""
    return _WORD_LEXICONS.get(language, _WORD_LEXICONS["bg"]).get(category, set())


def supported_languages() -> list[str]:
    return sorted(_STEM_LEXICONS)


def lexicon_sizes() -> dict[str, dict[str, int]]:
    """Размерите на лексиконите — влизат в методологичното приложение."""
    return {
        language: {category: len(stems) for category, stems in categories.items()}
        for language, categories in _STEM_LEXICONS.items()
    }


def lexicon_table(language: str = "bg"):
    """Пълното съдържание на лексиконите като таблица — за приложението на текста."""
    import pandas as pd

    rows = []
    for category, stems in _STEM_LEXICONS.get(language, {}).items():
        rows.append(
            {
                "категория": category,
                "тип": "основи",
                "брой": len(stems),
                "елементи": ", ".join(sorted(stems)),
            }
        )
    for category, words in _WORD_LEXICONS.get(language, {}).items():
        rows.append(
            {
                "категория": category,
                "тип": "точни словоформи",
                "брой": len(words),
                "елементи": ", ".join(sorted(words)),
            }
        )
    return pd.DataFrame(rows)
