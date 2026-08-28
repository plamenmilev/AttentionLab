"""Подготовка на български текст: нормализация, стоп-думи, лематизация, N-грами.

Съответства на експеримент A1 от пътната карта. Лематизацията е със `simplemma`
— чист Python, без модел за теглене и без GPU, а качеството на българския е
достатъчно за честотен анализ:

    правителството → правителство      най-добрите → добър
    кризата → криза                    заявиха → заявя

Алтернативите (`stanza`, `classla`) дават по-добра морфология, но искат
невронен модел и са порядък по-бавни — за честотни речници върху милиони
заглавия разликата не оправдава цената.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import Iterable, Sequence

import pandas as pd

# --------------------------------------------------------------------------
#  Стоп-думи
# --------------------------------------------------------------------------
# Функционални думи, които носят граматика, а не съдържание. Списъкът е нарочно
# консервативен: изхвърлят се само служебни части на речта. Думи като „няма“ и
# „не“ **не** са тук, защото отрицанието е част от изследваните конструкти.

STOP_WORDS_BG: frozenset[str] = frozenset(
    """
    а автентичен аз ако ала бе без беше би бивш бивша бившо бил била били било благодаря
    близо бъдат бъде бяха в вас ваш ваша вероятно вече взема ви вие винаги внимава време
    все всеки всички всичко всяка във въпреки върху г ги главен главна главно глас го година
    години годишен д да дали два двама двамата две двете ден днес дни до добра добре добро
    добър докато докога дори досега доста друг друга други е евтин едва един една еднаква
    еднакви еднакъв едно екип ето живот за забавям зад заедно заради засега заспал затова
    защо защото и из или им има имат иска й каза как каква какво както какъв като кога когато
    което които който колко която къде където към лесен лесно ли лош м май малко ме между
    мек мен месец ми много мнозина мога могат може мокър моля момента му н на над назад най
    направи напред например нас насам нашата не него нещо нея ни ние никой нито нищо но
    нов нова нови новина някой някои някога някой някъде няма обаче около освен особено от
    отгоре отново още пак по повече повечето под поне поради после почти прави пред преди
    през при пък първата първи първо пъти равен равна с са сам само се сега си син скоро
    след следващ сме смях според сред срещу сте съм със също т тази така такива такъв там
    твой те тези ти то това тогава този той толкова точно три трябва тук тъй тя тях у утре
    харесва хиляди ч часа че често чрез ще щом юмрук я як
    """.split()
)

# Леми на служебни думи. Нужни са, защото лематизацията се случва **преди**
# филтъра: „ще“ става „ща“, „има“ става „имам“, „беше“ става „съм“ — форми,
# които ги няма в списъка по-горе. Без тях „ща“ излиза най-честата дума в целия
# корпус, което е чиста граматика, а не съдържание.
STOP_LEMMAS_BG: frozenset[str] = frozenset(
    """
    ща бъда съм имам мога трябвам ставам правя казвам искам давам вземам
    """.split()
)

# HTML ентитети, които се срещат в изнесените заглавия.
_HTML_ENTITY = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);")
_URL = re.compile(r"https?://\S+|www\.\S+")
_TOKEN = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", re.UNICODE)


def clean(text: str) -> str:
    """Премахва URL-и, HTML ентитети и излишни интервали. **Пази регистъра.**"""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _URL.sub(" ", text)
    text = _HTML_ENTITY.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize(text: str) -> str:
    """Както `clean`, но и в долен регистър."""
    return clean(text).lower()


def tokenize(text: str, *, keep_case: bool = False) -> list[str]:
    """Разделя на думи; числата и пунктуацията отпадат, тиретата се пазят.

    Тиретата остават нарочно: „най-добрият“ и „министър-председател“ са една
    лексикална единица в българския и разделянето им би било грешка.
    """
    return _TOKEN.findall(clean(text) if keep_case else normalize(text))


def looks_like_proper_noun(token: str, position: int) -> bool:
    """Дали токенът е собствено име и лематизацията трябва да го подмине.

    Евристика по регистър: главна буква извън началото на изречението, или
    изцяло главни букви (САЩ, ЕС, НАТО). Нужна е, защото лематизаторът
    третира имената като нарицателни и ги разваля — „Стара Загора“ става
    „старая загора“, „Русия“ става „рус“, „Велико Търново“ става „велик
    търново“. За честотните речници това е фатално: имената са значителна част
    от новинарските заглавия.

    Цената на евристиката е, че първата дума в заглавието не се разпознава като
    име. Това е приемливо: обратната грешка (разваляне на всяко име) е далеч
    по-скъпа от пропускането на част от първите думи.
    """
    if not token or not token[0].isupper():
        return False
    if token.isupper() and len(token) >= 2:
        return True
    return position > 0


@lru_cache(maxsize=200_000)
def lemma(word: str) -> str:
    """Основна форма на думата. Кешира се — честотните думи се повтарят много."""
    try:
        import simplemma

        return simplemma.lemmatize(word, lang="bg")
    except Exception:
        return word


def preprocess(
    text: str,
    *,
    remove_stopwords: bool = True,
    lemmatize: bool = True,
    min_length: int = 2,
) -> list[str]:
    """Пълната верига за един документ: нормализация → токени → леми → филтър."""
    result = []
    for position, surface in enumerate(tokenize(text, keep_case=True)):
        lowered = surface.lower()
        # Филтърът се прилага и върху повърхностната форма, и върху лемата —
        # едната или другата може да е служебна дума.
        if remove_stopwords and lowered in STOP_WORDS_BG:
            continue

        if lemmatize and not looks_like_proper_noun(surface, position):
            token = lemma(lowered)
        else:
            token = surface

        if len(token) < min_length:
            continue
        if remove_stopwords and (
            token.lower() in STOP_WORDS_BG or token.lower() in STOP_LEMMAS_BG
        ):
            continue
        result.append(token)
    return result


def preprocess_series(
    texts: Iterable[str], **options
) -> pd.Series:
    """Прилага `preprocess` върху колона и връща списък от леми за всеки ред."""
    return pd.Series([preprocess(str(t), **options) for t in texts])


# --------------------------------------------------------------------------
#  N-грами
# --------------------------------------------------------------------------


def ngrams(tokens: Sequence[str], n: int) -> list[str]:
    """N-грами като низове, съединени с интервал."""
    if n <= 1:
        return list(tokens)
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def frequency_table(
    documents: Iterable[Sequence[str]],
    *,
    n: int = 1,
    top: int | None = 200,
    min_count: int = 2,
) -> pd.DataFrame:
    """Честотен речник за дадена дължина на N-грамите.

    Освен суровата честота се връща и `df` — в колко документа се среща
    изразът. Двете заедно различават наистина разпространен израз от такъв,
    който една медия повтаря хиляди пъти.
    """
    counts: Counter[str] = Counter()
    document_frequency: Counter[str] = Counter()
    total_documents = 0

    for tokens in documents:
        total_documents += 1
        grams = ngrams(tokens, n)
        counts.update(grams)
        document_frequency.update(set(grams))

    rows = [
        {
            "израз": gram,
            "честота": count,
            "документи": document_frequency[gram],
            "дял документи": document_frequency[gram] / max(total_documents, 1),
        }
        for gram, count in counts.items()
        if count >= min_count
    ]

    columns = ["израз", "честота", "документи", "дял документи"]
    if not rows:
        # Празен резултат е законен: група с малко документи не преминава прага
        # `min_count`. Без изрична схема тук `sort_values` пада с KeyError и
        # проваля целия експеримент заради една малка група.
        return pd.DataFrame(columns=columns)

    table = pd.DataFrame(rows, columns=columns).sort_values("честота", ascending=False)
    return table.head(top).reset_index(drop=True) if top else table.reset_index(drop=True)


def lexical_stats(documents: Iterable[Sequence[str]]) -> dict[str, float]:
    """Основни лексикални показатели за корпуса."""
    total_tokens = 0
    types: set[str] = set()
    lengths: list[int] = []

    for tokens in documents:
        total_tokens += len(tokens)
        types.update(tokens)
        lengths.append(len(tokens))

    n_documents = max(len(lengths), 1)
    return {
        "документи": float(n_documents),
        "токени": float(total_tokens),
        "различни леми": float(len(types)),
        "type-token ratio": len(types) / max(total_tokens, 1),
        "средна дължина": total_tokens / n_documents,
    }


def entropy(documents: Iterable[Sequence[str]], *, base: float = 2.0) -> float:
    """Лексикална ентропия по Шанън върху разпределението на лемите.

    Висока ентропия = разнообразен речник; ниска = малко думи носят голяма част
    от текста. За B1 това е мярката за „свиване“ на речника във времето.
    """
    import numpy as np

    counts = Counter()
    for tokens in documents:
        counts.update(tokens)
    if not counts:
        return float("nan")

    frequencies = np.array(list(counts.values()), dtype=float)
    probabilities = frequencies / frequencies.sum()
    return float(-np.sum(probabilities * np.log(probabilities) / np.log(base)))


def normalized_entropy(documents: Iterable[Sequence[str]]) -> float:
    """Ентропия, разделена на максимално възможната за същия брой типове.

    Нужна е, защото суровата ентропия расте с размера на речника: две години с
    различен брой публикации не са сравними без нормализация.
    """
    import numpy as np

    counts = Counter()
    for tokens in documents:
        counts.update(tokens)
    if len(counts) < 2:
        return float("nan")

    frequencies = np.array(list(counts.values()), dtype=float)
    probabilities = frequencies / frequencies.sum()
    observed = -np.sum(probabilities * np.log2(probabilities))
    return float(observed / np.log2(len(counts)))
