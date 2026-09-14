"""Вериги от заглавия по една и съща тема — общи за S5 и E5.

S5 строеше веригите вътре в себе си и ги губеше с края на пускането; E5
записваше като ограничение, че четвъртото му стъпало — фиксиран ефект по тема —
е невъзможно точно заради това. Тук веригата се строи веднъж, по едни и същи
правила, и се **запазва по `item_id`**, тъй че всеки експеримент я чете, вместо
да я преизчислява или да я имитира.

Какво е „тема“
--------------
Верига от заглавия, всяко от които е на косинусова близост ≥ `ПРАГ` до най-
близкото си предшестващо заглавие в прозорец от `ПРОЗОРЕЦ_Ч` часа. Номерът се
наследява от първата публикация във веригата. Праговете са калибрирани срещу
нулево разпределение (виж `calibration.py`): 0.80 стои дълбоко в опашката на
случайните двойки.

Веригите се строят **вътре в платформа**. Кросплатформеното свързване е
въпросът на S4 и A2 и минава през други прагове.

Кеш
---
`data/interim/теми_<платформа>_w<часове>_t<праг>.parquet` — по един ред на
`item_id`. Параметрите са в името: верига при друг прозорец е друга верига и не
бива да се вземе по погрешка.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .config import Config, get_config
from .timeutils import epoch_seconds

#: Подразбиранията на S5. Държат се тук, за да са едни и същи навсякъде.
ПРОЗОРЕЦ_Ч = 48
ПРАГ = 0.80


def topic_chains(
    vectors: np.ndarray,
    timestamps: np.ndarray,
    outlets: np.ndarray,
    *,
    window_hours: int,
    threshold: float,
) -> dict[str, np.ndarray]:
    """Свързва всяка публикация с най-близката ѝ предшественичка в прозореца.

    Обхожда потока веднъж, като поддържа плъзгащ прозорец — така сложността е
    линейна по броя публикации и квадратична само в рамките на един прозорец.
    Всяка верига получава номер на тема, наследен от първата си публикация.
    Входът трябва да е подреден по време.
    """
    n = len(vectors)
    novelty = np.ones(n, dtype=float)
    is_new = np.ones(n, dtype=bool)
    topic = np.full(n, -1, dtype=np.int64)
    lag_hours = np.full(n, np.nan, dtype=float)
    offset_hours = np.zeros(n, dtype=float)
    follows_self = np.zeros(n, dtype=bool)

    times = epoch_seconds(timestamps)
    window_seconds = window_hours * 3600.0

    next_topic = 0
    topic_start: dict[int, float] = {}
    start = 0

    for i in range(n):
        while times[i] - times[start] > window_seconds:
            start += 1

        if i > start:
            similarities = vectors[start:i] @ vectors[i]
            best = int(np.argmax(similarities))
            best_score = float(similarities[best])
            novelty[i] = 1.0 - best_score

            if best_score >= threshold:
                parent = start + best
                is_new[i] = False
                topic[i] = topic[parent]
                lag_hours[i] = (times[i] - times[parent]) / 3600.0
                offset_hours[i] = (times[i] - topic_start[topic[i]]) / 3600.0
                follows_self[i] = outlets[i] == outlets[parent]

        if is_new[i]:
            topic[i] = next_topic
            topic_start[next_topic] = times[i]
            next_topic += 1

    return {
        "новост": novelty,
        "е_нова_тема": is_new,
        "тема": topic,
        "закъснение_ч": lag_hours,
        "отместване_ч": offset_hours,
        "следва_себе_си": follows_self,
    }


def assign_topics(
    frame: pd.DataFrame,
    config: Config | None = None,
    *,
    window_hours: int = ПРОЗОРЕЦ_Ч,
    threshold: float = ПРАГ,
    progress: Callable[[str], None] | None = None,
) -> pd.Series:
    """Номер на тема за всеки ред на `frame`, подравнен по индекса му.

    Очаква колони `item_id`, `platform`, `published_at`, `title`. Веригите се
    строят поотделно за всяка платформа върху **всичките ѝ публикации в кадъра**,
    а не само върху подадените редове: тема, чиято първа публикация е отпаднала
    от подизвадката, иначе би започнала от втората си и номерът ѝ би зависел от
    това кой я пита. Резултатът е низ „платформа:номер“, за да не се сблъскат
    номерата на две платформи в общо пускане.
    """
    config = config or get_config()
    say = progress or (lambda _m: None)
    нужни = {"item_id", "platform", "published_at", "title"}
    if not нужни <= set(frame.columns):
        raise KeyError(f"липсват колони: {sorted(нужни - set(frame.columns))}")

    резултат = pd.Series(pd.NA, index=frame.index, dtype="string")
    for платформа, част in frame.groupby("platform", dropna=False):
        таблица = _topics_for_platform(
            str(платформа), config, window_hours=window_hours, threshold=threshold, say=say
        )
        if таблица is None:
            continue
        съответствие = част["item_id"].map(таблица["тема"])
        резултат.loc[част.index] = (
            f"{платформа}:" + съответствие.astype("Int64").astype("string")
        ).where(съответствие.notna(), pd.NA)
    return резултат


def _cache_path(config: Config, платформа: str, window_hours: int, threshold: float) -> Path:
    return (
        config.paths.resolved("interim")
        / f"теми_{платформа}_w{window_hours}_t{threshold:.2f}.parquet"
    )


def _topics_for_platform(
    платформа: str,
    config: Config,
    *,
    window_hours: int,
    threshold: float,
    say: Callable[[str], None],
) -> pd.DataFrame | None:
    """Веригите за една платформа, от кеша или построени и записани."""
    път = _cache_path(config, платформа, window_hours, threshold)
    if път.exists():
        таблица = pd.read_parquet(път).set_index("item_id")
        say(f"  теми · {платформа}: {len(таблица):,} от кеша ({път.name})")
        return таблица

    from .embeddings import TextEmbedder

    кадър = pd.read_parquet(
        config.paths.resolved("processed") / "analysis_frame.parquet",
        columns=["item_id", "platform", "published_at", "title", "outlet_name"],
    )
    кадър = кадър[кадър["platform"] == платформа]
    кадър = кадър.dropna(subset=["published_at", "title", "item_id"])
    кадър = кадър[кадър["title"].astype(str).str.strip().str.len() > 0]
    if len(кадър) < 2:
        return None
    кадър = кадър.sort_values("published_at").reset_index(drop=True)

    say(f"  теми · {платформа}: вграждане на {len(кадър):,} заглавия…")
    try:
        embedder = TextEmbedder(config)
        vectors = embedder.encode(кадър["title"].astype(str).tolist())
    except RuntimeError as exc:
        say(f"  теми · {платформа}: {exc}")
        return None

    вериги = topic_chains(
        vectors,
        кадър["published_at"].to_numpy(),
        кадър["outlet_name"].astype(str).to_numpy(),
        window_hours=window_hours,
        threshold=threshold,
    )
    таблица = pd.DataFrame(
        {
            "item_id": кадър["item_id"].to_numpy(),
            "тема": вериги["тема"],
            "е_нова_тема": вериги["е_нова_тема"],
            "новост": вериги["новост"],
        }
    )
    път.parent.mkdir(parents=True, exist_ok=True)
    таблица.to_parquet(път, index=False)
    размер = pd.Series(вериги["тема"]).value_counts()
    say(
        f"  теми · {платформа}: {int(размер.size):,} теми, "
        f"{int((размер > 1).sum()):,} с повече от една публикация; записано в {път.name}"
    )
    return таблица.set_index("item_id")


# ============================================================================
#  Предметни области — клъстери, не вериги (З-7)
# ============================================================================
#
# Веригите отговарят на „същата новина ли е“. Те не отговарят на „какъв вид
# новини отразява този оператор“ — а това е вторият конфундер: две платформи
# могат да се различават по знак на афекта просто защото отразяват различни
# теми. Областта е клъстер на векторните представяния: публикации за
# икономика, за спорт, за международни новини, независимо дали са едно и
# същото събитие.
#
# Броят области не се фиксира наум. Силуетът — критерият на S3 — тук не помага:
# при кратки новинарски заглавия е 0.02–0.04 и расте монотонно с k до ръба на
# мрежата, тоест „избира“ най-голямото k. Затова критерият е **стабилността**:
# ARI между две начални числа върху една и съща извадка. Измерено на 14.09.2026
# с пълен KMeans (n_init = 10): k = 10 → 0.99, 20 → 0.85, 25 → 0.80, 30 → 0.80,
# 40 → 0.66, 60 → 0.81. С MiniBatchKMeans и три старта същото даваше 0.43–0.56
# при всяко k — нестабилността беше на алгоритъма, не на данните. Кривата не е
# монотонна, тъй че „най-голямото k над праг“ избира ръба на мрежата (60) —
# същият капан като λ_E = 0 в C2. Затова: **избира се k с най-висок ARI сред
# вътрешните точки на мрежата**; краищата не се цитират като избор. Силуетът се
# докладва, но не решава. Цялата крива стои в `..._избор_на_k.csv`.
#
# Уебът нарочно не влиза по подразбиране: 3.5 млн. заглавия при 53/с на CPU са
# 18 часа вграждане, а трите употреби (E5, E6, E4) са върху Facebook и YouTube,
# чиито заглавия вече са в кеша от веригите.

#: Мрежата за избор на брой области и размерите на извадките.
ОБЛАСТИ_K = (10, 15, 20, 30, 40, 60)
ОБЛАСТИ_ARI_ПРАГ = 0.80
ОБЛАСТИ_ИЗВАДКА_ЗА_ОБУЧЕНИЕ = 100_000
ОБЛАСТИ_ИЗВАДКА_ЗА_СИЛУЕТ = 20_000
ОБЛАСТИ_ИЗВАДКА_ЗА_СТАБИЛНОСТ = 100_000
ОБЛАСТИ_ЕТИКЕТ_ТЕРМИНИ = 6

#: Платформите, върху които са построени общите области — тези с метрики.
ОБЛАСТИ_ПЛАТФОРМИ = ("facebook", "youtube")


def assign_topic_areas(
    frame: pd.DataFrame,
    config: Config | None = None,
    *,
    k: int | None = None,
    platforms: tuple[str, ...] | None = None,
    progress: Callable[[str], None] | None = None,
) -> pd.Series:
    """Предметна област за всеки ред на `frame`, подравнена по индекса му.

    `platforms` задава върху кои платформи са построени областите. По
    подразбиране — тези в `frame`; но пускане само за Facebook трябва да ползва
    **общите** области за Facebook и YouTube, не свои — иначе „област 07“ значи
    различно нещо в двата разреза и сравнението между платформи вътре в област
    се обезсмисля. Затова експериментите подават `ОБЛАСТИ_ПЛАТФОРМИ` изрично.

    Областите се строят **общо** за платформите, налични в `frame` — една и
    същата област трябва да значи едно и същото във Facebook и в YouTube, иначе
    сравнението между платформи вътре в област е безсмислено. Резултатът е низ
    „област:NN“. Кешът носи k, модела и платформите в името си.
    """
    config = config or get_config()
    say = progress or (lambda _m: None)
    нужни = {"item_id", "platform", "title"}
    if not нужни <= set(frame.columns):
        raise KeyError(f"липсват колони: {sorted(нужни - set(frame.columns))}")
    платформи = tuple(sorted(platforms or frame["platform"].dropna().astype(str).unique()))
    таблица = _areas_for_platforms(платформи, config, k=k, say=say)
    if таблица is None:
        return pd.Series(pd.NA, index=frame.index, dtype="string")
    съответствие = frame["item_id"].map(таблица["област"])
    return ("област:" + съответствие.astype("Int64").astype("string").str.zfill(2)).where(
        съответствие.notna(), pd.NA
    )


def _areas_stem(config: Config, платформи: tuple[str, ...], k: int | str) -> Path:
    from .embeddings import TextEmbedder

    модел = TextEmbedder(config).model_name.split("/")[-1]
    return config.paths.resolved("interim") / f"области_k{k}_{модел}_{'+'.join(платформи)}"


def _areas_for_platforms(
    платформи: tuple[str, ...],
    config: Config,
    *,
    k: int | None,
    say: Callable[[str], None],
) -> pd.DataFrame | None:
    """Областите за набор платформи — от кеша или построени и записани."""
    # При зададено k кешът е по k; при избор по силует — първо се търси „избран“.
    if k is None:
        кандидати = sorted(config.paths.resolved("interim").glob(
            f"области_k*_*_{'+'.join(платформи)}.parquet"
        ))
    else:
        кандидати = [_areas_stem(config, платформи, k).with_suffix(".parquet")]
    for път in кандидати:
        if път.exists():
            таблица = pd.read_parquet(път).set_index("item_id")
            say(f"  области: {len(таблица):,} от кеша ({път.name})")
            return таблица

    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    from .embeddings import TextEmbedder

    кадър = pd.read_parquet(
        config.paths.resolved("processed") / "analysis_frame.parquet",
        columns=["item_id", "platform", "title"],
    )
    кадър = кадър[кадър["platform"].astype(str).isin(платформи)].dropna(subset=["title", "item_id"])
    кадър = кадър[кадър["title"].astype(str).str.strip().str.len() > 0].reset_index(drop=True)
    if len(кадър) < 5_000:
        return None

    say(f"  области: вграждане на {len(кадър):,} заглавия ({', '.join(платформи)})…")
    try:
        vectors = TextEmbedder(config).encode(кадър["title"].astype(str).tolist())
    except RuntimeError as exc:
        say(f"  области: {exc}")
        return None
    vectors = np.asarray(vectors, dtype=np.float32)
    # Косинусова геометрия: векторите се нормират, тъй че евклидовото k-means
    # върху тях е k-means по косинус.
    норми = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.clip(норми, 1e-9, None)

    seed = int(config.project.random_seed)
    rng = np.random.default_rng(seed)
    обучение = rng.choice(len(vectors), size=min(ОБЛАСТИ_ИЗВАДКА_ЗА_ОБУЧЕНИЕ, len(vectors)), replace=False)
    силует_ид = rng.choice(обучение, size=min(ОБЛАСТИ_ИЗВАДКА_ЗА_СИЛУЕТ, len(обучение)), replace=False)

    стаб_ид = rng.choice(len(vectors), size=min(ОБЛАСТИ_ИЗВАДКА_ЗА_СТАБИЛНОСТ, len(vectors)), replace=False)

    def _двойка(кандидат: int):
        m1 = KMeans(n_clusters=кандидат, random_state=seed, n_init=10).fit(vectors[обучение])
        m2 = KMeans(n_clusters=кандидат, random_state=seed + 1, n_init=10).fit(vectors[обучение])
        return m1, float(adjusted_rand_score(m1.predict(vectors[стаб_ид]), m2.predict(vectors[стаб_ид])))

    избор_редове = []
    модели: dict[int, object] = {}
    if k is None:
        say("  области: избор на k по стабилност (ARI при две начални числа)…")
        for кандидат in ОБЛАСТИ_K:
            m1, ari_k = _двойка(кандидат)
            модели[кандидат] = m1
            етикети = m1.predict(vectors[силует_ид])
            с = float(silhouette_score(vectors[силует_ид], етикети)) if len(set(етикети)) > 1 else float("nan")
            избор_редове.append({"k": кандидат, "ARI при две начални числа": round(ari_k, 4), "силует": round(с, 4)})
            say(f"    k = {кандидат}: ARI {ari_k:.3f}, силует {с:.4f}")
        избор = pd.DataFrame(избор_редове)
        вътрешни = избор[(избор["k"] > избор["k"].min()) & (избор["k"] < избор["k"].max())]
        кандидати_k = вътрешни if not вътрешни.empty else избор
        k = int(кандидати_k.loc[кандидати_k["ARI при две начални числа"].idxmax(), "k"])
        say(f"  области: избрано k = {k} (най-висок ARI сред вътрешните точки на мрежата)")

    if k in модели:
        модел = модели[k]
        ari = float(pd.DataFrame(избор_редове).set_index("k").loc[k, "ARI при две начални числа"])
    else:
        модел, ari = _двойка(k)
    области = модел.predict(vectors)
    say(f"  области: k = {k}, стабилност ARI = {ari:.3f}")

    # Етикети: най-характерните леми по log-odds спрямо останалите области.
    етикети = _area_labels(кадър["title"].astype(str), области, k, rng)

    основа = _areas_stem(config, платформи, k)
    таблица = pd.DataFrame({"item_id": кадър["item_id"].to_numpy(), "област": области.astype(int)})
    таблица.to_parquet(основа.with_suffix(".parquet"), index=False)
    размер = pd.Series(области).value_counts().sort_index()
    pd.DataFrame(
        {"област": [f"област:{i:02d}" for i in размер.index], "публикации": размер.to_numpy(),
         "дял": (размер / размер.sum()).round(4).to_numpy(), "етикет": [етикети[i] for i in размер.index]}
    ).to_csv(str(основа) + "_етикети.csv", index=False, encoding="utf-8-sig")
    # Кривата по k се пази както е измерена; избраното k и неговият ARI са
    # отделни колони. (Първата версия презаписваше колоната по k със ARI на
    # избраното — кривата изчезваше от файла.)
    крива = pd.DataFrame(избор_редове or [{"k": k, "ARI при две начални числа": round(ari, 4), "силует": float("nan")}])
    крива["избрано k"] = k
    крива["ARI на избраното k"] = round(ari, 4)
    крива.to_csv(config.paths.resolved("interim") / f"области_избор_на_k_{основа.name.split('_', 2)[-1]}.csv",
                 index=False, encoding="utf-8-sig")
    say(f"  области: {k} области за {len(таблица):,} публикации; записано в {основа.name}.*")
    return таблица.set_index("item_id")


def _area_labels(заглавия: pd.Series, области: np.ndarray, k: int, rng) -> dict[int, str]:
    """Най-характерните леми на всяка област — по log-odds спрямо останалите."""
    import re
    from collections import Counter

    import simplemma

    стоп = {"за", "на", "и", "в", "с", "от", "по", "да", "се", "не", "е", "че", "как",
            "при", "до", "след", "към", "във", "със", "или", "но", "ще", "са", "го",
            "ли", "който", "която", "които", "това", "този", "тази", "тези", "най",
            "the", "of", "and", "to", "in", "видео", "снимки", "новини"}
    извадка = rng.choice(len(заглавия), size=min(200_000, len(заглавия)), replace=False)
    броячи = {i: Counter() for i in range(k)}
    общ = Counter()
    for idx in извадка:
        думи = re.findall(r"[а-яА-Яa-zA-Z]{3,}", str(заглавия.iloc[idx]).lower())
        леми = {simplemma.lemmatize(д, lang="bg") for д in думи} - стоп
        броячи[int(области[idx])].update(леми)
        общ.update(леми)
    общо = sum(общ.values()) or 1
    етикети: dict[int, str] = {}
    for i in range(k):
        n_i = sum(броячи[i].values()) or 1
        # Долен праг по честота: log-odds иначе предпочита дума, срещана десет
        # пъти само в тази област, пред дума, срещана хиляда пъти предимно тук.
        # Етикетът трябва да е характерен И често срещан.
        минимум = max(50, int(0.005 * len(извадка) * (n_i / общо)))
        оценки = {
            л: np.log((c + 1) / n_i) - np.log((общ[л] - c + 1) / (общо - n_i + 1))
            for л, c in броячи[i].items() if c >= минимум
        }
        най = sorted(оценки, key=оценки.get, reverse=True)[:ОБЛАСТИ_ЕТИКЕТ_ТЕРМИНИ]
        етикети[i] = ", ".join(най) if най else "—"
    return етикети
