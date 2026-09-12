# %% [markdown]
# # AttentionLab · Facebook анализ в Meta Content Library
#
# Самостоятелен ноутбук за изследователската среда (VRE). **Не изисква нищо от
# локалния проект** — цялата нужна логика е вградена тук.
#
# Причината: Content Library вече съдържа и текста на публикациите, и метриките
# за същите страници. Затова не се налага качване на външни данни навътре, а
# обфускираните `pfbid` идентификатори в нашия корпус стават без значение.
#
# ## Какво произвежда
#
# Само **агрегати**, годни за преглед при изнасяне: коефициенти, корелации,
# групови средни и броеве. Никъде не се изнасят редове на ниво публикация.
#
# ## Два пътя навън
#
# 1. **Файлове** — клетка 9 записва `export_*.csv` плюс описание за рецензента.
#    Минава през обичайния преглед при изнасяне.
# 2. **Ноутбукът** — при изнасяне средата премахва изхода на клетките (`stdout`,
#    HTML, таблици) и запазва код, markdown и **изображения**. Затова клетка 10
#    рисува всички резултати като фигури, а клетка 11 записва отделен ноутбук,
#    в който същите таблици са markdown, а фигурите — вградени изображения.
#    Само това оцелява по този път.
#
# И двата пътя минават през една и съща проверка (`check_disclosure`): таблица
# с прекалено малки групи не излиза нито като файл, нито като изображение.
#
# ## Състояние (12.09.2026)
#
# **Всичките четиринайсет страници са в кеша с дневни прозорци и са сверени.**
# Три обиколки (05–12.09.2026) изтеглиха 540 168 записа срещу 540 058 в
# изнесените таблици — +0.02%, и при нито един от 507-те месеца разликата не
# надхвърля 2%. Двата пътя на получаване дават едно и също върху целия корпус.
# Пълната таблица по страници е в `docs/Experimental Roadmap.md`; клетките на
# обиколките са в историята на хранилището (до 12.09.2026), не в работното дърво.
#
# Първото събиране (184 564 публикации, шест страници) беше **непълно**:
# седмичните прозорци губеха 5–10% тихо. Диагностика върху три седмици на Труд
# го показа — ден по ден API-то връща всичко, седмица наведнъж връща по-малко, а
# върнатото е далеч под тавана, тъй че разделянето никога не се задействаше и
# прозорецът изглеждаше приключен. Затова прозорецът е **един ден**, а прозорец
# се отбелязва като приключен само ако страницирането е стигнало докрай.
#
# `FETCH_ENABLED = False` по подразбиране и **така трябва да остане**: Клетка 2
# строи `posts` от кеша за всичките четиринайсет без нито една заявка. Тегленето
# се включва само ако се добави нова страница или период.
#
# `САМО_ШЕСТТЕ_НА_F1` в Клетка 2 връща старите шест страници (Труд, БНТ, NOVA,
# 24 Часа, БТА, bTV) с пълно покритие — за да се види какво е струвал пропускът
# от 15%, при непроменено всичко останало.
#
# ## Как се пуска
#
# 1. **Клетка 1** — не тегли нищо, само отпечатва какво предлага клиентът в тази
#    версия на средата. Имената на методите за търсене се извличат от самата
#    среда, а не се предполагат: те се менят между версиите.
# 2. **Клетка 2** — извличане с кеш и възобновяване. Всяка страница се проверява
#    по потребителско име преди теглене: търсенето по име веднъж върна канадска
#    телевизия със същото име и изхаби 64 855 записа от квотата.
# 3. **Клетки 3–11** — работят върху стандартизирана таблица и не зависят от
#    версията на API-то.
#
# `pick()` в клетка 2 приема няколко възможни имена за всяко поле и взима
# първото налично — така преименуване на поле в API-то не чупи клетката.

# %%
# ============================================================================
#  КЛЕТКА 1 — Настройка и разузнаване на API-то
# ============================================================================
# Пусни тази клетка първа. Тя не тегли данни — само отпечатва какво реално
# предлага клиентът в тази версия на средата. Пътищата за търсене се различават
# между версиите и по-добре да ги видим, отколкото да ги гадаем.

import inspect
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from metacontentlibraryapi import MetaContentLibraryAPIClient as client

client.set_default_version(client.LATEST_VERSION)


# Клиентът е тънка HTTP обвивка: `get(path, params)` и страниране през
# `has_next_page` / `query_next_page`. Няма предметни методи, затова пътищата и
# параметрите се четат от самата спецификация.

spec = client.openapi_spec()
paths = spec.get("paths", {})
print(f"версия: {client.LATEST_VERSION} | пътища в спецификацията: {len(paths)}\n")


def resolve_ref(node):
    """Разгръща `$ref` към компонентите на спецификацията.

    Без това параметрите изглеждат празни: OpenAPI обикновено ги описва веднъж
    в `components/parameters` и после реферира към тях.
    """
    seen = 0
    while isinstance(node, dict) and "$ref" in node and seen < 10:
        target = spec
        for part in node["$ref"].lstrip("#/").split("/"):
            target = target.get(part, {}) if isinstance(target, dict) else {}
        node = target
        seen += 1
    return node if isinstance(node, dict) else {}


def path_parameters(path: str, verb: str = "get") -> set[str]:
    """Всички параметри на пътя — от операцията и от нивото на пътя."""
    entry = paths.get(path) or {}
    names: set[str] = set()

    for source in (entry.get(verb, {}).get("parameters", []), entry.get("parameters", [])):
        for parameter in source or []:
            parameter = resolve_ref(parameter)
            if parameter.get("name"):
                names.add(parameter["name"])

    # Някои операции описват аргументите като тяло на заявката, не като query.
    body = resolve_ref(entry.get(verb, {}).get("requestBody", {}))
    for content in (body.get("content") or {}).values():
        schema = resolve_ref(content.get("schema", {}))
        names.update((schema.get("properties") or {}).keys())

    return names


rows = []
for path, operations in sorted(paths.items()):
    for verb in ("get", "post"):
        if verb not in operations:
            continue
        parameters = sorted(path_parameters(path, verb))
        rows.append(
            {
                "път": path,
                "метод": verb.upper(),
                "параметри": ", ".join(parameters)[:110] or "—",
            }
        )

catalogue = pd.DataFrame(rows)
print(catalogue.to_string(index=False))

# Пътищата, които изглеждат свързани с публикации във Facebook — оттук се
# избира този за клетка 2.

#: Параметрите, по които се разпознава endpoint за търсене. API-то изисква поне
#: един от тях, така че пътят, който ги обявява, е търсеният.
SEARCH_PARAMETERS = {"q", "link", "surface_ids", "post_ids", "page_ids", "search_terms"}

#: Наставки на служебни варианти на основния път. `/job` е особено коварна:
#: по-къса е от нищо друго и печели при избор „най-краткият“, а приема нула
#: параметри, защото е за асинхронни задачи, а не за търсене.
SUFFIX_BLOCKLIST = ("estimate", "count", "summary", "job", "status", "results", "download")


def pick_path(*keywords: str) -> str | None:
    """Endpoint-ът за търсене на дадена същност.

    Първо по обявените параметри, и едва ако спецификацията мълчи — по дължина.
    """
    matches = [
        path for path in paths
        if all(word in path.lower() for word in keywords)
        and not path.rstrip("/").endswith(SUFFIX_BLOCKLIST)
        and "{" not in path  # пътища с параметър в адреса са за единичен запис
        and "get" in (paths[path] or {})
    ]
    if not matches:
        return None
    # Повече обявени параметри за търсене печели; при равенство — по-краткият път.
    return max(matches, key=lambda p: (len(SEARCH_PARAMETERS & path_parameters(p)), -len(p)))


FACEBOOK_POST_PATH = pick_path("facebook", "post")
FACEBOOK_PAGE_PATH = pick_path("facebook", "page")
print(f"\nпубликации: {FACEBOOK_POST_PATH}")
print(f"страници:   {FACEBOOK_PAGE_PATH}")

# Диагностика: ако изборът пак сгреши, тези редове показват върху какво е бил
# направен, без да се налага да четем цялата спецификация.
print("\nвсички пътища с „facebook“:")
for path in sorted(p for p in paths if "facebook" in p.lower()):
    verbs = ",".join(v.upper() for v in ("get", "post") if v in paths[path])
    declared = sorted(path_parameters(path)) or sorted(path_parameters(path, "post"))
    print(f"  {path:<40} [{verbs or '—'}]  {', '.join(declared)[:80] or 'без обявени параметри'}")

# %%
# ============================================================================
#  КЛЕТКА 2 — ИЗВЛИЧАНЕ НА ДАННИТЕ  ⚠ ХАРЧИ КВОТА, КОГАТО FETCH_ENABLED
# ============================================================================
#
# Целта е една: да произведе DataFrame `posts` със следните колони.
#
#     page_name      str        име на страницата
#     created_time   datetime   момент на публикуване (UTC)
#     text           str        текст на публикацията
#     reactions      float      общ брой реакции
#     comments       float      брой коментари
#     shares         float      брой споделяния
#
# Всичко след тази клетка работи върху тази таблица и не зависи от начина, по
# който е получена.

#: Всичките четиринайсет страници, подредени по обем възходящо (броят е от
#: изнесените таблици за същия период). Редът има значение само при теглене:
#: първата приключила страница показва колко струва едно извличане, преди
#: бюджетът да е похарчен за големите.
PAGES = {
    "DW": "https://www.facebook.com/dw.bulgarian",                    # 11 988
    "Труд": "https://www.facebook.com/trud.bg/",                      # 15 877
    "БНР Новини": "https://www.facebook.com/bnradio",                 # 19 726
    "Bloomberg": "https://www.facebook.com/BloombergTVBG",            # 23 891
    "БНТ Новини": "https://www.facebook.com/novinite.bnt/",           # 24 073
    "Новините на NOVA": "https://www.facebook.com/novinite.nova/",    # 26 502
    "Блиц": "https://www.facebook.com/blitz.bg",                      # 33 868
    "Euronews Bulgaria": "https://www.facebook.com/bg.euronews",      # 33 595
    "БТА": "https://www.facebook.com/BulgarianNewsAgency",            # 36 553
    "24 Часа": "https://www.facebook.com/24chasa/",                   # 43 511
    "БГНЕС": "https://www.facebook.com/NewsBGNES",                    # 47 465
    "Bulgaria ON AIR": "https://www.facebook.com/BulgariaONAIR",      # 64 856
    "Евроком": "https://www.facebook.com/EurocomNews",                # 75 237
    "bTV Новините": "https://www.facebook.com/btvnews/",              # 82 916
}

#: Шестте страници на първото F1 (184 564 публикации при седмични прозорци).
#: При True `posts` е същият разрез, но с пълно покритие — единственото, което
#: се е сменило, е извличането. Така се мери какво е струвал пропускът от 15%.
F1_ШЕСТ = ("Труд", "БНТ Новини", "Новините на NOVA", "24 Часа", "БТА", "bTV Новините")
САМО_ШЕСТТЕ_НА_F1 = False
if САМО_ШЕСТТЕ_НА_F1:
    PAGES = {name: url for name, url in PAGES.items() if name in F1_ШЕСТ}

#: Официалните сайтове — най-силният филтър при търсене на страница.
#: Показваните имена се повтарят между десетки страници; домейнът — не.
#: Ползва се само ако страница липсва в KNOWN_SURFACE_IDS; сега там са всички.
WEBSITES = {
    "DW": "dw.com",
    "Труд": "trud.bg",
    "БНР Новини": "bnrnews.bg",
    "Bloomberg": "bloombergtv.bg",
    "БНТ Новини": "bntnews.bg",
    "Новините на NOVA": "nova.bg",
    "Блиц": "blitz.bg",
    "Euronews Bulgaria": "euronewsbulgaria.com",
    "БТА": "bta.bg",
    "24 Часа": "24chasa.bg",
    "БГНЕС": "bgnes.bg",
    "Bulgaria ON AIR": "bgonair.bg",
    "Евроком": "eurocom.bg",
    "bTV Новините": "btvnovinite.bg",
}

#: Име на страницата, когато се различава от каноничното име на медията.
#: Търсенето пита с името, под което страницата се представя; всичко останало
#: — таблици, сравнения, регистър — остава на каноничното, за да не се разминат.
#: Източник: полето `name` във `sources.yaml`, сверено със surface.name в
#: изнесените таблици.
ИМЕНА_ЗА_ТЪРСЕНЕ = {
    "Bloomberg": "Bloomberg TV Bulgaria",
    "DW": "DW Български",
    "Блиц": "Blitz.bg",
    "БНР Новини": "БНР",
    "БНТ Новини": "Новините на БНТ",
    "Евроком": "Новините на Евроком",
}

START_DATE = "2023-07-01"
END_DATE = "2026-06-30"

#: Съответствие „наше име на поле“ → „възможни имена в отговора“.
#: Различните версии връщат различни имена; вземаме първото налично.
FIELD_ALIASES = {
    "created_time": ("creation_time", "created_time", "created_at", "timestamp"),
    "text": ("text", "message", "post_text", "content"),
    "reactions": ("reaction_count", "reactions", "total_reactions"),
    "comments": ("comment_count", "comments", "comments_count"),
    "shares": ("share_count", "shares", "shares_count", "reshare_count"),
    # Пробата показа, че `statistics` носи разбивка по вид реакция и брой
    # показвания. Записваме ги, защото се плащат заедно с останалото: повторно
    # изтегляне заради пропуснато поле би струвало още веднъж цялата квота.
    #
    # Смисълът им е различен от сбора: „ядосан“ и „тъжен“ измерват емоционалния
    # **отклик** на публиката, а не обема внимание. За хипотезата за
    # негативността това е пряката мярка, а не заместител.
    "views": ("views",),
    # Кога е обновено измерването на показванията. Без него `views` е моментна
    # снимка с неизвестна давност, а корекцията за възраст мълчаливо приема, че
    # всички са мерени в един и същи момент.
    "views_measured_at": ("views_date_last_refreshed",),
    "likes": ("like_count",),
    "love": ("love_count",),
    "haha": ("haha_count",),
    "wow": ("wow_count",),
    "sad": ("sad_count",),
    "angry": ("angry_count",),
    "care": ("care_count",),
    "lang": ("lang",),
    "content_type": ("content_type",),
}


def pick(record: dict, aliases: tuple[str, ...]):
    """Първата налична стойност измежду възможните имена на полето."""
    for key in aliases:
        if key in record and record[key] is not None:
            return record[key]
    # Част от версиите влагат метриките в отделен обект.
    for container in ("statistics", "stats", "metrics", "insights"):
        nested = record.get(container)
        if isinstance(nested, dict):
            for key in aliases:
                if key in nested and nested[key] is not None:
                    return nested[key]
    return None


def link_title(record: dict) -> str:
    """Заглавието от прегледа на споделената връзка.

    При публикация с гол линк потребителят вижда точно него — текст има, просто
    не е написан от редакцията. Полето е вложен обект и `pick` не го достига.
    """
    attachment = record.get("link_attachment")
    if not isinstance(attachment, dict):
        return ""
    for key in ("title", "name", "caption", "description"):
        value = attachment.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def to_rows(records, page_name: str) -> list[dict]:
    """Привежда отговора на API-то към нашата канонична таблица."""
    rows = []
    for record in records:
        if not isinstance(record, dict):
            record = dict(record)
        row = {"page_name": page_name}
        for column, aliases in FIELD_ALIASES.items():
            row[column] = pick(record, aliases)
        row["text"] = row.get("text") or ""
        row["link_title"] = link_title(record)
        rows.append(row)
    return rows


POST_PATH = FACEBOOK_POST_PATH or "/facebook/posts"
PAGE_PATH = FACEBOOK_PAGE_PATH or "/facebook/pages"

#: API-то изисква поне един от [q, link, post_ids, surface_ids]. За „всички
#: публикации на дадена страница“ правилният е `surface_ids` — идентификаторът
#: на страницата в Content Library. Него го нямаме, имаме URL-и, затова първо
#: минаваме през endpoint-а за страници.
WANTED_FIELDS = "id,creation_time,text,statistics,surface"


def supported(path: str, params: dict) -> dict:
    """Изчиства параметрите, които този път не приема.

    Ако спецификацията не обявява нищо (среща се при някои версии), изпращаме
    всичко: по-добре е API-то да отхвърли излишен параметър с ясно съобщение,
    отколкото ние да премахнем задължителния и да получим „missing parameters“.
    """
    accepted = path_parameters(path)
    if not accepted:
        return params
    return {k: v for k, v in params.items() if k in accepted}


def as_records(response) -> list[dict]:
    """Извлича списъка записи от HTTP отговора, каквато и да е обвивката."""
    try:
        payload = response.json()
    except Exception:
        return []
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("data", "results", "records"):
            if isinstance(payload.get(key), list):
                return payload[key]
        # Голяма заявка може да върне асинхронна задача вместо данни.
        job_id = payload.get("job_id") or payload.get("id")
        if job_id and "data" not in payload:
            print(f"    отговорът изглежда като задача ({job_id}); ключове: {sorted(payload)}")
    return []


def call(path: str, params: dict, estimate: bool = False, retries: int = 2):
    """GET със смислена диагностика вместо суров traceback.

    502/503/504 идват от шлюза, не от заявката — при дълги серии страници се
    появяват редовно и са преходни, затова се повтарят вместо да спрат всичко.
    """
    for attempt in range(retries + 1):
        try:
            return client.get(path=path, params=params, estimate=estimate)
        except Exception as error:
            message = str(error)
            transient = any(code in message for code in ("502", "503", "504", "Timeout"))
            if transient and attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            print(f"    ✗ {type(error).__name__}: {message[:200]}")
            return None


def collect(response, *, max_pages: int = 10_000) -> list[dict]:
    """Всички страници на един резултат. Пълнотата се чете от `collect.complete`.

    Прекъсването при грешка е нарочно: върнатото дотук е валидно. Но досега то
    беше и **невидимо** за викащия — прозорецът се отбелязваше като приключен и
    при частичен резултат, а следващо пускане го прескачаше завинаги. Затова
    сега пълнотата се съобщава изрично.
    """
    collect.complete = True
    if response is None:
        collect.complete = False
        return []
    records = as_records(response)
    pages = 1
    while pages < max_pages:
        try:
            if not client.has_next_page(response):
                break
            response = client.query_next_page(response)
        except Exception as error:
            print(f"    ⚠ страницирането спря на страница {pages}: {type(error).__name__}")
            collect.complete = False
            break
        records += as_records(response)
        pages += 1
    else:
        collect.complete = False  # изчерпан таван на страници, не естествен край
    return records


collect.complete = True


# --- 1. Намиране на surface_id по URL на страницата ------------------------
print(f"страници: {PAGE_PATH}")
print(f"  приема: {sorted(path_parameters(PAGE_PATH))}\n")

page_accepts = path_parameters(PAGE_PATH)

#: Потвърдени идентификатори — извлечени от `surface.id` в изнесените таблици
#: на Content Library, не от търсене. Търсенето по име не е детерминирано и три
#: пъти върна грешната страница; изнесеният файл носи идентификатора на самата
#: страница, от която е направен, тъй че е доказателство, а не предположение.
#:
#: Сверени с VRE при обиколката от 05.09.2026: DW, БНТ и NOVA съвпадат до цифра.
KNOWN_SURFACE_IDS: dict[str, str] = {
    "24 Часа": "1541489453300928",          # @24chasa
    "Bloomberg": "665481305678389",         # @BloombergTVBG
    "Bulgaria ON AIR": "325802170033411",   # @BulgariaONAIR
    "DW": "1713043089176884",               # @dw.bulgarian
    "Euronews Bulgaria": "644371764472804", # @bg.euronews
    "bTV Новините": "363079729667721",      # @btvnews
    "БГНЕС": "153154481158903",             # @NewsBGNES
    "БНР Новини": "793133692639689",        # @bnradio — „БНР - Българско национално радио“
    "БНТ Новини": "374424638886984",        # @novinite.bnt — „По света и у нас“
    "БТА": "3710149269238836",              # @BulgarianNewsAgency
    "Блиц": "402550816058578",              # @blitz.bg
    "Евроком": "407247691910104",           # @EurocomNews
    "Новините на NOVA": "1575309353225978", # @novinite.nova
    "Труд": "740018527933159",              # @trud.bg
}

#: Търсенето по име връща хиляди кандидати. Обхождат се само първите няколко
#: страници: правилната е сред най-релевантните или изобщо не е в резултата.
LOOKUP_PAGES = 3
LOOKUP_LIMIT = 50


def surface_id_of(record: dict) -> str | None:
    for key in ("id", "surface_id", "page_id"):
        if isinstance(record.get(key), (str, int)):
            return str(record[key])
    return None


def match_score(record: dict, username: str, name: str, website: str | None) -> int:
    """Колко добре кандидатът съответства на търсената страница.

    Точното потребителско име е единственият надежден признак — показваните
    имена се повтарят между десетки страници (официални, фенски, регионални).
    """
    values = {str(record.get(k, "")).lower().rstrip("/").rsplit("/", 1)[-1]
              for k in ("username", "page_url", "url", "website", "link")}
    if username.lower() in values:
        return 3

    display = str(record.get("name", "")).strip().lower()
    site = str(record.get("website", "")).lower()
    domain = (website or "").lower()
    # Домейнът плюс съвпадащо име е също толкова еднозначно, колкото
    # потребителското име — официалната страница сочи към собствения си сайт.
    if domain and domain in site and display == name.lower():
        return 3
    if display == name.lower() or display == username.lower():
        return 2
    if domain and domain in site:
        return 2
    if record.get("is_verified"):
        return 1
    return 0


def find_surface(name: str, url: str) -> tuple[str, dict] | None:
    """Търси страницата и връща най-добре съответстващия кандидат.

    Опитите вървят от най-стеснения към най-широкия: домейн, после
    верифицирана страница по име, и чак накрая свободно търсене.
    """
    username = url.rstrip("/").split("/")[-1]
    website = WEBSITES.get(name)
    # Каноничното име на медията и името на страницата не винаги съвпадат:
    # у нас медията е „БНР Новини“, а страницата се казва просто „БНР“ — и
    # търсенето по каноничното име не я намира. Затова заявката ползва името,
    # под което страницата се представя, а каноничното остава ключ на всичко
    # останало, за да не се разминат таблиците.
    name = ИМЕНА_ЗА_ТЪРСЕНЕ.get(name, name)

    queries: list[dict] = [{"q": username}]
    if website:
        queries.append({"website": website})
        queries.append({"q": name, "website": website})
    queries.append({"q": name, "is_verified": True})
    queries.append({"q": name})

    if page_accepts:
        queries = [q for q in queries if set(q) <= page_accepts] or queries

    best: tuple[int, str, dict] | None = None
    for query in queries:
        params = dict(query)
        if "limit" in page_accepts:
            params["limit"] = LOOKUP_LIMIT
        response = call(PAGE_PATH, params)
        # Само първите страници — не целият резултат от търсенето.
        for record in collect(response, max_pages=LOOKUP_PAGES):
            surface_id = surface_id_of(record)
            if not surface_id:
                continue
            score = match_score(record, username, name, website)
            if best is None or score > best[0]:
                best = (score, surface_id, record)
            if score == 3:  # точно съвпадение — няма смисъл да се търси повече
                return surface_id, record
        if best and best[0] >= 2:
            break
    return (best[1], best[2]) if best else None


def show_candidates(name: str, url: str, top: int = 20) -> None:
    """Отпечатва кандидатите, за да се избере правилната страница на ръка.

    Автоматичният избор вече сгреши веднъж — затова при всяко несигурно
    съвпадение решението се връща на човек, вместо да се допълва с още
    евристики, които утре ще сгрешат другаде.
    """
    website = WEBSITES.get(name)
    name = name
    print(f"\n  кандидати за „{name}“:")

    seen: set[str] = set()
    shown = 0
    for query in ([{"website": website}] if website else []) + [
        {"q": name, "is_verified": True},
        {"q": name},
    ]:
        params = {k: v for k, v in query.items() if not page_accepts or k in page_accepts}
        if "limit" in page_accepts:
            params["limit"] = LOOKUP_LIMIT
        for record in collect(call(PAGE_PATH, params), max_pages=1):
            surface_id = surface_id_of(record)
            if not surface_id or surface_id in seen:
                continue
            seen.add(surface_id)
            flag = "✓" if record.get("is_verified") else " "
            print(
                f"    {flag} {surface_id:>18}  {str(record.get('name', ''))[:34]:<34}"
                f"  {str(record.get('website', ''))[:30]}"
            )
            shown += 1
            if shown >= top:
                return
    if not shown:
        print("    (нищо намерено — провери домейна в WEBSITES)")


surfaces: dict[str, str] = {}
unresolved: list[str] = []

for name, url in PAGES.items():
    if KNOWN_SURFACE_IDS.get(name):
        surfaces[name] = KNOWN_SURFACE_IDS[name]
        print(f"  · {name} → {surfaces[name]}  (потвърден)")
        continue

    if name in KNOWN_SURFACE_IDS:
        # Изрично неизвестен: не гадаем, защото грешната страница струва
        # квота и — по-лошо — влиза незабелязано в резултатите.
        unresolved.append(name)
        print(f"  ? {name}: изрично неизвестен идентификатор — пропуска се")
        show_candidates(name, url)
        continue

    found = find_surface(name, url)
    score = (
        match_score(
            found[1],
            url.rstrip("/").split("/")[-1],
            name,
            WEBSITES.get(name),
        )
        if found
        else -1
    )

    # Само еднозначно съвпадение влиза в данните автоматично. Всичко под това
    # се показва като списък за ръчен избор — една грешна страница обезсмисля
    # цялата колона за тази медия.
    if found and score >= 3:
        surfaces[name] = found[0]
        print(f"  ✓ {name} → {found[0]}  ({found[1].get('name', '')})")
    else:
        unresolved.append(name)
        print(f"  ? {name}: няма еднозначно съвпадение")
        show_candidates(name, url)

print(f"\nнамерени: {len(surfaces)} от {len(PAGES)}")
if unresolved:
    print(
        f"Избери верните id за {', '.join(unresolved)} от списъците по-горе "
        "и ги впиши в KNOWN_SURFACE_IDS, после пусни клетката пак."
    )
print("\nЗа повторимост — впиши това в KNOWN_SURFACE_IDS:")
for name, surface_id in surfaces.items():
    print(f'    "{name}": "{surface_id}",')

# --- 2. Проба върху една страница ------------------------------------------
print(f"\nпубликации: {POST_PATH}")
print(f"  приема: {sorted(path_parameters(POST_PATH))}\n")

if surfaces:
    first_name = next(iter(surfaces))
    probe_params = {
        "surface_ids": surfaces[first_name],
        "since": START_DATE,
        "until": END_DATE,
        "fields": WANTED_FIELDS,
    }
    # Махаме параметрите, които този път не обявява — но `surface_ids` остава
    # винаги, защото без него заявката няма как да е валидна.
    probe_params = supported(POST_PATH, probe_params) | {"surface_ids": surfaces[first_name]}
    if "limit" in path_parameters(POST_PATH):
        # Пробата служи само да покаже имената на полетата. Без изричен таван
        # тя би изтеглила цял резултат — а квотата се харчи и за него.
        probe_params["limit"] = 5

    print(f"проба ({first_name}): {probe_params}")
    probe_response = call(POST_PATH, probe_params)
    probe_records = as_records(probe_response) if probe_response is not None else []

    if probe_records:
        record = probe_records[0]
        print(f"  {len(probe_records)} записа")
        print(f"  полета: {', '.join(sorted(record))}")
        statistics = record.get("statistics")
        if isinstance(statistics, dict):
            print(f"  в statistics: {', '.join(sorted(statistics))}")
    elif probe_response is not None:
        print(f"  без записи: {probe_response.text[:300]}")

    # --- 4. Пълно извличане ------------------------------------------------
    #
    # Един резултат се изчерпва на RESULT_CAP записа, независимо от периода.
    #
    # Отговорът **не е подреден по време**: една заявка за целия период връща
    # записи, разпръснати из цялата му дължина. Затова е невъзможно да се върви
    # по времева ос — няма граница, която да се мести смислено.
    #
    # Работи само разделяне на непресичащи се прозорци, достатъчно малки, че
    # всеки да се побира под тавана. Тогава всеки запис се изтегля точно веднъж
    # и разходът към квотата е равен на броя публикации.
    RESULT_CAP = 1000

    #: Размер на прозореца. **Един ден, не седем.**
    #:
    #: Седмичните прозорци губеха 5–10% от публикациите тихо. Диагностика
    #: върху три седмици на Труд го показа (клетката е в историята на
    #: хранилището; числата ѝ стоят тук, защото те са аргументът):
    #:
    #:     седмица       интерфейс   седмична заявка   ден по ден
    #:     2024-03-04        82            74             82
    #:     2025-01-06       115           104            115
    #:     2025-09-01       109           104            109
    #:
    #: Загубата е детерминирана — две еднакви заявки дават едно и също — и
    #: изчезва при дневен прозорец. Числата 74 и 104 са далеч под `RESULT_CAP`,
    #: тъй че разделянето при опиране в тавана никога не се задействаше:
    #: прозорецът изглеждаше напълно обработен. Оттам идваха липсващите 15%.
    WINDOW_DAYS = 1

    #: Квотата се мери в **изтеглени записи** за подвижен седемдневен прозорец,
    #: а не в заявки и не в уникални записи: един и същи запис, взет два пъти,
    #: се брои два пъти. Затова кешът е важен — той пази вече платеното.
    #:
    #: Двете числа са нарочно разделени: първото е състояние на света, второто —
    #: наше решение колко предпазливи да сме. Слети в едно, при следващо
    #: обновяване се губи кое от двете е било променено и защо.
    #: Четиринайсетте страници са 540 058 записа в изнесените таблици и
    #: всичките са в кеша с дневни прозорци и `done`. При FETCH_ENABLED = False
    #: двете числа не се четат изобщо. Ако някога се тегли наново отначало,
    #: целият корпус не се събира в един прозорец от 500 000 — но за това няма
    #: причина: кешът пази вече платеното.
    QUOTA_REMAINING = 500_000  # ⚠ сверѝ с платформата преди пускане
    SAFETY_MARGIN = 15_000     # покрива грешка в оценката и повторни опити

    #: Изключено = клетката работи само с кеша и не прави нито една заявка за
    #: данни. Така повторното ѝ пускане — заради рестарт на ядрото, промяна в
    #: следваща клетка или просто по навик — не може да похарчи квота.
    #:
    #: Включва се съзнателно, когато има какво да се тегли и квота за него.
    FETCH_ENABLED = False

    #: Когато бюджетът се изчерпи, извличането спира чисто и състоянието се
    #: запазва: следващото пускане, след като прозорецът се придвижи, продължава
    #: оттам, без да плаща повторно за нищо.
    RECORD_BUDGET = QUOTA_REMAINING - SAFETY_MARGIN

    post_accepts = path_parameters(POST_PATH)
    request_count = 0
    retrieved_count = 0  # всички върнати записи, включително повторните


    class BudgetExhausted(Exception):
        """Бюджетът свърши — спираме, вместо да превишим квотата."""


    def post_params(surface_id: str, since: datetime, until: datetime) -> dict:
        params = {
            "surface_ids": surface_id,
            "since": since.strftime("%Y-%m-%d"),
            "until": until.strftime("%Y-%m-%d"),
            "fields": WANTED_FIELDS,
        }
        if "limit" in post_accepts:
            # По-големи страници = по-малко заявки = по-малко шансове за 502.
            params["limit"] = 100
        return supported(POST_PATH, params) | {"surface_ids": surface_id}


    def record_time(record: dict) -> pd.Timestamp | None:
        value = pick(record, FIELD_ALIASES["created_time"])
        stamp = pd.to_datetime(value, utc=True, errors="coerce")
        return None if pd.isna(stamp) else stamp


    # Квотата към API-то е крайна и вече е наполовина изразходвана, затова
    # изтегленото се записва веднага на диска, заедно с приключените прозорци.
    # Прекъсване — независимо дали е грешка, изтекла сесия или ръчно спиране —
    # тогава не струва нищо: следващото пускане продължава от следващия прозорец.
    import json

    CACHE_DIR = Path("cache_facebook")
    CACHE_DIR.mkdir(exist_ok=True)

    #: Вдига се, когато стратегията на обхождане се промени — тогава състоянието
    #: „приключено“ от предишни пускания вече не значи същото. Изтеглените
    #: записи (`.jsonl`) се пазят винаги; невалидно е само обхождането.
    CACHE_VERSION = 4  # 4: дневни прозорци вместо седмични


    def load_cache(surface_id: str) -> tuple[dict[str, dict], dict]:
        data_path = CACHE_DIR / f"{surface_id}.jsonl"
        state_path = CACHE_DIR / f"{surface_id}.state.json"

        collected: dict[str, dict] = {}
        if data_path.exists():
            for line in data_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # прекъснат ред от рязко спиране
                key = str(record.get("id") or record.get("post_id") or "")
                if key:
                    collected[key] = record

        state = {}
        if state_path.exists():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                state = {}
        return collected, state


    def window_edges(since: datetime, until: datetime, days: int) -> list[tuple[datetime, datetime]]:
        """Непресичащи се прозорци: краят на всеки е денят преди началото на следващия.

        Границите `since`/`until` са включващи, затова застъпване от един ден би
        означавало плащане за него два пъти.
        """
        edges: list[tuple[datetime, datetime]] = []
        start = since
        while start <= until:
            stop = min(start + timedelta(days=days - 1), until)
            edges.append((start, stop))
            start = stop + timedelta(days=1)
        return edges


    def fetch_window(surface_id: str, since: datetime, until: datetime,
                     collected: dict[str, dict], data_path: Path,
                     depth: int = 0) -> tuple[int, bool]:
        """Изтегля един прозорец. Връща (брой записи, стигна ли страницирането докрай).

        Вторият елемент е същественият: досега частично изтеглен прозорец беше
        неразличим от напълно изтеглен и се отбелязваше като приключен. Сега
        `fetch_all` го маркира само при пълнота.
        """
        global request_count, retrieved_count

        if not FETCH_ENABLED:
            raise BudgetExhausted("тегленето е изключено (FETCH_ENABLED = False)")

        if retrieved_count + RESULT_CAP > RECORD_BUDGET:
            raise BudgetExhausted(
                f"остават под {RESULT_CAP} записа от бюджета "
                f"({retrieved_count:,} от {RECORD_BUDGET:,} изтеглени)"
            )

        batch = collect(call(POST_PATH, post_params(surface_id, since, until)))
        complete = collect.complete
        request_count += 1
        retrieved_count += len(batch)

        fresh: list[dict] = []
        for record in batch:
            key = str(record.get("id") or record.get("post_id") or "")
            if key and key not in collected:
                collected[key] = record
                fresh.append(record)
        if fresh:
            with data_path.open("a", encoding="utf-8") as handle:
                for record in fresh:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        if len(batch) >= RESULT_CAP and (until - since).days < 1:
            # Ден не може да се разполови. Ако това се появи, таванът е под
            # дневния обем на страницата и стратегията трябва да слезе до часове.
            print(f"      ⚠ {since:%Y-%m-%d}: {len(batch)} записа опират тавана "
                  "в еднодневен прозорец — възможна е загуба")
        if len(batch) >= RESULT_CAP and (until - since).days >= 1 and depth < 8:
            middle = since + (until - since) / 2
            print(f"      {since:%Y-%m-%d}–{until:%Y-%m-%d}: таван, разделяне")
            left = fetch_window(surface_id, since, middle, collected, data_path, depth + 1)
            right = fetch_window(surface_id, middle + timedelta(days=1), until,
                                 collected, data_path, depth + 1)
            return left[0] + right[0], left[1] and right[1]
        return len(batch), complete


    def fetch_all(surface_id: str, since: datetime, until: datetime) -> dict[str, dict]:
        """Всички публикации в интервала, чрез непресичащи се времеви прозорци.

        Подредбата на отговора не е по време — една заявка за целия период
        връща записи, разпръснати из цялата му дължина. Затова придвижване по
        времева ос е невъзможно: няма граница, която да се мести смислено.
        Единственото, което работи, е разделяне на интервала на парчета,
        достатъчно малки, че всяко да се побира под тавана.

        Прозорците не се застъпват, така че нито един запис не се плаща два
        пъти, а приключените се помнят поименно и повторно пускане ги прескача.
        """
        data_path = CACHE_DIR / f"{surface_id}.jsonl"
        state_path = CACHE_DIR / f"{surface_id}.state.json"

        collected, state = load_cache(surface_id)
        if state.get("version") != CACHE_VERSION:
            if state:
                print("      кешът е от по-стара стратегия — обхождането започва наново")
            state = {}

        windows = window_edges(since, until, WINDOW_DAYS)
        done: set[str] = set(state.get("done_windows", []))

        # „Готово“ важи само за стратегията, с която е записано. Кешът от
        # седмичните прозорци е непълен: ако това условие не се сверяваше с
        # размера, повторното пускане щеше да върне тихо старите 85%.
        if state.get("done") and state.get("window_days") == WINDOW_DAYS:
            print(f"      от кеша: {len(collected):,} публикации")
            return collected
        if state.get("done"):
            print(f"      кешът е готов за прозорец от {state.get('window_days')} дни, "
                  f"а сега е {WINDOW_DAYS} — обхождането започва наново "
                  f"(вече изтеглените {len(collected):,} се запазват)")
        if collected:
            print(f"      от кеша: {len(collected):,} записа, "
                  f"{len(done)} от {len(windows)} прозореца")

        def save_state(finished: bool) -> None:
            state_path.write_text(
                json.dumps(
                    {
                        "version": CACHE_VERSION,
                        "window_days": WINDOW_DAYS,
                        "done_windows": sorted(done),
                        "count": len(collected),
                        "done": finished,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        # Прозорците на вече изтеглените се пропускат само ако размерът им
        # съвпада: при друг размер границите са различни и покритието не важи.
        if state.get("window_days") != WINDOW_DAYS:
            done = set()

        # Прозорецът се отбелязва като приключен САМО ако страницирането е
        # стигнало докрай. Досега това ставаше безусловно и частично изтеглен
        # прозорец се прескачаше при всяко следващо пускане — грешка, която не
        # оставя следа и се вижда единствено чрез сравнение с друг източник.
        непълни: list[str] = []
        for index, (start, stop) in enumerate(windows):
            key = f"{start:%Y%m%d}"
            if key in done:
                continue
            _, пълен = fetch_window(surface_id, start, stop, collected, data_path)
            if пълен:
                done.add(key)
            else:
                непълни.append(key)
            save_state(False)
            if (index + 1) % 200 == 0 or index + 1 == len(windows):
                print(f"      {index + 1}/{len(windows)} прозореца  "
                      f"({len(collected):,} публикации, {retrieved_count:,} изтеглени)")

        if непълни:
            print(f"      ⚠ {len(непълни)} прозореца останаха непълни и ще се "
                  "повторят при следващо пускане")
            save_state(False)
        else:
            save_state(True)
        return collected


    print("\nизвличане:")
    start_bound = pd.Timestamp(START_DATE).to_pydatetime()
    end_bound = pd.Timestamp(END_DATE).to_pydatetime()
    print(f"  кеш: {CACHE_DIR.resolve()}")
    if FETCH_ENABLED:
        print(f"  бюджет: {RECORD_BUDGET:,} записа "
              f"({QUOTA_REMAINING:,} налични − {SAFETY_MARGIN:,} резерв)")
    else:
        print("  тегленето е ИЗКЛЮЧЕНО — работи се само с вече изтегленото")

    # --- дневник на разхода --------------------------------------------------
    # Броячът се нулира при всяко пускане на клетката, а квотата — не. Без
    # дневник второто пускане в един и същи ден отпуска целия бюджет наново и
    # предпазителят пази от превишение, каквото вече е станало.
    USAGE_LOG = CACHE_DIR / "usage.jsonl"

    recent = []
    if USAGE_LOG.exists():
        cutoff = pd.Timestamp.utcnow() - pd.Timedelta(days=7)
        for line in USAGE_LOG.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                if pd.Timestamp(entry["at"]) >= cutoff:
                    recent.append(entry)
            except (json.JSONDecodeError, KeyError, ValueError):
                continue

    spent_recently = sum(e.get("retrieved", 0) for e in recent)
    if recent:
        print(f"  дневник: {spent_recently:,} записа в {len(recent)} пускания "
              "през последните 7 дни")
        for entry in recent[-3:]:
            print(f"    {entry['at'][:16]}  {entry.get('retrieved', 0):,}")
        print("  ⚠ сверѝ QUOTA_REMAINING с платформата, преди да продължиш")
    print()

    def surface_identity(records_by_id: dict) -> tuple[str | None, str | None, float]:
        """Коя страница е всъщност в данните и с какъв дял."""
        from collections import Counter

        seen = Counter(
            (
                (r.get("surface") or {}).get("name"),
                (r.get("surface") or {}).get("username"),
            )
            for r in records_by_id.values()
        )
        if not seen:
            return None, None, 0.0
        (page_name, username), count = seen.most_common(1)[0]
        return page_name, username, count / max(1, sum(seen.values()))


    #: Потвърдени потребителски имена — сверени в самите данни.
    #:
    #: Адресът в `PAGES` не става за проверка: страницата на БНТ се води
    #: `novinite.bnt` в адреса, а може да носи друго потребителско име. Затова
    #: истината идва от полето `surface` в изтеглените записи, а тук се записва
    #: чак след като е видяна.
    CONFIRMED_USERNAMES = {
        "Труд": "trud.bg",
        "24 Часа": "24chasa",
        "Новините на NOVA": "novinite.nova",
        "БТА": "BulgarianNewsAgency",
        "БНТ Новини": "novinite.bnt",
        # Три различни страници се явиха под това име, преди да излезе вярната:
        #   @btvnewslive      — канадска телевизия, 64 855 чужди публикации
        #   @btv.novinite.bg  — друга българска страница, сайт novinite.btv.bg
        #   @btvnews          — тази: сайт btvnovinite.bg, съвпада с адреса
        # Затова потвърждаването е по наблюдавано потребителско име, а не по
        # заглавие: и трите се казват „bTV Новините“ с дребни разлики.
        "bTV Новините": "btvnews",
        # Втора обиколка — потвърдени от полето `surface` в изтеглените записи.
        "DW": "dw.bulgarian",
        "БНР Новини": "bnradio",
        # Четвърта обиколка — всяко е единственото потребителско име в
        # съответния изнесен файл от Content Library, оттам е взето.
        "Bloomberg": "BloombergTVBG",
        "Блиц": "blitz.bg",
        "Euronews Bulgaria": "bg.euronews",
        "БГНЕС": "NewsBGNES",
        "Bulgaria ON AIR": "BulgariaONAIR",
        "Евроком": "EurocomNews",
    }


    def probe_identity(surface_id: str) -> tuple[str | None, str | None]:
        """Име и потребителско име на страницата, с цената на пет записа."""
        params = post_params(surface_id, start_bound, end_bound)
        if "limit" in post_accepts:
            params["limit"] = 5
        sample = as_records(call(POST_PATH, params))[:5]
        for record in sample:
            surface = record.get("surface") or {}
            if surface.get("username"):
                return surface.get("name"), surface.get("username")
        return None, None


    # --- предварителна проверка на самоличността -----------------------------
    # Пет записа на страница са нищожна цена пред 65 000, похарчени за грешна.
    print("  проверка на самоличността:")
    for name, surface_id in list(surfaces.items()):
        if Path(CACHE_DIR / f"{surface_id}.jsonl").exists():
            continue  # вече изтеглена — сверява се от самите данни по-долу
        if not FETCH_ENABLED:
            print(f"    · {name}: без кеш, тегленето е изключено — пропуска се")
            surfaces.pop(name)
            continue
        page_name, username = probe_identity(surface_id)
        expected = CONFIRMED_USERNAMES.get(name)
        if username is None:
            print(f"    ? {name}: страницата не върна разпознаваемо име")
        elif expected is None:
            print(f"    ? {name}: „{page_name}“ @{username} — непотвърдено")
            print(f"        впиши го в CONFIRMED_USERNAMES, ако е вярното")
            surfaces.pop(name)
        elif username.lower() != expected.lower():
            print(f"    ✗ {name}: „{page_name}“ @{username}, очаквано @{expected}")
            surfaces.pop(name)
        else:
            print(f"    ✓ {name}: @{username}")
    print()

    records = []
    incomplete: list[str] = []
    rejected: list[str] = []
    for name, surface_id in surfaces.items():
        started = time.time()
        print(f"  {name}:")
        try:
            collected = fetch_all(surface_id, start_bound, end_bound)
        except BudgetExhausted as stop:
            # Изтегленото остава на диска и следващото пускане продължава оттам,
            # но НЕ влиза в анализа. Прекъснатата страница съдържа само първите
            # прозорци, тоест ранната част на периода — а средните ѝ стойности
            # биха изглеждали като характеристика на медията, не като артефакт
            # от това докъде е стигнало извличането.
            print(f"    ⛔ {stop}")
            print("      частичните данни се пазят, но не влизат в анализа")
            incomplete.append(name)
            break
        # Незавършено извличане не влиза в анализа, независимо колко записа е
        # събрало. Прозорците се обхождат по ред, така че частичната страница
        # покрива само началото на периода — 17 публикации от прекъснат пробег
        # изглеждат като медия, която почти не публикува.
        _, page_state = load_cache(surface_id)
        if not page_state.get("done"):
            print(f"    ⏸ извличането не е завършено ({len(collected):,} записа) "
                  "— страницата се изключва от анализа")
            incomplete.append(name)
            continue

        page_name, username, share = surface_identity(collected)
        wanted = CONFIRMED_USERNAMES.get(name, "")
        if username and wanted and username.lower() != wanted.lower():
            print(f"    ✗ данните са на друга страница: „{page_name}“ @{username}")
            print(f"      очаквано @{wanted} — страницата се изключва от анализа")
            rejected.append(name)
            continue
        if share < 0.99:
            print(f"    ⚠ смесени страници: водещата е само {share:.0%} от записите")

        records += to_rows(collected.values(), name)
        print(f"    {len(collected):,} публикации  ({time.time() - started:.0f} с)"
              f"  [@{username}]")

    if rejected:
        print("\n✗ изключени поради несъответствие: " + ", ".join(rejected))

    # Записва се дори при нула: така се вижда, че пускането е било безплатно.
    with USAGE_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(
            {"at": pd.Timestamp.utcnow().isoformat(), "retrieved": retrieved_count},
            ensure_ascii=False) + "\n")

    pending = [n for n in surfaces if n not in {r["page_name"] for r in records}]
    print(f"\nзаявки: {request_count} | изтеглени записа: {retrieved_count:,} "
          f"| уникални: {len(records):,}")
    print(f"общо за последните 7 дни по дневник: {spent_recently + retrieved_count:,}")
    if incomplete or pending:
        print(
            "\n⛔ Незавършени: "
            # Без обезличаване една страница излиза два пъти: веднъж от
            # прекъснатия бюджет и веднъж от проверката на състоянието след
            # него. Двата пътя значат различно за кода и едно и също за четящия.
            f"{', '.join(dict.fromkeys(incomplete + pending))}.\n"
            "Изчакай квотата да се възстанови (подвижен седемдневен прозорец),\n"
            "обнови QUOTA_REMAINING и пусни клетката пак — тя продължава от кеша."
        )

    posts = pd.DataFrame(records)
    print(f"\nобщо: {len(posts)} публикации")
else:
    print("Няма намерени страници — провери имената в PAGES и параметрите по-горе.")
    posts = pd.DataFrame()

# %%
# ============================================================================
#  КЛЕТКА 3 — Проверка на входа
# ============================================================================
# Спира рано и ясно, ако нещо липсва, вместо да произведе безсмислени числа.

REQUIRED = ["page_name", "created_time", "text", "reactions", "comments", "shares"]

missing = [c for c in REQUIRED if c not in posts.columns]
assert not missing, f"липсват колони: {missing}"
assert len(posts) > 100, f"твърде малко публикации: {len(posts)}"

#: Числовите колони, доколкото ги има в отговора. Разбивката по вид реакция
#: се появява само ако API-то я е върнала — затова се обработва по наличност.
NUMERIC = ["reactions", "comments", "shares", "views",
           "likes", "love", "haha", "wow", "sad", "angry", "care"]

posts = posts.copy()
posts["created_time"] = pd.to_datetime(posts["created_time"], utc=True)
posts["text"] = posts["text"].fillna("").astype(str)
posts["link_title"] = posts.get("link_title", pd.Series("", index=posts.index)).fillna("").astype(str)
for column in [c for c in NUMERIC if c in posts.columns]:
    posts[column] = pd.to_numeric(posts[column], errors="coerce")

before = posts.groupby("page_name").size()
posts = posts.dropna(subset=["created_time"])

# --- само периодът на изследването -------------------------------------------
# API-то връща по няколко публикации с дата извън заявения прозорец — при
# сверката с изнесените таблици това беше „145 месеца вместо 144“. Шепа записи
# в граничен месец образуват група под MIN_CELL и събарят изнасянето на
# месечния профил. Периодът е определен предварително; каквото е извън него, не
# е в корпуса, независимо какво връща API-то.
_период_от = pd.Timestamp(START_DATE, tz="UTC")
_период_до = pd.Timestamp(END_DATE, tz="UTC") + pd.Timedelta(days=1)
_в_периода = (posts["created_time"] >= _период_от) & (posts["created_time"] < _период_до)
_извън = posts.loc[~_в_периода, "created_time"].dt.strftime("%Y-%m").value_counts().sort_index()
if not _извън.empty:
    print("извън периода на изследването, отпадат: "
          + ", ".join(f"{м}: {n}" for м, n in _извън.items()))
posts = posts[_в_периода]

# --- два вида текст, държани разделени -------------------------------------
# При гол линк потребителят вижда заглавието от прегледа на връзката. То е
# текст, но е писано за сайта, а не за Facebook: признаци като възклицания,
# второ лице и повелително наклонение мерят различно поведение в двата случая.
# Затова основният анализ остава върху надписите, а заглавията влизат само в
# проверката за устойчивост.
has_caption = posts["text"].str.strip().str.len() > 0
has_link = posts["link_title"].str.strip().str.len() > 0

posts["text_source"] = np.where(has_caption, "надпис",
                                np.where(has_link, "заглавие на връзката", "няма"))
posts["text_full"] = np.where(has_caption, posts["text"], posts["link_title"])

recovered = int((~has_caption & has_link).sum())
posts_all = posts[posts["text_full"].str.strip().str.len() > 0].copy()
posts = posts[has_caption]

after = posts.groupby("page_name").size()

# Отпадането не е равномерно между медиите и това не е дребна подробност:
# анализът работи върху текст, така че медия с много публикации без текст
# (снимка или видео без надпис) участва с изкривена своя подизвадка. Дялът
# трябва да се знае и да се напише, а не да се открие в разминаване по-късно.
coverage = pd.DataFrame({"изтеглени": before, "с текст": after})
coverage["отпаднали"] = coverage["изтеглени"] - coverage["с текст"]
coverage["дял отпаднали"] = (coverage["отпаднали"] / coverage["изтеглени"]).round(3)

print(f"публикации: {len(posts):,}")
print(f"период: {posts.created_time.min():%Y-%m-%d} — {posts.created_time.max():%Y-%m-%d}")
print()
print(coverage.to_string())

if recovered:
    by_source = posts_all.groupby(["page_name", "text_source"]).size().unstack(fill_value=0)
    coverage = coverage.join(by_source.get("заглавие на връзката", pd.Series(dtype=int))
                             .rename("възстановени от връзка"))
    coverage["възстановени от връзка"] = coverage["възстановени от връзка"].fillna(0).astype(int)
    print(f"\nзаглавия от връзки, годни за проверка на устойчивост: {recovered:,}")

heavy = coverage[coverage["дял отпаднали"] > 0.05]
if not heavy.empty:
    print(f"\n⚠ над 5% публикации без текст: {', '.join(heavy.index)}")
    print("   влиза в ограниченията — подизвадките не са сравними едно към едно")

available = [c for c in NUMERIC if c in posts.columns and posts[c].notna().any()]
print(f"\nналични метрики: {', '.join(available)}")

# %%
# ============================================================================
#  КЛЕТКА 4 — Признаци (вградено копие от attentionlab/features)
# ============================================================================
# Лексиконите съвпадат с локалния проект, за да са резултатите сравними.
# Съвпадението е по **основа**, не по словоформа — заради българската морфология.

import re
import unicodedata

BG_NEGATIVE = """смърт умря почина загин убий уби убит жертв ранен катастроф инцидент
пожар наводнен земетресен бедстви трагед изгор удави самоуби война воен конфликт атак
нападен обстрел бомб терор скандал корупц измам кражб обир арест задържан присъд прокурор
разследван обвинен престъпл мафи подкуп насили заплах изнудв контрабанд протест недоволств
гняв яд скара спор критик напрежен оставк уволн бойкот стачк страх тревог опасн риск
предупрежд паник заплаш срив спад фалит безработ инфлац поскъпван дълг провал грешк проблем
загуб щет криз рецеси обедня бедност недостиг дефицит болест заболя епидем зараз вирус
инфекц рак тумор смъртн болниц интензивн забран блокир санкц глоб наказан ограничен спиран
отмен прекъсван авари""".split()

BG_POSITIVE = """успех успя побед спечели печалб награ отлич рекорд ръст растеж повишен
поевтин подобрен напредък постижен надежд радост щастлив щастие празник честит поздрав
спасен спаси помощ подкрепа дарен дарител благодар откритие иновац инвестиц разви шампион
триумф класира лидер признан възстанов решен споразумен договор облекчен стабилн сигурн
модерн качествен""".split()

BG_AROUSAL = """извънредн спешн шок шокира потрес взрив експлоз паник драм сензац светкавичн
хаос ярост бяс ужас кошмар невероятн изумител смая изумен стъписа смразява жесток страховит
потресаващ разтърс апокалип катаклизъм""".split()

BG_INTENSIFIER = """много изключител крайно напълно абсолютно тотално страшно ужасно
невероятно огромн масов драстичн рязк сериозн значител внушител рекордн безпрецедентн
истинск""".split()

BG_CURIOSITY = """разкри разкрити тайн истинат причинат решениет оказа оказва изненад
неочакван загадъч мистери сензацион скрит недоказан издаде проговори призна призов
предупреди обяви прогноз очаква предстои""".split()

BG_MEDIA = ["видео", "снимки", "снимка", "на живо", "ексклузивно", "галери", "аудио"]

QUESTION_WORDS = {"какво", "как", "защо", "кой", "коя", "кое", "кои", "кога", "къде",
                  "колко", "каква", "какъв", "какви", "дали"}
DEICTIC_WORDS = {"ето", "това", "този", "тази", "тези"}
SECOND_PERSON = {"ти", "теб", "вие", "вас", "ваш", "ваша", "твой", "твоя"}

WORD_RE = re.compile(r"\w+", re.UNICODE)
SENTENCE_RE = re.compile(r"[.!?…]+(?:\s|$)")
SUPERLATIVE = re.compile(r"(?<!\w)най-\w+", re.IGNORECASE | re.UNICODE)
IMPERATIVE = re.compile(r"(?<!\w)\w{3,}(?:ете|йте)(?!\w)", re.UNICODE)
ATTRIBUTION = re.compile(r"^[^:]{3,60}:\s", re.UNICODE)


def _matcher(stems):
    ordered = sorted((re.escape(s) for s in stems), key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(ordered) + r")\w*", re.IGNORECASE | re.UNICODE)


MATCHERS = {
    "negative": _matcher(BG_NEGATIVE),
    "positive": _matcher(BG_POSITIVE),
    "arousal": _matcher(BG_AROUSAL),
    "intensifier": _matcher(BG_INTENSIFIER),
    "curiosity": _matcher(BG_CURIOSITY),
    "media": _matcher(BG_MEDIA),
}

#: Facebook публикациите са дълги; мерките се смятат върху началото, което
#: читателят вижда преди „виж повече“. Без таван дължината доминира всичко.
BODY_LIMIT = 600


def extract_features(text: str) -> dict:
    text = unicodedata.normalize("NFKC", str(text))[:BODY_LIMIT]
    words = WORD_RE.findall(text)
    lowered = [w.lower() for w in words]
    n = max(len(words), 1)
    sentences = max(len(SENTENCE_RE.findall(text)), 1)
    long_words = sum(1 for w in words if len(w) > 6)
    letters = sum(1 for ch in text if ch.isalpha())

    positive = len(MATCHERS["positive"].findall(text)) / n
    negative = len(MATCHERS["negative"].findall(text)) / n

    features = {
        "f_words": float(len(words)),
        "f_chars": float(len(text)),
        "f_avg_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
        "f_avg_sent_len": n / sentences,
        "f_long_word_share": long_words / n,
        "f_lix": n / sentences + 100.0 * long_words / n,
        "f_positive": positive,
        "f_negative": negative,
        "f_valence": positive - negative,
        "f_abs_valence": abs(positive - negative),
        "f_arousal": len(MATCHERS["arousal"].findall(text)) / n,
        "f_intensifier": len(MATCHERS["intensifier"].findall(text)) / n,
        "f_curiosity_lex": len(MATCHERS["curiosity"].findall(text)) / n,
        "f_media_marker": len(MATCHERS["media"].findall(text)) / n,
        "f_question": float("?" in text),
        "f_question_word": sum(1 for w in lowered if w in QUESTION_WORDS) / n,
        "f_deictic": sum(1 for w in lowered if w in DEICTIC_WORDS) / n,
        "f_second_person": sum(1 for w in lowered if w in SECOND_PERSON) / n,
        "f_imperative": len(IMPERATIVE.findall(text)) / n,
        "f_superlative": len(SUPERLATIVE.findall(text)) / n,
        "f_exclamations": float(text.count("!")),
        "f_upper_share": sum(1 for ch in text if ch.isupper()) / max(letters, 1),
        "f_attribution": float(bool(ATTRIBUTION.match(text))),
    }
    features["f_curiosity_index"] = float(np.mean([
        features["f_question"],
        min(features["f_question_word"] * 4.0, 1.0),
        min(features["f_deictic"] * 4.0, 1.0),
        min(features["f_curiosity_lex"] * 4.0, 1.0),
        min(features["f_second_person"] * 4.0, 1.0),
        min(features["f_imperative"] * 4.0, 1.0),
        min(features["f_superlative"] * 4.0, 1.0),
    ]))
    return features


features = pd.DataFrame.from_records(
    [extract_features(t) for t in posts["text"]], index=posts.index
)
data = pd.concat([posts, features], axis=1)
FEATURE_COLUMNS = list(features.columns)
print(f"признаци: {len(FEATURE_COLUMNS)}")

# %%
# ============================================================================
#  КЛЕТКА 5 — Целева променлива
# ============================================================================
# Три корекции, всяка от които е задължителна:
#
# 1. log(1+x) — разпределението на ангажираността има много тежка опашка.
# 2. Изчистване от възрастта — метриките са моментна снимка и се натрупват.
# 3. Стандартизация вътре в страницата — иначе мерим обхвата на медията,
#    а не качеството на конкретната публикация.

SNAPSHOT = pd.Timestamp.utcnow()
data["age_days"] = (SNAPSHOT - data["created_time"]).dt.total_seconds() / 86400.0

# Общата ангажираност: реакции + коментари + споделяния.
data["engagement"] = data[["reactions", "comments", "shares"]].sum(axis=1, min_count=1)
data["log_engagement"] = np.log1p(data["engagement"])


def age_adjusted(frame: pd.DataFrame, column: str = "log_engagement") -> pd.Series:
    """Остатъци от log(мярка) спрямо log(възраст), вътре във всяка страница.

    Мярката е параметър, защото същата корекция трябва да се приложи и към
    алтернативните цели — иначе сравнението между тях би смесвало ефекта на
    възрастта с ефекта, който проверяваме.
    """
    result = pd.Series(np.nan, index=frame.index, dtype=float)
    for _, group in frame.groupby("page_name"):
        mask = group[column].notna() & group["age_days"].notna()
        if mask.sum() < 30:
            continue
        subset = group.loc[mask]
        x = np.log1p(subset["age_days"].to_numpy(float))
        y = subset[column].to_numpy(float)
        if np.std(x) < 1e-9:
            residuals = y - y.mean()
        else:
            slope, intercept = np.polyfit(x, y, 1)
            residuals = y - (slope * x + intercept)
        deviation = residuals.std()
        result.loc[subset.index] = residuals / deviation if deviation > 0 else residuals
    return result


data["y"] = age_adjusted(data)
model_data = data.dropna(subset=["y"])

# --- две цели без нито един общ член с реакциите ----------------------------
# `y` се смята от сбора реакции + коментари + споделяния, а делът на гнева е
# дял от същите реакции. Затова връзката между двете може отчасти да е
# механична. Тези две цели я проверяват: първата изважда реакциите от сбора,
# втората изобщо не ги съдържа.
if {"comments", "shares"} <= set(data.columns):
    without = data[["comments", "shares"]].sum(axis=1, min_count=1)
    data["log_without_reactions"] = np.log1p(without)
    data["y_without_reactions"] = age_adjusted(data, "log_without_reactions")
else:
    data["y_without_reactions"] = np.nan

if "views" in data.columns and data["views"].notna().any():
    data["log_views"] = np.log1p(data["views"])
    data["y_views"] = age_adjusted(data, "log_views")
else:
    data["y_views"] = np.nan
print(f"с валидна цел: {len(model_data):,} от {len(data):,}")

# --- дял от достигнатите, вместо абсолютен брой ----------------------------
# `views` дава знаменателя, който другаде липсва. Стандартизацията вътре в
# страницата приближава същото по заобиколен път — тук мярката е пряка:
# каква част от достигналите са реагирали.
if "views" in data.columns and data["views"].notna().any():
    reached = data["views"].where(data["views"] > 0)
    data["engagement_rate"] = (data["engagement"] / reached).clip(upper=1.0)
    data["y_rate"] = np.log1p(data["engagement_rate"] * 1000)
    covered = data["engagement_rate"].notna().mean()
    print(f"с брой показвания: {covered:.1%} | медианен дял: "
          f"{data['engagement_rate'].median():.4f}")
else:
    data["engagement_rate"] = np.nan
    data["y_rate"] = np.nan
    print("няма брой показвания — процентната цел се пропуска")

# --- негативност на отклика, а не на текста --------------------------------
# `angry` и `sad` мерят емоцията на публиката. Дотук негативността се проверява
# само от страната на съдържанието; това е същата величина, измерена отсреща.
REACTIONS = ["likes", "love", "haha", "wow", "sad", "angry", "care"]
present = [c for c in REACTIONS if c in data.columns and data[c].notna().any()]
if {"sad", "angry"} <= set(present):
    total = data[present].sum(axis=1, min_count=1).where(lambda s: s > 0)
    data["negative_response"] = (data["sad"] + data["angry"]) / total
    data["positive_response"] = (
        data[[c for c in ("love", "haha", "care") if c in present]].sum(axis=1) / total
    )
    print(f"с разбивка по реакции: {data['negative_response'].notna().mean():.1%} | "
          f"медианен дял гняв+тъга: {data['negative_response'].median():.4f}")
else:
    data["negative_response"] = np.nan
    data["positive_response"] = np.nan
    print("няма разбивка по реакции — откликът се пропуска")

# %%
# ============================================================================
#  КЛЕТКА 6 — Анализ 1: предсказване и аблация (аналог на E1 и E2)
# ============================================================================

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline

SEED = 42

GROUPS = {
    "натоварване": ["f_words", "f_chars", "f_avg_word_len", "f_avg_sent_len",
                     "f_long_word_share", "f_lix"],
    "афект": ["f_positive", "f_negative", "f_valence", "f_abs_valence",
               "f_arousal", "f_intensifier"],
    "въпросна рамка": ["f_question", "f_question_word"],
    "подмамване": ["f_deictic", "f_curiosity_lex", "f_second_person",
                    "f_imperative", "f_superlative"],
    "забележимост": ["f_exclamations", "f_upper_share", "f_media_marker", "f_attribution"],
}


def evaluate(columns, label):
    """Времево разделяне: обучение на миналото, проверка на бъдещето."""
    frame = model_data.sort_values("created_time")
    x = frame[columns].to_numpy(float)
    y = frame["y"].to_numpy(float)
    cut = int(len(frame) * 0.75)

    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingRegressor(
            max_depth=6, learning_rate=0.06, max_iter=400,
            early_stopping=True, validation_fraction=0.15, random_state=SEED)),
    ])
    model.fit(x[:cut], y[:cut])
    predictions = model.predict(x[cut:])
    return {"вариант": label, "признаци": len(columns),
            "R²": round(float(r2_score(y[cut:], predictions)), 4),
            "n_тест": len(frame) - cut}


results = [evaluate(FEATURE_COLUMNS, "пълен модел")]
for name, columns in GROUPS.items():
    present = [c for c in columns if c in FEATURE_COLUMNS]
    if present:
        results.append(evaluate(present, f"само {name}"))
        remaining = [c for c in FEATURE_COLUMNS if c not in present]
        row = evaluate(remaining, f"без {name}")
        row["уникален принос"] = round(results[0]["R²"] - row["R²"], 4)
        results.append(row)

ablation = pd.DataFrame(results)
print(ablation.to_string(index=False))

# %%
# ============================================================================
#  КЛЕТКА 7 — Анализ 2: корелации и асиметрия на негативността (E4)
# ============================================================================

from scipy.stats import mannwhitneyu, spearmanr

rows = []
for column in FEATURE_COLUMNS:
    values = model_data[column]
    if values.nunique() < 3:
        continue
    rho, p_value = spearmanr(values, model_data["y"])
    rows.append({"признак": column, "Spearman ρ": round(float(rho), 4),
                 "p": float(p_value), "n": len(model_data)})
correlations = pd.DataFrame(rows).sort_values("Spearman ρ", key=abs, ascending=False)
print(correlations.head(12).to_string(index=False))

negative = model_data.loc[model_data["f_valence"] < 0, "y"]
positive = model_data.loc[model_data["f_valence"] > 0, "y"]

negativity = pd.DataFrame([{"група": "отрицателни", "n": len(negative),
                            "средно": round(float(negative.mean()), 4)},
                           {"група": "положителни", "n": len(positive),
                            "средно": round(float(positive.mean()), 4)}])
if len(negative) > 30 and len(positive) > 30:
    statistic, p_value = mannwhitneyu(negative, positive, alternative="two-sided")
    # Ранг-бисериална корелация — интерпретируем размер на ефекта.
    effect = 2 * statistic / (len(negative) * len(positive)) - 1
    negativity.loc[len(negativity)] = {
        "група": "разлика", "n": len(negative) + len(positive),
        "средно": round(float(negative.mean() - positive.mean()), 4),
    }
    negativity["ранг-бисериална r"] = [np.nan, np.nan, round(float(effect), 4)]
    negativity["p"] = [np.nan, np.nan, float(p_value)]
print(negativity.to_string(index=False))


# --- негативността, измерена от страната на публиката -----------------------
# Дотук всичко за негативността идва от текста. `angry` и `sad` дават същата
# величина, измерена отсреща — какво е предизвикала публикацията, а не какво
# съдържа. Двете могат и да не съвпаднат, и точно това е интересното.
response = pd.DataFrame()
if data["negative_response"].notna().sum() > 1000:
    work = data.dropna(subset=["negative_response", "f_valence"]).copy()
    rows = []
    # Етикетите назовават **признака**, не посоката на ефекта. `f_valence` е
    # валентност: положителна стойност значи позитивен текст. Затова
    # отрицателна корелация тук чете „по-негативен текст → повече гняв“.
    for label, column in (("валентност на текста → гневен отклик", "f_valence"),
                          ("забележимост → гневен отклик", "f_upper_share"),
                          ("гневен отклик → внимание", "y")):
        other = work["negative_response"] if column != "y" else work["y"]
        source = work[column] if column != "y" else work["negative_response"]
        if source.nunique() < 3:
            continue
        rho, p_value = spearmanr(source, other)
        rows.append({"връзка": label, "Spearman ρ": round(float(rho), 4),
                     "p": float(p_value), "n": len(work)})

    # Същата връзка, но срещу цели, които не делят членове с реакциите.
    for label, column in (("гневен отклик → внимание без реакции", "y_without_reactions"),
                          ("гневен отклик → показвания", "y_views")):
        if column not in work.columns or work[column].notna().sum() < 1000:
            continue
        block = work.dropna(subset=[column])
        rho, p_value = spearmanr(block["negative_response"], block[column])
        rows.append({"връзка": label, "Spearman ρ": round(float(rho), 4),
                     "p": float(p_value), "n": len(block)})

    by_page = work.groupby("page_name")["negative_response"].mean().round(4)
    rows.append({"връзка": "—", "Spearman ρ": np.nan, "p": np.nan, "n": len(work)})
    response = pd.DataFrame(rows[:-1])
    print()
    print(response.to_string(index=False))
    print("\nдял гняв+тъга от реакциите, по страници:")
    print(by_page.to_string())

    response_by_page = by_page.rename("дял гняв+тъга").reset_index()
    response_by_page["n"] = work.groupby("page_name").size().to_numpy()
else:
    response_by_page = pd.DataFrame()
    print("\nняма достатъчно данни за отклика")


# --- дял от достигнатите ----------------------------------------------------
rate_summary = pd.DataFrame()
if data["engagement_rate"].notna().sum() > 1000:
    work = data.dropna(subset=["engagement_rate"])
    rate_summary = (
        work.groupby("page_name")
        .agg(**{"медиана на дела": ("engagement_rate", "median"),
                "средно": ("engagement_rate", "mean"),
                "n": ("engagement_rate", "size")})
        .round(5)
        .reset_index()
    )
    print("\nангажираност като дял от показванията:")
    print(rate_summary.to_string(index=False))

    # Съвпадат ли двете подредби? Ако не, абсолютният брой мери обхват.
    absolute = work.groupby("page_name")["engagement"].median().rank(ascending=False)
    relative = work.groupby("page_name")["engagement_rate"].median().rank(ascending=False)
    agreement = absolute.corr(relative, method="spearman")
    print(f"съгласие между подредбата по брой и по дял: ρ = {agreement:.3f}")


# --- устойчивост: със и без заглавията от връзките ---------------------------
# 22% от публикациите на 24 Часа са гол линк. Въпросът не е дали да ги включим,
# а дали изводите се менят, ако бъдат включени.
robustness = pd.DataFrame()
if "posts_all" in dir() and len(posts_all) > len(posts):
    extra = len(posts_all) - len(posts)
    rows = [{"вариант": "само надписи", "публикации": len(posts)},
            {"вариант": "плюс заглавия от връзки", "публикации": len(posts_all)}]
    robustness = pd.DataFrame(rows)
    robustness["дял добавени"] = (robustness["публикации"] / len(posts) - 1).round(4)
    print(f"\nустойчивост: {extra:,} допълнителни публикации "
          f"({extra / len(posts):.1%} над основния анализ)")
    print(robustness.to_string(index=False))

# %%
# ============================================================================
#  КЛЕТКА 8 — Анализ 3: профил по страници и по месеци
# ============================================================================

#: Любопитството е разделено на две, както в локалната батерия. Слято, то дава
#: невярна класация: въпросителното заглавие е стандартният формат на
#: обяснителната журналистика, а не сигнал за таблоидизация. `f_curiosity_index`
#: нарочно не влиза в нито едно от двете — той е съставен от сигнали и от двете
#: половини и би слял обратно точно това, което разделяме.
CONSTRUCTS = {
    "натоварване": ["f_lix", "f_words", "f_avg_word_len"],
    "негативност": ["f_negative"],
    "въпросна рамка": ["f_question", "f_question_word"],
    "подмамване": ["f_deictic", "f_curiosity_lex", "f_second_person",
                    "f_imperative", "f_superlative"],
    "възбуда": ["f_arousal"],
    "забележимост": ["f_exclamations", "f_upper_share", "f_media_marker"],
}

scores = pd.DataFrame(index=data.index)
for name, columns in CONSTRUCTS.items():
    block = data[[c for c in columns if c in data.columns]]
    standardized = (block - block.mean()) / block.std().replace(0, np.nan)
    scores[name] = standardized.mean(axis=1)

by_page = scores.assign(страница=data["page_name"]).groupby("страница").mean().round(3)
print(by_page.to_string())

monthly_frame = scores.assign(месец=data["created_time"].dt.strftime("%Y-%m"))
monthly = monthly_frame.groupby("месец").mean().round(4)
# Броят наблюдения на клетка е задължителен за прегледа при изнасяне —
# без него рецензентът не може да провери минималния размер на групата.
monthly["n"] = monthly_frame.groupby("месец").size()
monthly = monthly.reset_index()

by_page_counts = data.groupby("page_name").size()
by_page = by_page.copy()
by_page["n"] = by_page_counts

# --- разбивка по медия и месец ---------------------------------------------
# Общата месечна крива смесва две неща: как пишат медиите и коя медия колко
# публикува. БТА е с натоварване +0.42, останалите са отрицателни — свиване на
# нейния дял сваля общото средно, без никой да е променил езика си. Тази
# таблица позволява наклонът да се смята вътре във всяка медия, където
# съставът е постоянен по построение.
monthly_by_page = (
    scores.assign(
        страница=data["page_name"],
        месец=data["created_time"].dt.strftime("%Y-%m"),
    )
    .groupby(["страница", "месец"])
    .mean()
    .round(4)
)
monthly_by_page["n"] = (
    data.groupby([data["page_name"], data["created_time"].dt.strftime("%Y-%m")]).size()
)
monthly_by_page = monthly_by_page.reset_index()

# Делът на всяка медия в месечния обем — самата възможна причина за наклона.
share_by_month = (
    monthly_by_page.pivot(index="месец", columns="страница", values="n")
    .fillna(0)
)
share_by_month = (share_by_month.div(share_by_month.sum(axis=1), axis=0) * 100).round(1)
share_by_month = share_by_month.reset_index()

print(f"\nразбивка по медия и месец: {len(monthly_by_page)} реда")
print(f"най-малка група: {monthly_by_page['n'].min()} публикации")

# --- изнасяната версия: без клетките под MIN_CELL ------------------------------
# Делът в обема по-горе е сметнат от пълната таблица — там броят е самата мярка
# и малка група не разкрива нищо. Но стандартизираните индекси на 25 публикации
# са друго: те не бива да напускат средата. Затова има две таблици: пълната за
# анализа и тази за трите пътя навън (CSV, фигури, резултатен ноутбук), които
# иначе биха филтрирали поотделно и щяха да се разминат.
#
# Първият случай: Блиц, септември 2023 — 944 публикации, 25 с текст. През есента
# на 2023 страницата публикува почти само голи връзки (юли 100% с текст, август
# 24%, септември 2.6%, октомври 38%). Издателска стратегия, не пропуск в
# събирането — и затова се записва в бележката, а не се заглажда.
_малки = monthly_by_page[monthly_by_page["n"] < MIN_CELL]
monthly_by_page_out = monthly_by_page[monthly_by_page["n"] >= MIN_CELL]
EXCLUDED_NOTE = (
    f"; изключени {len(_малки)} клетки под {MIN_CELL}: "
    + "; ".join(f"{r['страница']} {r['месец']} ({int(r['n'])})" for _, r in _малки.iterrows())
    if len(_малки) else ""
)
if len(_малки):
    print(f"под {MIN_CELL} и извън изнасянето: {EXCLUDED_NOTE[2:]}")

# %%
# ============================================================================
#  КЛЕТКА 9 — Експорт  ⚠ САМО АГРЕГАТИ
# ============================================================================
# Пазач срещу случайно изнасяне на данни на ниво публикация: всяка изнасяна
# таблица минава проверка за минимален размер на групата. Праговете се сверяват
# с политиката за изнасяне на средата — тук е сложен консервативен минимум.

MIN_CELL = 30


def check_disclosure(frame: pd.DataFrame, name: str, count_column: str | None = None):
    """Проверката за разкриване — обща за всички начини на изнасяне.

    Отделена е нарочно: същите правила важат и когато таблицата излиза като
    файл, и когато излиза като изображение. Форматът на доставката не променя
    какво е допустимо да напусне средата.
    """
    # Евристика за „прилича на данни на ниво публикация“, не правило за
    # разкриване — то е проверката за MIN_CELL по-долу. Прагът е над най-голямата
    # законна таблица: профилът по медия и месец е 14 страници × 36 месеца = 504.
    if len(frame) > 600:
        raise ValueError(
            f"{name}: {len(frame)} реда — това прилича на данни на ниво публикация, "
            "не на агрегат. Провери преди изнасяне."
        )
    if count_column and (frame[count_column] < MIN_CELL).any():
        small = int((frame[count_column] < MIN_CELL).sum())
        raise ValueError(
            f"{name}: {small} групи под {MIN_CELL} наблюдения — обедини ги или ги изключи."
        )


EXPORTED: list[tuple[str, int, str]] = []


def safe_export(
    frame: pd.DataFrame,
    name: str,
    count_column: str | None = None,
    note: str = "",
):
    """Записва таблица, ако тя е агрегат и няма прекалено малки групи.

    Отбелязва и какво е изнесено. Описанието за рецензента се строи от този
    списък, вместо да се води отделно: веднъж вече се разминаха — изнасяха се
    дванайсет файла, а описанието изброяваше шест. Рецензент, който вижда в
    папката файлове, каквито описанието не споменава, с основание спира прегледа.
    """
    check_disclosure(frame, name, count_column)
    frame.to_csv(f"export_{name}.csv", index=False, encoding="utf-8-sig")
    EXPORTED.append((name, len(frame), note))
    print(f"✓ export_{name}.csv  ({len(frame)} реда)")


safe_export(ablation, "аблация", note="R² на регресионни модели по групи признаци")
safe_export(correlations, "корелации", count_column="n",
            note="рангови корелации признак↔ангажираност")
safe_export(negativity, "негативност",
            note="средни по знак на емоционалната валентност на текста")
safe_export(by_page.reset_index(), "профил_по_страници", count_column="n",
            note="стандартизирани индекси по страница")
safe_export(monthly, "профил_по_месеци", count_column="n",
            note="стандартизирани индекси по месец")
if not response.empty:
    safe_export(response, "отклик_корелации", count_column="n",
                note="корелации между дела на гневната реакция и вниманието")
if not response_by_page.empty:
    safe_export(response_by_page, "негативност_на_отклика", count_column="n",
                note="дял гняв+тъга от всички реакции, по страница")
if not rate_summary.empty:
    safe_export(rate_summary, "дял_от_показванията", count_column="n",
                note="ангажираност като дял от броя показвания, по страница")
if not robustness.empty:
    safe_export(robustness, "устойчивост_заглавия_от_връзки",
                note="броеве със и без заглавията от споделените връзки")
safe_export(monthly_by_page_out, "профил_по_медия_и_месец", count_column="n",
            note="стандартизирани индекси по страница и месец" + EXCLUDED_NOTE)
safe_export(share_by_month, "дял_в_обема_по_месеци",
            note="дял на всяка страница в месечния обем, %")

summary = pd.DataFrame([
    {"показател": "публикации", "стойност": len(data)},
    {"показател": "с валидна цел", "стойност": len(model_data)},
    {"показател": "страници", "стойност": data["page_name"].nunique()},
    {"показател": "период от", "стойност": str(data["created_time"].min().date())},
    {"показател": "период до", "стойност": str(data["created_time"].max().date())},
    {"показател": "медианна ангажираност", "стойност": float(data["engagement"].median())},
    {"показател": "R² пълен модел", "стойност": ablation.iloc[0]["R²"]},
])
safe_export(summary, "обобщение", note="общи броеве и период")

# Описанието се строи след всички изнасяния, за да ги обхване всичките.
FILE_LIST = "\n".join(
    f"  export_{name}.csv".ljust(44) + f"{note}; {rows} реда"
    for name, rows, note in EXPORTED
)


# --- придружаващо описание за прегледа при изнасяне -------------------------
# Рецензентът трябва да види от какво ниво на агрегация идва всяко число и че
# никъде няма свободен текст или идентификатори. Описанието спестява въпроси и
# ускорява одобрението.

DESCRIPTION = f"""\
ОПИСАНИЕ НА ИЗНАСЯНИТЕ ФАЙЛОВЕ
Изследване: мултимодално моделиране на възвръщаемостта на когнитивното кодиране
в икономиката на вниманието
Дата на изпълнение: {SNAPSHOT:%Y-%m-%d}
Наблюдения в основата: {len(data)} публични публикации от {data['page_name'].nunique()} страници
Период: {data['created_time'].min():%Y-%m-%d} — {data['created_time'].max():%Y-%m-%d}

ХАРАКТЕР НА ДАННИТЕ
Всички файлове са агрегати. Никъде не се изнасят редове на ниво публикация,
текст на публикация, идентификатори, имена на потребители или коментари.
Единиците са публични страници на медийни организации, не физически лица.
Минимален размер на групата при изнасяне: {MIN_CELL} наблюдения.

ФАЙЛОВЕ ({len(EXPORTED)} на брой)
{FILE_LIST}

КОЛОНИ, КОИТО СЕ ПОВТАРЯТ
  n                 брой публикации в групата
  Spearman ρ        рангова корелация
  R²                обяснена дисперсия на модела
  z-стойности       стандартизирани съставни индекси (средно 0, ст. откл. 1)

ПРОИЗВОДНИ ПОКАЗАТЕЛИ
Признаците са лексикални и структурни характеристики на текста (дължина,
четимост, дял думи от предварително зададени лексикони). Основната целева
променлива е логаритъм на сбора реакции, коментари и споделяния, изчистен от
възрастта на публикацията и стандартизиран в рамките на страницата.

Част от таблиците ползват и други полета на Content Library, също само в
агрегиран вид: броя показвания (`дял_от_показванията` — ангажираност върху
показвания) и разбивката на реакциите по вид (`отклик_корелации` и
`негативност_на_отклика` — дял на гнева и тъгата от всички реакции). Никъде не
се изнася брой на ниво публикация.
"""

with open("export_ЧЕТИ_МЕ.txt", "w", encoding="utf-8") as handle:
    handle.write(DESCRIPTION)
print("✓ export_ЧЕТИ_МЕ.txt")

print(
    "\nГотово. За изнасяне подай всички файлове `export_*` заедно с описанието.\n"
    "Нито един не съдържа редове на ниво публикация, свободен текст или идентификатори."
)

# %%
# ============================================================================
#  КЛЕТКА 10 — Резултатите като фигури  ⚠ ЕДИНСТВЕНИЯТ ИЗХОД ПРЕЗ НОУТБУКА
# ============================================================================
# При изнасяне на ноутбук средата премахва изхода на клетките — `stdout`, HTML,
# таблици — и запазва само код, markdown и **изображения**. Затова всяко число,
# което трябва да напусне средата по този път, тук се рисува.
#
# Проверката за разкриване е същата, през `check_disclosure`. Изображението не
# е начин да се заобиколи правилото за минимален размер на групата — то е само
# друг носител на вече допустимия агрегат.

import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams.update({
    "figure.dpi": 130,          # четимо при мащабиране в текста на дисертацията
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

FIGURE_WIDTH = 9.0

#: Всяка произведена фигура, запазена и като PNG в паметта. Клетка 11 ги вгражда
#: в отчетния ноутбук, за да пътува всичко в един файл.
FIGURES: list[tuple[str, bytes]] = []


def emit(figure, title: str) -> None:
    """Показва фигурата и я запазва за вграждане."""
    import io

    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    FIGURES.append((title, buffer.getvalue()))
    plt.show()


def figure_table(frame: pd.DataFrame, title: str, name: str, count_column=None):
    """Рисува таблица като изображение, след проверката за разкриване."""
    check_disclosure(frame, name, count_column)

    body = frame.copy()
    for column in body.columns:
        if pd.api.types.is_float_dtype(body[column]):
            body[column] = body[column].map(lambda v: "" if pd.isna(v) else f"{v:.4g}")
        else:
            body[column] = body[column].astype(str)

    # Височината следва броя редове, а `bbox` кара таблицата да запълни осите —
    # иначе дългите таблици излизат с половин страница празно отдолу.
    height = 0.26 * (len(body) + 1) + 0.7
    figure, axes = plt.subplots(figsize=(FIGURE_WIDTH, height))
    axes.axis("off")
    axes.set_title(title, loc="left", fontsize=11, pad=12)

    table = axes.table(
        cellText=body.to_numpy(),
        colLabels=list(body.columns),
        cellLoc="center",
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (row, _), cell in table.get_celld().items():
        cell.set_linewidth(0.4)
        if row == 0:
            cell.set_text_props(weight="bold")
    figure.tight_layout()
    emit(figure, title)


# --- 1. Обобщение и аблация -------------------------------------------------
figure_table(summary, "Обобщение на извадката", "обобщение")
figure_table(ablation, "Аблация: R² по групи признаци", "аблация")

check_disclosure(ablation, "аблация")
figure, axes = plt.subplots(figsize=(FIGURE_WIDTH, 3.4))
axes.barh(ablation["вариант"], ablation["R²"], color="#4C72B0")
axes.set_xlabel("R² върху тестовия дял")
axes.set_title("Принос на всяка група признаци", loc="left")
axes.invert_yaxis()
figure.tight_layout()
emit(figure, "Принос на всяка група признаци")

# --- 2. Корелации -----------------------------------------------------------
figure_table(correlations, "Корелации признак ↔ ангажираност", "корелации", "n")

top = correlations.reindex(
    correlations["Spearman ρ"].abs().sort_values(ascending=False).index
).head(15)
figure, axes = plt.subplots(figsize=(FIGURE_WIDTH, 4.2))
colours = ["#C44E52" if v < 0 else "#55A868" for v in top["Spearman ρ"]]
axes.barh(top["признак"], top["Spearman ρ"], color=colours)
axes.axvline(0, color="black", linewidth=0.8)
axes.set_xlabel("Spearman ρ")
axes.set_title("Петнайсетте най-силни връзки (знакът има значение)", loc="left")
axes.invert_yaxis()
figure.tight_layout()
emit(figure, "Петнайсетте най-силни връзки")

# --- 3. Негативност ---------------------------------------------------------
figure_table(negativity, "Асиметрия на негативността", "негативност")

# --- 4. Профили -------------------------------------------------------------
figure_table(by_page.reset_index(), "Профил по страници (z-стойности)",
             "профил_по_страници", "n")

check_disclosure(monthly, "профил_по_месеци", "n")
figure, axes = plt.subplots(figsize=(FIGURE_WIDTH, 4.0))
for construct in CONSTRUCTS:
    if construct in monthly.columns:
        axes.plot(monthly["месец"], monthly[construct], label=construct, linewidth=1.4)
axes.set_ylabel("z-стойност")
axes.set_title("Динамика на конструктите по месеци", loc="left", pad=24)
# Легендата излиза над осите: пет линии на 36 месеца не оставят празно място,
# в което да застане, без да закрие част от данните.
axes.legend(ncol=len(CONSTRUCTS), fontsize=8, frameon=False,
            loc="lower center", bbox_to_anchor=(0.5, 1.005))
step = max(1, len(monthly) // 12)
axes.set_xticks(range(0, len(monthly), step))
axes.set_xticklabels(monthly["месец"][::step], rotation=45, ha="right")
figure.tight_layout()
emit(figure, "Динамика на конструктите по месеци")

# --- 5. Същите криви, но вътре във всяка медия ------------------------------
# Ако общият наклон се дължи на промяна в състава, тук той ще изчезне: вътре в
# една медия съставът е постоянен по построение. Ако се запази във всички пет,
# значи медиите наистина са променили начина си на писане.
# Изнасяната версия: клетка под MIN_CELL остава празнина в кривата, не точка.
check_disclosure(monthly_by_page_out, "профил_по_медия_и_месец", "n")

TRENDING = [c for c in ("натоварване", "забележимост") if c in monthly_by_page_out.columns]
figure, panels = plt.subplots(1, len(TRENDING), figsize=(FIGURE_WIDTH, 3.6), sharex=True)
panels = np.atleast_1d(panels)

for panel, construct in zip(panels, TRENDING):
    for page in sorted(monthly_by_page_out["страница"].unique()):
        block = monthly_by_page_out[monthly_by_page_out["страница"] == page].sort_values("месец")
        panel.plot(block["месец"], block[construct], label=page, linewidth=1.2)
    panel.set_title(construct, loc="left", fontsize=10)
    panel.set_ylabel("z-стойност")
    step = max(1, block["месец"].size // 6)
    panel.set_xticks(range(0, block["месец"].size, step))
    panel.set_xticklabels(block["месец"].to_numpy()[::step], rotation=45, ha="right")

panels[0].legend(fontsize=7, frameon=False, ncol=2)
figure.suptitle("Динамика вътре във всяка медия — проверка за ефект от състава",
                x=0.01, ha="left", fontsize=11)
figure.tight_layout()
emit(figure, "Динамика вътре във всяка медия")

# --- 6. Съставът сам по себе си ---------------------------------------------
check_disclosure(share_by_month, "дял_в_обема_по_месеци")
figure, axes = plt.subplots(figsize=(FIGURE_WIDTH, 3.4))
pages = [c for c in share_by_month.columns if c != "месец"]
axes.stackplot(share_by_month["месец"], *[share_by_month[p] for p in pages],
               labels=pages, alpha=0.85)
axes.set_ylabel("дял от месечния обем, %")
axes.set_ylim(0, 100)
axes.set_title("Състав на месечния обем по медии", loc="left", pad=24)
axes.legend(ncol=len(pages), fontsize=7, frameon=False,
            loc="lower center", bbox_to_anchor=(0.5, 1.005))
step = max(1, len(share_by_month) // 12)
axes.set_xticks(range(0, len(share_by_month), step))
axes.set_xticklabels(share_by_month["месец"][::step], rotation=45, ha="right")
figure.tight_layout()
emit(figure, "Състав на месечния обем по медии")

print(
    "Всички числа по-горе са нарисувани, а не отпечатани — при изнасяне на\n"
    "ноутбука текстовият изход отпада, изображенията остават."
)

# %%
# ============================================================================
#  КЛЕТКА 11 — Отчетен ноутбук: числата като markdown
# ============================================================================
# Markdown се запазва при изнасяне, изходът на клетките — не. Затова резултатите
# се записват като markdown **клетки** в отделен ноутбук.
#
# Защо отделен, а не в този: markdown клетка не може да се създаде отвътре по
# време на изпълнение — `IPython.display.Markdown` произвежда изход на клетка,
# който филтърът маха. Затова кодът пише нов .ipynb файл. Отделен е и за да не
# се блъска с автоматичното записване на отворения ноутбук.
#
# Предимството пред CSV е, че числата стават четими направо в изнесения файл и
# се копират в текста на дисертацията без междинна стъпка.

import base64
import json as _json

REPORT_PATH = Path("AttentionLab_Facebook_РЕЗУЛТАТИ.ipynb")
EMBED_FIGURES = True  # вгражда PNG-тата; изключи, ако файлът стане твърде голям


def markdown_table(frame: pd.DataFrame) -> str:
    """DataFrame като markdown таблица, без външни зависимости.

    `to_markdown()` изисква `tabulate`, а на нея не може да се разчита в чужда
    среда — а от липсваща зависимост тук би пропаднал целият отчет.
    """
    columns = [str(c) for c in frame.columns]

    def cell(value) -> str:
        if isinstance(value, float):
            return "" if pd.isna(value) else f"{value:.4g}"
        return str(value).replace("|", r"\|").replace("\n", " ")

    lines = ["| " + " | ".join(columns) + " |",
             "|" + "|".join("---" for _ in columns) + "|"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines)


def markdown_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


sections: list[tuple[str, pd.DataFrame, str, str | None]] = [
    ("Обобщение на извадката", summary, "обобщение", None),
    ("Аблация: R² по групи признаци", ablation, "аблация", None),
    ("Корелации признак ↔ ангажираност", correlations, "корелации", "n"),
    ("Асиметрия на негативността", negativity, "негативност", None),
    ("Профил по страници (z-стойности)", by_page.reset_index(), "профил_по_страници", "n"),
    ("Динамика по месеци (z-стойности)", monthly, "профил_по_месеци", "n"),
    # Заглавието е стабилно нарочно: локално файлът се именува по него, а S9 и E7
    # го търсят по име. Изключените клетки стоят в реда под заглавието.
    ("Динамика по медия и месец", monthly_by_page_out, "профил_по_медия_и_месец", "n"),
    ("Отклик: корелации на ниво публикация", response, "отклик_корелации", "n"),
    ("Негативност на отклика (дял гняв+тъга)", response_by_page, "негативност_на_отклика", "n"),
    ("Ангажираност като дял от показванията", rate_summary, "дял_от_показванията", "n"),
    ("Устойчивост: със и без заглавия от връзки", robustness, "устойчивост_заглавия_от_връзки", None),
    ("Дял в месечния обем, %", share_by_month, "дял_в_обема_по_месеци", None),
]

cells = [markdown_cell(
    f"# Резултати: Facebook (Meta Content Library)\n"
    f"\n"
    f"Изследване: мултимодално моделиране на възвръщаемостта на когнитивното "
    f"кодиране в икономиката "
    f"на вниманието.\n"
    f"\n"
    f"- Изпълнено: {SNAPSHOT:%Y-%m-%d}\n"
    f"- Публикации в основата: {len(data):,}\n"
    f"- Страници: {data['page_name'].nunique()}\n"
    f"- Период: {data['created_time'].min():%Y-%m-%d} — "
    f"{data['created_time'].max():%Y-%m-%d}\n"
    f"- Минимален размер на групата: {MIN_CELL} наблюдения\n"
    f"\n"
    f"Всички таблици са агрегати. Няма редове на ниво публикация, свободен "
    f"текст, идентификатори или имена на потребители. Единиците са публични "
    f"страници на медийни организации, не физически лица.\n"
)]

for title, frame, name, count_column in sections:
    if frame is None or getattr(frame, "empty", False):
        continue  # мярка без данни в това пускане
    # Същата проверка както при CSV и при фигурите — носителят не променя
    # какво е допустимо да напусне средата.
    check_disclosure(frame, name, count_column)
    # Бележка под заглавието, не в него: заглавието е името на файла навън.
    бележка = ""
    if name == "профил_по_медия_и_месец" and EXCLUDED_NOTE:
        бележка = f"_{EXCLUDED_NOTE[2:].capitalize()}._\n\n"
    cells.append(markdown_cell(f"## {title}\n\n{бележка}{markdown_table(frame)}\n"))

if EMBED_FIGURES and FIGURES:
    cells.append(markdown_cell("## Фигури\n"))
    for title, payload in FIGURES:
        encoded = base64.b64encode(payload).decode("ascii")
        cells.append(markdown_cell(
            f"### {title}\n\n![{title}](data:image/png;base64,{encoded})\n"
        ))

REPORT_PATH.write_text(
    _json.dumps(
        {
            "cells": cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python",
                               "name": "python3"},
                "language_info": {"name": "python"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        },
        ensure_ascii=False,
        indent=1,
    ),
    encoding="utf-8",
)

size_mb = REPORT_PATH.stat().st_size / 1024 / 1024
print(f"✓ {REPORT_PATH}  ({len(cells)} markdown клетки, {size_mb:.1f} MB)")
print(
    "\nОтвори го, за да се увериш какво съдържа, и изнеси него.\n"
    "Целият файл е markdown — филтърът при изнасяне няма какво да премахне."
)
