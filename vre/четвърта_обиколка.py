# %% [markdown]
# # Четвърта обиколка във VRE — шестте останали страници
#
# Клетките тук са **цели** и се поставят на мястото на съответните в
# `AttentionLab_Facebook.ipynb`, без ръчно редактиране:
#
# * **Клетка А** заменя изцяло Клетка 2 („Извличане на данните“).
# * **Клетка Б** е нова и се поставя веднага след нея.
#
# Останалите клетки на ноутбука не се пипат.
#
# Какво е сменено спрямо третата обиколка: шестте страници, които още не са
# теглени в средата, и квотата — пълен прозорец от 500 000. Дневният прозорец
# (`WINDOW_DAYS = 1`) остава; той е причината обиколките да дават пълно покритие.
#
#     Bloomberg           23 891
#     Блиц                33 868
#     Euronews Bulgaria   33 595
#     БГНЕС               47 465
#     Bulgaria ON AIR     64 856
#     Евроком             75 237
#     -------------------------------
#     общо               278 912   ← уникални в изнесените таблици
#
# Събират се в един прозорец: при бюджет 485 000 (500 000 − 15 000) дори
# най-лошото наблюдавано съотношение изтеглени/уникални (1.7) дава 474 150.
# Редът пак е възходящ по обем — каквото приключи, приключва цяло, и по първата
# приключила страница се вижда реалното съотношение, преди да е похарчено за
# Евроком.
#
# След тази обиколка всичките четиринайсет страници са сверени по двата пътя
# на получаване, а шестте страници на F1 (Труд, БНТ, NOVA, 24 Часа, БТА, bTV)
# са изтеглени с дневни прозорци — тоест F1 може да се преизчисли.
#
# Потвърдените потребителски имена от Content Library експортите са вписани в
# `CONFIRMED_USERNAMES`: три пъти в този проект сме събирали грешния източник
# заради прилика в имената, тъй че самоличността се сверява, а не се предполага.

# %% [markdown]
# ## Клетка 0 — какво има в кеша (не харчи квота)
#
# Пуска се **преди** Клетка А. Не прави нито една заявка: само чете
# `cache_facebook/` и показва какво е останало от предишните обиколки.
#
# Този път няма какво да се чисти: нито една от шестте страници не е теглена в
# средата досега, тъй че кешът им е празен по определение. Клетката остава
# като опис — вижда се, че осемте вече сверени страници са там с `done = да`,
# и че за шестте нови няма файлове.

# %%
from pathlib import Path
import json

CACHE_DIR = Path("cache_facebook")

#: Изтриване на кеша за страниците от PAGES. Изключено по подразбиране:
#: изтритото не се връща, а решението е съзнателно, не по навик.
ИЗЧИСТИ = False

#: Страници, чийто кеш може да е от седмични прозорци и подлежи на чистене.
#: Празно: шестте страници на тази обиколка не са теглени досега.
ОТ_ПЪРВАТА_ОБИКОЛКА: dict[str, str] = {}

if not CACHE_DIR.exists():
    print("кешът е празен — първо пускане")
else:
    print(f"{'файл':<24}{'записи':>9}{'версия':>8}{'прозорец':>10}  готов")
    for data_path in sorted(CACHE_DIR.glob("*.jsonl")):
        state_path = data_path.with_suffix(".state.json")
        записи = sum(1 for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip())
        state = {}
        if state_path.exists():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        print(f"{data_path.stem:<24}{записи:>9,}{state.get('version', '—'):>8}"
              f"{str(state.get('window_days', '—')):>10}  {'да' if state.get('done') else 'не'}")

    print()
    for име, surface_id in ОТ_ПЪРВАТА_ОБИКОЛКА.items():
        файлове = [CACHE_DIR / f"{surface_id}.jsonl", CACHE_DIR / f"{surface_id}.state.json"]
        налични = [f for f in файлове if f.exists()]
        if not налични:
            print(f"  {име}: няма кеш — нищо за чистене")
            continue
        if ИЗЧИСТИ:
            for f in налични:
                f.unlink()
            print(f"  {име}: изтрити {len(налични)} файла — обиколката ще е чиста")
        else:
            общо = sum(f.stat().st_size for f in налични) / 2**20
            print(f"  {име}: {len(налични)} файла, {общо:.1f} MB — "
                  "сложи ИЗЧИСТИ = True, ако искаш чисто сравнение")

# %% [markdown]
# ## Клетка А — заменя изцяло Клетка 2
#
# ⚠ Преди пускане: сверѝ `QUOTA_REMAINING` с това, което показва платформата.
# `FETCH_ENABLED = True` значи, че клетката ще харчи квота.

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

#: Подредени по очакван обем, възходящо (по нашия корпус за същия период).
#: Целта е първата приключила страница да дойде бързо: по нея се измерва
#: колко от квотата струва едно извличане, преди да е похарчена за Евроком.
PAGES = {
    "Bloomberg": "https://www.facebook.com/BloombergTVBG",            # ~23 891
    "Блиц": "https://www.facebook.com/blitz.bg",                      # ~33 868
    "Euronews Bulgaria": "https://www.facebook.com/bg.euronews",      # ~33 595
    "БГНЕС": "https://www.facebook.com/NewsBGNES",                    # ~47 465
    "Bulgaria ON AIR": "https://www.facebook.com/BulgariaONAIR",      # ~64 856
    "Евроком": "https://www.facebook.com/EurocomNews",                # ~75 237
}

#: Официалните сайтове — най-силният филтър при търсене на страница.
#: Показваните имена се повтарят между десетки страници; домейнът — не.
WEBSITES = {
    "Bloomberg": "bloombergtv.bg",
    "Блиц": "blitz.bg",
    "Euronews Bulgaria": "euronewsbulgaria.com",
    "БГНЕС": "bgnes.bg",
    "Bulgaria ON AIR": "bgonair.bg",
    "Евроком": "eurocom.bg",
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
    #: Седмичните прозорци губеха 5–10% от публикациите тихо. Диагностиката
    #: (`диагностика_покритие.ipynb`) го показа върху три седмици на Труд:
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
    #: ⚠ При дневни прозорци извличането започва отначало: старият кеш е от
    #: седмични и е непълен. Шестте страници са 278 912 записа в изнесените
    #: таблици, тоест бюджетът трябва да ги побира и при съотношение 1.7.
    #: За тях кеш няма — всичко се тегли за първи път.
    QUOTA_REMAINING = 500_000  # ⚠ сверѝ с платформата преди пускане
    SAFETY_MARGIN = 15_000     # покрива грешка в оценката и повторни опити

    #: Изключено = клетката работи само с кеша и не прави нито една заявка за
    #: данни. Така повторното ѝ пускане — заради рестарт на ядрото, промяна в
    #: следваща клетка или просто по навик — не може да похарчи квота.
    #:
    #: Включва се съзнателно, когато има какво да се тегли и квота за него.
    FETCH_ENABLED = True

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
        "DW": "dw.bulgarian",
        "БНР Новини": "bnradio",
        "Новините на NOVA": "novinite.nova",
        "БНТ Новини": "novinite.bnt",
        # Останалите от първата обиколка остават тук: ако някой ден се пусне
        # смесен набор, потвърдените имена не бива да се губят.
        "Труд": "trud.bg",
        "24 Часа": "24chasa",
        "БТА": "BulgarianNewsAgency",
        # Три различни страници се явиха под това име, преди да излезе вярната:
        #   @btvnewslive      — канадска телевизия, 64 855 чужди публикации
        #   @btv.novinite.bg  — друга българска страница, сайт novinite.btv.bg
        #   @btvnews          — тази: сайт btvnovinite.bg, съвпада с адреса
        # Затова потвърждаването е по наблюдавано потребителско име, а не по
        # заглавие: и трите се казват „bTV Новините“ с дребни разлики.
        "bTV Новините": "btvnews",
        # Четвъртата обиколка. Всяко от шестте е единственото потребителско име
        # в съответния изнесен файл от Content Library — оттам е взето.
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


# %% [markdown]
# ## Клетка Б — нова, веднага след Клетка А
#
# Сравнява покритието **вътре в средата**: месечните броеве от нашия корпус са
# вписани като литерал, а навън излиза само таблицата с двата броя и разликата.
#
# Ползва `safe_export` и `MIN_CELL` от клетката за изнасяне по-долу в ноутбука.
# Ако тя още не е изпълнена, клетката се справя и без нея — тогава записва
# файловете сама, със същата проверка за минимален размер на групата.

# %%
# Проверката за разкриване е задължителна и когато `safe_export` още не е
# дефиниран: правилата не зависят от това коя клетка е изпълнена преди коя.
try:
    safe_export
except NameError:
    MIN_CELL = 30

    def safe_export(frame, name, count_column=None, note=""):
        if len(frame) > 500:
            raise ValueError(f"{name}: {len(frame)} реда — прилича на данни на ниво публикация")
        if count_column and (frame[count_column] < MIN_CELL).any():
            малки = int((frame[count_column] < MIN_CELL).sum())
            raise ValueError(f"{name}: {малки} групи под {MIN_CELL} наблюдения")
        frame.to_csv(f"export_{name}.csv", index=False, encoding="utf-8-sig")
        print(f"✓ export_{name}.csv  ({len(frame)} реда)")

# Базата за сравнение са **редовете в изнесените таблици** на Content Library,
# в периода 07.2023 — 06.2026, внесени тук като литерал.
#
# Нарочно е експортът, а не нашата аналитична таблица: поглъщането изхвърля
# публикациите без никакъв текст (при NOVA това са 32 видеа и споделяния), тъй
# че сравнение срещу него би приписало на извличането разлика, която идва от
# нашия филтър. Сравняват се двата ПЪТЯ НА ПОЛУЧАВАНЕ, не извличането срещу
# анализа.
МЕСЕЧНО_ЛОКАЛНО = {
    "Bloomberg": {
        "2023-07": 569,
        "2023-08": 547,
        "2023-09": 530,
        "2023-10": 628,
        "2023-11": 599,
        "2023-12": 493,
        "2024-01": 678,
        "2024-02": 697,
        "2024-03": 707,
        "2024-04": 715,
        "2024-05": 699,
        "2024-06": 699,
        "2024-07": 688,
        "2024-08": 721,
        "2024-09": 688,
        "2024-10": 749,
        "2024-11": 723,
        "2024-12": 685,
        "2025-01": 765,
        "2025-02": 688,
        "2025-03": 735,
        "2025-04": 729,
        "2025-05": 744,
        "2025-06": 717,
        "2025-07": 770,
        "2025-08": 722,
        "2025-09": 612,
        "2025-10": 628,
        "2025-11": 615,
        "2025-12": 531,
        "2026-01": 518,
        "2026-02": 512,
        "2026-03": 722,
        "2026-04": 706,
        "2026-05": 626,
        "2026-06": 736,
    },
    "Блиц": {
        "2023-07": 224,
        "2023-08": 531,
        "2023-09": 944,
        "2023-10": 708,
        "2023-11": 625,
        "2023-12": 523,
        "2024-01": 486,
        "2024-02": 485,
        "2024-03": 600,
        "2024-04": 555,
        "2024-05": 690,
        "2024-06": 836,
        "2024-07": 744,
        "2024-08": 896,
        "2024-09": 760,
        "2024-10": 865,
        "2024-11": 851,
        "2024-12": 927,
        "2025-01": 907,
        "2025-02": 912,
        "2025-03": 1023,
        "2025-04": 887,
        "2025-05": 824,
        "2025-06": 1062,
        "2025-07": 988,
        "2025-08": 876,
        "2025-09": 1327,
        "2025-10": 1465,
        "2025-11": 1367,
        "2025-12": 1500,
        "2026-01": 1359,
        "2026-02": 1449,
        "2026-03": 1522,
        "2026-04": 1518,
        "2026-05": 1249,
        "2026-06": 1383,
    },
    "Euronews Bulgaria": {
        "2023-07": 1462,
        "2023-08": 1284,
        "2023-09": 1417,
        "2023-10": 1546,
        "2023-11": 1325,
        "2023-12": 1066,
        "2024-01": 1045,
        "2024-02": 923,
        "2024-03": 904,
        "2024-04": 805,
        "2024-05": 822,
        "2024-06": 822,
        "2024-07": 783,
        "2024-08": 647,
        "2024-09": 701,
        "2024-10": 881,
        "2024-11": 847,
        "2024-12": 806,
        "2025-01": 830,
        "2025-02": 771,
        "2025-03": 858,
        "2025-04": 792,
        "2025-05": 889,
        "2025-06": 857,
        "2025-07": 854,
        "2025-08": 668,
        "2025-09": 816,
        "2025-10": 909,
        "2025-11": 931,
        "2025-12": 906,
        "2026-01": 874,
        "2026-02": 876,
        "2026-03": 938,
        "2026-04": 902,
        "2026-05": 927,
        "2026-06": 911,
    },
    "БГНЕС": {
        "2023-07": 874,
        "2023-08": 790,
        "2023-09": 651,
        "2023-10": 603,
        "2023-11": 541,
        "2023-12": 597,
        "2024-01": 695,
        "2024-02": 592,
        "2024-03": 698,
        "2024-04": 640,
        "2024-05": 706,
        "2024-06": 1265,
        "2024-07": 1540,
        "2024-08": 1807,
        "2024-09": 1781,
        "2024-10": 1932,
        "2024-11": 1871,
        "2024-12": 1613,
        "2025-01": 1791,
        "2025-02": 1636,
        "2025-03": 1578,
        "2025-04": 1534,
        "2025-05": 1585,
        "2025-06": 1621,
        "2025-07": 1585,
        "2025-08": 1578,
        "2025-09": 1599,
        "2025-10": 1662,
        "2025-11": 1583,
        "2025-12": 1444,
        "2026-01": 1608,
        "2026-02": 1493,
        "2026-03": 1571,
        "2026-04": 1530,
        "2026-05": 1467,
        "2026-06": 1404,
    },
    "Bulgaria ON AIR": {
        "2023-07": 1815,
        "2023-08": 1718,
        "2023-09": 1662,
        "2023-10": 1676,
        "2023-11": 1711,
        "2023-12": 1730,
        "2024-01": 1891,
        "2024-02": 1816,
        "2024-03": 1677,
        "2024-04": 1292,
        "2024-05": 1263,
        "2024-06": 1281,
        "2024-07": 1355,
        "2024-08": 1269,
        "2024-09": 1240,
        "2024-10": 1372,
        "2024-11": 1532,
        "2024-12": 1640,
        "2025-01": 1784,
        "2025-02": 1628,
        "2025-03": 1866,
        "2025-04": 1933,
        "2025-05": 2014,
        "2025-06": 1946,
        "2025-07": 2177,
        "2025-08": 2036,
        "2025-09": 2119,
        "2025-10": 2347,
        "2025-11": 2164,
        "2025-12": 2120,
        "2026-01": 2219,
        "2026-02": 2040,
        "2026-03": 2138,
        "2026-04": 2175,
        "2026-05": 2055,
        "2026-06": 2155,
    },
    "Евроком": {
        "2023-07": 1371,
        "2023-08": 605,
        "2023-09": 1060,
        "2023-10": 1234,
        "2023-11": 1824,
        "2023-12": 1257,
        "2024-01": 1568,
        "2024-02": 1673,
        "2024-03": 1899,
        "2024-04": 1646,
        "2024-05": 1516,
        "2024-06": 1658,
        "2024-07": 1735,
        "2024-08": 662,
        "2024-09": 1345,
        "2024-10": 1867,
        "2024-11": 3004,
        "2024-12": 2386,
        "2025-01": 1924,
        "2025-02": 2896,
        "2025-03": 4017,
        "2025-04": 3761,
        "2025-05": 3299,
        "2025-06": 3194,
        "2025-07": 3477,
        "2025-08": 2001,
        "2025-09": 3251,
        "2025-10": 2587,
        "2025-11": 2309,
        "2025-12": 2322,
        "2026-01": 3064,
        "2026-02": 3243,
        "2026-03": 3064,
        "2026-04": 725,
        "2026-05": 544,
        "2026-06": 1249,
    },
}

_локални = pd.DataFrame(
    [{"page_name": стр, "месец": м, "локално": n}
     for стр, месеци in МЕСЕЧНО_ЛОКАЛНО.items() for м, n in месеци.items()]
)

# Времето се превръща тук, а не се разчита на Клетка 3: тя е СЛЕД тази и до
# нея `created_time` са низове, точно както ги връща API-то. Клетката трябва да
# работи там, където е поставена, а не само в един конкретен ред на изпълнение.
_време = pd.to_datetime(posts["created_time"], utc=True, errors="coerce")
_vre = (
    posts.assign(месец=_време.dt.strftime("%Y-%m"))
    .dropna(subset=["месец"])
    .groupby(["page_name", "месец"])
    .size()
    .rename("vre")
    .reset_index()
)

покритие = _локални.merge(_vre, on=["page_name", "месец"], how="outer").fillna(0)
покритие[["локално", "vre"]] = покритие[["локално", "vre"]].astype(int)
покритие["разлика"] = покритие["vre"] - покритие["локално"]
# `replace(0, pd.NA)` прави колоната object и делението връща object, върху
# който `.round` не работи. Затова знаменателят остава float и нулите стават NaN.
_знаменател = покритие["локално"].astype(float)
покритие["дял"] = (покритие["vre"] / _знаменател.where(_знаменател > 0)).round(3)

по_страници = (
    покритие.groupby("page_name")[["локално", "vre", "разлика"]].sum().reset_index()
)
по_страници["дял"] = (по_страници["vre"] / по_страници["локално"]).round(4)

print("ПОКРИТИЕ ПО СТРАНИЦИ")
print(по_страници.to_string(index=False))
print()
print(f"общо локално: {покритие['локално'].sum():,}")
print(f"общо VRE:     {покритие['vre'].sum():,}")
print(f"дял:          {покритие['vre'].sum() / max(1, покритие['локално'].sum()):.1%}")

# Страница, която изобщо не е изтеглена (бюджетът е свършил преди нея), не е
# „разминаване“ — тя е липса. Ако не се отдели, тридесет и шестте ѝ месеца
# заливат таблицата с −100% и затрупват единственото, което се проверява:
# съвпадат ли изтеглените.
неизтеглени = sorted(set(_локални["page_name"]) - set(_vre["page_name"]))
if неизтеглени:
    print()
    print("НЕ СА ИЗТЕГЛЕНИ, изключени от сравнението:")
    print("  " + ", ".join(неизтеглени))
    покритие = покритие[~покритие["page_name"].isin(неизтеглени)]
    по_страници = по_страници[~по_страници["page_name"].isin(неизтеглени)]
    остават = покритие["page_name"].nunique()
    print(f"  сравнението важи за {остават} страници")

# Месеците, където разликата е над 2% — те са интересните. При пълно съвпадение
# таблицата излиза празна и това е самият резултат.
разминавания = покритие[
    (покритие["локално"] >= MIN_CELL)
    & ((покритие["разлика"]).abs() / покритие["локално"].clip(lower=1) > 0.02)
].sort_values("разлика")

print()
print(f"МЕСЕЦИ С РАЗМИНАВАНЕ НАД 2%: {len(разминавания)} от {len(покритие)}")
if not разминавания.empty:
    print(разминавания.to_string(index=False))
else:
    print("  няма — дневните прозорци дават същото, което дава интерфейсът")

# Изнася се само агрегатът: страница × месец с два броя. Проверката за
# разкриване важи и тук, макар че броевете са на публикации, не на хора.
safe_export(
    покритие[покритие["локално"] >= MIN_CELL],
    "покритие_vre_срещу_локално",
    count_column="локално",
    note="брой публикации по страница и месец: VRE срещу изнесените таблици",
)
safe_export(
    по_страници,
    "покритие_по_страници",
    count_column="локално",
    note="същото, обобщено по страница",
)
