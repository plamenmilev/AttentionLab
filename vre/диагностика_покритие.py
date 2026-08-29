# %% [markdown]
# # Диагностика: защо API-то връща по-малко от интерфейса
#
# Самостоятелен ноутбук. **Не пипа нищо от работния** — само чете.
#
# ## Какво проверява
#
# Експортът през интерфейса дава 217 216 публикации с надпис за шестте страници,
# а извличането през API-то — 184 564. Покритието е **85.1% ± 2.3 пункта** през
# всичките 216 двойки медия×месец, без зависимост от време, обем, медия или вид
# съдържание. Изключени са вече: пропуски между прозорците, дубликати,
# публикации без текст, спънато страниране и таван на прозорец.
#
# Остава въпросът дали API-то изключва определени публикации, или връща различно
# подмножество при всяко питане. Трите теста ги разделят:
#
# | тест | какво разграничава |
# |:--|:--|
# | **A.** същата седмица, две отделни заявки | детерминиран филтър срещу променливо подмножество |
# | **B.** седмица наведнъж срещу ден по ден | ограничение на заявка срещу свойство на източника |
# | **C.** страницирането докрай, с брояч | тихо прекъсване при грешка |
#
# ## Цена
#
# Труд е най-малката страница. Трите проверени седмици съдържат 82, 115 и 109
# публикации. Общо под **1 500 изтеглени записа** — под 0.3% от седмичната квота.
#
# ## Как се чете резултатът
#
# * **A даде еднакви множества** → API-то изключва определени публикации
#   систематично. Разликата е негово свойство и се описва като такова.
# * **A даде различни множества** → връща се променливо подмножество. Тогава
#   обединението от повторни заявки расте и пълнотата е въпрос на повторения.
# * **B: ден по ден дава повече** → ограничение на ниво заявка, което седмичните
#   прозорци са прескачали. Това би било дефект в нашия код.
# * **C: страници > 1 и „още има“** → страницирането е спирало рано.

# %%
# ============================================================================
#  КЛЕТКА 1 — Настройка (същата като в работния ноутбук, съкратена)
# ============================================================================

import time
from datetime import datetime, timedelta

import pandas as pd

from metacontentlibraryapi import MetaContentLibraryAPIClient as client

client.set_default_version(client.LATEST_VERSION)

spec = client.openapi_spec()


def resolve_ref(node, root):
    """Разгъва `$ref`, иначе списъкът с параметри излиза празен."""
    seen = 0
    while isinstance(node, dict) and "$ref" in node and seen < 10:
        target, seen = root, seen + 1
        for part in node["$ref"].lstrip("#/").split("/"):
            target = target.get(part, {}) if isinstance(target, dict) else {}
        node = target
    return node


def path_parameters(path: str, verb: str = "get") -> set:
    entry = spec.get("paths", {}).get(path, {})
    names = set()
    for source in (entry.get("parameters", []), entry.get(verb, {}).get("parameters", [])):
        for item in source:
            item = resolve_ref(item, spec)
            if isinstance(item, dict) and item.get("name"):
                names.add(item["name"])
    return names


SUFFIX_BLOCKLIST = ("estimate", "count", "summary", "job", "status", "results", "download")


def pick_path(topic: str, kind: str):
    """Същият подбор като в работния ноутбук — иначе сравнението не важи."""
    best, best_score = None, -1
    for path in spec.get("paths", {}):
        low = path.lower()
        if topic not in low or kind not in low:
            continue
        if any(low.rstrip("/").endswith(s) for s in SUFFIX_BLOCKLIST):
            continue
        score = 10 - low.count("/") + (5 if low.rstrip("/").endswith(kind + "s") else 0)
        if score > best_score:
            best, best_score = path, score
    return best


POST_PATH = pick_path("facebook", "post") or "/facebook/posts"
POST_ACCEPTS = path_parameters(POST_PATH)
WANTED_FIELDS = "id,creation_time,text,statistics,surface"

print(f"път за публикации: {POST_PATH}")
print(f"приема: {sorted(POST_ACCEPTS)}")


def supported(path: str, params: dict) -> dict:
    accepted = path_parameters(path)
    return {k: v for k, v in params.items() if k in accepted} if accepted else dict(params)


def post_params(surface_id: str, since: str, until: str) -> dict:
    """Точно същите параметри като в работния ноутбук."""
    params = {
        "surface_ids": surface_id,
        "since": since,
        "until": until,
        "fields": WANTED_FIELDS,
    }
    if "limit" in POST_ACCEPTS:
        params["limit"] = 100
    return supported(POST_PATH, params) | {"surface_ids": surface_id}


def call(path: str, params: dict, retries: int = 2):
    for attempt in range(retries + 1):
        try:
            return client.get(path=path, params=params, estimate=False)
        except Exception as error:
            message = str(error)
            transient = any(code in message for code in ("502", "503", "504", "Timeout"))
            if transient and attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            print(f"    [x] {type(error).__name__}: {message[:160]}")
            return None


def as_records(response) -> list:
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
    return []


def collect_verbose(response, max_pages: int = 10_000) -> dict:
    """Страницира и ДОКЛАДВА как е спряло — работният ноутбук това го премълчава.

    Там `collect` прекъсва при грешка и връща частичното, а прозорецът въпреки
    това се отбелязва като приключен. Ако загубата идва оттам, тук ще се види.
    """
    if response is None:
        return {"records": [], "pages": 0, "още_има": None, "спряло_с": "няма отговор"}

    records, pages, stopped = as_records(response), 1, "докрай"
    while pages < max_pages:
        try:
            if not client.has_next_page(response):
                break
            response = client.query_next_page(response)
        except Exception as error:
            stopped = f"{type(error).__name__}: {str(error)[:80]}"
            break
        records += as_records(response)
        pages += 1

    more = None
    try:
        more = bool(client.has_next_page(response))
    except Exception:
        pass
    return {"records": records, "pages": pages, "още_има": more, "спряло_с": stopped}


def ids_of(records) -> set:
    out = set()
    for record in records:
        value = record.get("id") or record.get("post_id")
        if value:
            out.add(str(value))
    return out


# %%
# ============================================================================
#  КЛЕТКА 2 — Трите теста
# ============================================================================
# Труд, surface_id потвърден по `surface.username` == "trud.bg".
# Очакваните броеве идват от експорта през интерфейса за същите дати.

SURFACE_ID = "740018527933159"
СЕДМИЦИ = [
    ("2024-03-04", "2024-03-10", 82),
    ("2025-01-06", "2025-01-12", 115),
    ("2025-09-01", "2025-09-07", 109),
]

изтеглени = 0
редове = []

for since, until, очаквани in СЕДМИЦИ:
    print(f"\n=== {since} — {until}   (интерфейсът показва {очаквани}) ===")

    # --- ТЕСТ A: същата заявка два пъти ------------------------------------
    първо = collect_verbose(call(POST_PATH, post_params(SURFACE_ID, since, until)))
    второ = collect_verbose(call(POST_PATH, post_params(SURFACE_ID, since, until)))
    изтеглени += len(първо["records"]) + len(второ["records"])
    a, b = ids_of(първо["records"]), ids_of(второ["records"])

    print(f"  A. заявка 1: {len(a):>4} записа, {първо['pages']} стр., "
          f"още има: {първо['още_има']}, спряло: {първо['спряло_с']}")
    print(f"     заявка 2: {len(b):>4} записа, {второ['pages']} стр., "
          f"още има: {второ['още_има']}, спряло: {второ['спряло_с']}")
    print(f"     еднакви ли са: {'ДА' if a == b else 'НЕ'}   "
          f"общи {len(a & b)}, само в 1: {len(a - b)}, само в 2: {len(b - a)}, "
          f"обединение {len(a | b)}")

    # --- ТЕСТ B: ден по ден -------------------------------------------------
    по_дни = set()
    ден = datetime.strptime(since, "%Y-%m-%d")
    край = datetime.strptime(until, "%Y-%m-%d")
    недоизчетени = 0
    while ден <= край:
        d = ден.strftime("%Y-%m-%d")
        r = collect_verbose(call(POST_PATH, post_params(SURFACE_ID, d, d)))
        изтеглени += len(r["records"])
        по_дни |= ids_of(r["records"])
        недоизчетени += 1 if r["още_има"] else 0
        ден += timedelta(days=1)

    print(f"  B. ден по ден: {len(по_дни):>4} записа   "
          f"({'ПОВЕЧЕ от седмичната' if len(по_дни) > len(a) else 'не повече'})")
    if недоизчетени:
        print(f"     [!] {недоизчетени} дневни заявки са спрели с недоизчетени страници")

    събрано = a | b | по_дни
    покритие = len(събрано) / очаквани if очаквани else float("nan")
    print(f"  -> всичко събрано: {len(събрано)} от {очаквани}  ({покритие:.0%} покритие)")

    редове.append({
        "седмица": since, "интерфейс": очаквани, "заявка 1": len(a), "заявка 2": len(b),
        "ден по ден": len(по_дни), "обединение": len(събрано),
        "покритие": round(покритие, 3), "A еднакви": a == b,
    })

print("\n" + "=" * 74)
таблица = pd.DataFrame(редове)
print(таблица.to_string(index=False))
print(f"\nизтеглени записа за диагностиката: {изтеглени:,}")

# --- заключение --------------------------------------------------------------
if таблица["покритие"].min() >= 0.98:
    print("\nИЗВОД: API-то връща всичко. Недостигът е в НАШИЯ код — търси в "
          "`fetch_all`, където прозорецът се отбелязва като приключен безусловно, "
          "дори когато страницирането е прекъснало по-рано.")
elif not таблица["A еднакви"].all():
    print("\nИЗВОД: две еднакви заявки дават РАЗЛИЧНИ множества — API-то връща "
          "променливо подмножество. Пълнотата тогава е въпрос на повторения, а "
          "колонката „обединение“ показва колко се печели от второ питане.")
elif (таблица["ден по ден"] > таблица["заявка 1"]).any():
    print("\nИЗВОД: ден по ден дава повече от седмица наведнъж — ограничение на "
          "ниво заявка. Седмичните прозорци са били твърде едри и това е дефект "
          "в нашия код, не свойство на източника.")
else:
    print("\nИЗВОД: заявките са устойчиви и пълни, но под интерфейса — API-то "
          "изключва определени публикации систематично. Разликата е свойство на "
          "източника, описва се като такова, и F1 остава валиден върху "
          "подмножеството, което API-то дефинира.")
