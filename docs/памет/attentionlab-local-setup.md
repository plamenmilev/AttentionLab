---
name: attentionlab-local-setup
description: "Локална среда и производителност на AttentionLab — venv, pandas 3, тежки стъпки"
metadata: 
  node_type: memory
  type: project
  originSessionId: c4441f31-374b-4e95-80a1-d1523f050381
  modified: 2026-09-13T15:33:14.672Z
---

Средата: Python 3.11.6; AttentionLab ползва собствен `.venv` (създава се от
`setup.cmd`). Инсталираният pandas е **3.0.5** — `is_datetime64tz_dtype` и
`groupby.apply(include_groups=True)` са премахнати; ползвай
`isinstance(dtype, pd.DatetimeTZDtype)` и векторизирани алтернативи.

`sentence-transformers` + `torch` са нарочно извън `requirements.txt` (~2 GB) —
стоят в `requirements-embeddings.txt`. Без тях A2, B2, C1, S4, S5 и S7 се отказват с обяснение (C1 и S7 искат и CLIP).

**Три стъпки бяха тесни места при корпус от милиони редове (всички вече оправени):**

1. `.ods` е zip-нат XML; 417 MB не се четат с pandas. Има собствен стрийминг
   четец в `attentionlab/ingest.py` → parquet веднъж (~2 мин за целия корпус).
2. Стратифицираната извадка не бива да строи низови ключове за 3.5 млн. реда —
   ползват се целочислени кодове (иначе е минути вместо секунди).
3. Признаците от изображения отварят 65 000 JPEG файла — задължителни са
   `ThreadPoolExecutor` + sqlite кеш + `Image.draft`.

**Тих капан в pandas 3:** `.astype("int64")` върху времеви индекс **не** връща
наносекунди — единицата зависи от dtype-а. Делението на 1e9 смачкваше целия
времеви мащаб и плъзгащите прозорци обхващаха целия корпус вместо зададените
часове, без никаква грешка. Затова конверсията е събрана в
`attentionlab/timeutils.py` (`epoch_seconds`) и е независима от единицата.
Никога не пиши `.astype("int64")` върху време в този проект.

**Защо е важно:** при добавяне на нови признаци или платформи същите капани
се появяват веднага.

**Как да се прилага:** привеждането на типовете (`coerce_types`) трябва да е
**след** извадката, не преди — това беше най-скъпата грешка.
Кросмодалният текст се кодира с `clip-ViT-B-32-multilingual-v1`, не с
оригиналния CLIP енкодер (той е само за английски).

**Кешове, които не бива да се трият по навик:** `data/cache/embeddings.sqlite`
(2.97 GB — часове CLIP и текст наново), `data/interim/теми_<платформа>_w48_t0.80.parquet`
(веригите по тема за E5/S5; строят се от аналитичната таблица — ако тя се смени,
те се трият и се строят наново, ~15 мин). `outputs/архив/` държи надживелите
пускания — преместени, не изтрити.

**Модули без `main`:** `facebook_import` и `dissertation_export` се викат като
функции (`import_results()`, `export()`); `python -m` върху тях излиза с 0 и не
прави нищо. `heterogeneity`, `roadmap`, `youtube_*` имат `main`.

## Капани при работа през Bash tool под Windows (повтарящи се)

* **Конзолата е cp1251.** Кирилица в `print` пада с `UnicodeEncodeError` или
  излиза като мокет. Работещият шаблон: скриптът пише в `scratch_o.txt` с
  utf-8, после `python -c "sys.stdout.buffer.write(open(...,'rb').read())"`.
  `writable_console()` в проекта го решава за модулите, не за `python -c`.
* **Heredoc мачка `\n`.** В `python - <<'PY'` низ като `'\n'` понякога пристига
  като истински нов ред → „unterminated string literal“. Хванало ме е поне пет
  пъти. За код с escape-и: Write/Edit tool, или `chr(10)` / `chr(92)+'n'`.
* **Глобове с кирилица в bash не работят** (`ls outputs/tables/Описания_*` →
  „No such file“). Пътищата с кирилица се обхождат от Python.
* **`du -sh` върху `.venv` и 90 000 миниатюри** надхвърля 120 с и отива във
  фон; за размери — Python с `rglob`.
* **Работната папка се връща** на `W:\Projects\Claude` между извиквания; всяка
  команда започва с `cd "W:/Projects/Claude/AttentionLab"`.

Свързано: [[dissertation-attention-economy]], [[facebook-content-library]]
