"""Страница „Данни“ — зареждане, съответствие на колоните, проверка на качеството."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from _bootstrap import get_data, page

from attentionlab.ingest import ingest_all, load_sources
from attentionlab.loaders import read_raw, to_canonical
from attentionlab.pipeline import invalidate_cache
from attentionlab.schema import CANONICAL_COLUMNS, validate
from attentionlab.synthetic import generate_all, ground_truth_frame

config = page("Данни", "🗃")

st.title("Данни")
st.markdown(
    "Суровите данни са `.ods` файлове в `data/raw/{web,facebook,youtube}/`, "
    "по един на източник. Те се преобразуват веднъж в parquet, а съответствието "
    "колона→поле се задава в `config.yaml`, раздел `datasets`."
)

# --------------------------------------------------------------------------
#  Обработка на суровите .ods файлове
# --------------------------------------------------------------------------
st.subheader("Обработка на суровите файлове")

raw_root = config.paths.resolved("raw")
raw_counts = {
    platform: len(list((raw_root / platform).glob("*.ods")))
    for platform in ("web", "facebook", "youtube")
    if (raw_root / platform).exists()
}

if raw_counts:
    st.caption(
        "Намерени `.ods` файлове: "
        + " · ".join(f"**{p}**: {n}" for p, n in raw_counts.items())
    )

col_ingest, col_demo, col_reload = st.columns(3)

with col_ingest:
    if st.button("Обработи суровите данни → parquet", use_container_width=True, type="primary"):
        status = st.status("Четене на суровите файлове…", expanded=True)
        try:
            reports = ingest_all(config, progress=status.write)
        except Exception as exc:
            status.update(label="Обработката се провали", state="error")
            st.error(str(exc))
        else:
            status.update(label="Готово", state="complete")
            invalidate_cache(config)
            st.session_state.pop("analysis_data", None)
            st.cache_data.clear()
            for report in reports:
                st.dataframe(report.to_frame(), use_container_width=True, hide_index=True)

with col_demo:
    has_demo = any(d.demo for d in config.datasets)
    if st.button(
        "Генерирай демо данни",
        use_container_width=True,
        disabled=not has_demo,
        help=(
            "Синтетични данни с известни ефекти — за проверка на процедурите."
            if has_demo
            else "Няма датасет с `demo: true` в config.yaml — работи се с реалните данни."
        ),
    ):
        with st.spinner("Генериране…"):
            written = generate_all(config)
            invalidate_cache(config)
        st.session_state.pop("analysis_data", None)
        st.cache_data.clear()
        st.success("Записани: " + ", ".join(f"`{k}` ({v} реда)" for k, v in written.items()))

with col_reload:
    if st.button("Преизчисли признаците", use_container_width=True):
        invalidate_cache(config)
        get_data(force=True)
        st.success("Кешът е изчистен и признаците са преизчислени.")

with st.expander("Регистър на източниците (`sources.yaml`)"):
    try:
        registry = load_sources()
        st.dataframe(registry, use_container_width=True, hide_index=True)
        st.caption(
            "`outlet` е каноничното име на медията — то е общо за трите платформи "
            "и позволява кросплатформено сравнение на една и съща медия."
        )
    except Exception as exc:
        st.warning(f"Регистърът не може да се прочете: {exc}")

with st.expander("Какви ефекти са вградени в демо данните"):
    st.markdown(
        "Демо данните се генерират с **известни** истински ефекти. Ако някой "
        "експеримент не ги открие, проблемът е в процедурата, не в данните."
    )
    st.dataframe(ground_truth_frame(), use_container_width=True, hide_index=True)

if config.sampling.enabled:
    st.info(
        f"Работи се върху извадка: {config.sampling.describe()}. "
        "За окончателните числа сложи `sampling.enabled: false` в `config.yaml`.",
        icon="🔬",
    )

st.divider()

# --------------------------------------------------------------------------
#  Датасети поотделно
# --------------------------------------------------------------------------
st.subheader("Датасети")

for dataset in config.datasets:
    status = "✅" if dataset.exists() else "⬜"
    with st.expander(f"{status}  `{dataset.name}` · {dataset.platform} · `{dataset.path}`"):
        if not dataset.exists():
            st.warning(f"Файлът не е намерен: `{dataset.full_path}`")
            st.markdown(
                "Постави файла на този път или промени `path` в `config.yaml`."
            )
            continue

        try:
            raw = read_raw(dataset)
        except Exception as exc:
            st.error(f"Файлът не може да се прочете: {exc}")
            continue

        st.caption(
            f"{len(raw):,} реда · {len(raw.columns)} колони във файла".replace(",", " ")
        )

        # Съответствие: какво е зададено, какво липсва, какво е неизползвано.
        mapping_rows = []
        for canonical in CANONICAL_COLUMNS:
            source = dataset.mapping.get(canonical)
            if source is None:
                state = "не е зададено"
            elif source in raw.columns:
                state = "✅ намерено"
            else:
                state = "❌ липсва във файла"
            mapping_rows.append(
                {"поле от схемата": canonical, "колона във файла": source or "—", "състояние": state}
            )
        st.dataframe(
            pd.DataFrame(mapping_rows), use_container_width=True, hide_index=True, height=280
        )

        unused = [c for c in raw.columns if c not in set(dataset.mapping.values())]
        if unused:
            st.caption("Неизползвани колони: " + ", ".join(f"`{c}`" for c in unused[:25]))

        try:
            canonical_frame = to_canonical(raw, dataset)
        except Exception as exc:
            st.error(f"Привеждането към схемата се провали: {exc}")
            continue

        report = validate(canonical_frame, dataset.name)
        left, right = st.columns([1, 2])
        with left:
            st.dataframe(report.to_frame(), use_container_width=True, hide_index=True)
        with right:
            if report.ok:
                st.success("Няма установени проблеми.")
            else:
                for problem in report.problems:
                    st.warning(problem)

        st.markdown("**Първи редове след привеждането**")
        st.dataframe(canonical_frame.head(8), use_container_width=True)

st.divider()

# --------------------------------------------------------------------------
#  Обединена таблица
# --------------------------------------------------------------------------
st.subheader("Обединена аналитична таблица")

data = get_data()
if data is None:
    st.warning("Все още няма данни за обединяване.")
else:
    left, right = st.columns([1, 2])
    with left:
        st.dataframe(data.describe(), use_container_width=True, hide_index=True)
    with right:
        by_platform = (
            data.frame.groupby(["platform", "dataset"])
            .agg(
                наблюдения=("item_id", "count"),
                източници=("outlet_name", "nunique"),
                с_заглавие=("title", lambda s: int(s.notna().sum())),
                с_изображение=("image_path", lambda s: int((s.fillna("") != "").sum())),
            )
            .reset_index()
        )
        st.dataframe(by_platform, use_container_width=True, hide_index=True)

    for note in data.notes:
        st.info(note, icon="ℹ️")

    with st.expander("Преглед на признаците"):
        st.dataframe(data.features.describe().T.round(3), use_container_width=True)
