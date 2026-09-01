"""Страница „Признаци“ — какво измерва всеки конструкт и как е разпределен."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from _bootstrap import page, require_data

from attentionlab import viz
from attentionlab.annotation import ANNOTATION_COLUMNS, agreement_with_lexicon, annotate
from attentionlab.pipeline import FEATURE_GROUPS, MODALITY_GROUPS

config = page("Признаци", "🔬")

st.title("Признаци")
st.markdown(
    "Признаците са групирани по **конструкт**, не по удобство на изчислението — "
    "аблацията в E2 работи именно върху тези групи."
)

data = require_data()
if data is None:
    st.stop()

# --------------------------------------------------------------------------
#  Преглед по групи
# --------------------------------------------------------------------------
st.subheader("Групи признаци")

overview = pd.DataFrame(
    [
        {
            "група": name,
            "признаци": len([c for c in columns if c in data.feature_columns]),
            "покритие": f"{data.frame[[c for c in columns if c in data.feature_columns]].notna().mean().mean():.1%}"
            if any(c in data.feature_columns for c in columns)
            else "—",
        }
        for name, columns in FEATURE_GROUPS.items()
    ]
)
st.dataframe(overview, use_container_width=True, hide_index=True)

modality = st.selectbox("Модалност", list(MODALITY_GROUPS), index=0)
columns = data.modality_columns(modality)

if not columns:
    st.warning(f"Няма налични признаци за модалност „{modality}“.")
else:
    st.markdown(f"**{len(columns)} признака** в тази модалност.")
    describe = data.frame[columns].describe().T.round(4)
    describe.index.name = "признак"
    st.dataframe(describe.reset_index(), use_container_width=True, hide_index=True)

    chosen = st.selectbox("Разпределение на признак", columns)

    # Същата цел, която ползват експериментите: изчистената от възрастта, а не
    # само z-стойността в медията. Резервният вариант е за корпус без `age_days`.
    target = next(
        (
            name
            for name in ("y_age_adjusted", "y_relative")
            if name in data.frame.columns and data.frame[name].notna().any()
        ),
        None,
    )

    # Изборът на платформа не е удобство. Един и същи признак сменя знака си
    # между Facebook и YouTube (валентност, негативност), тъй че обединената
    # крива е претеглена средна от два противоположни ефекта и не описва нито
    # едната платформа.
    платформи = ["всички"]
    if "platform" in data.frame.columns:
        колона = data.frame["platform"]
        ако_има = data.frame[target].notna() if target else data.frame[chosen].notna()
        платформи += sorted(колона[ако_има].dropna().unique())
    избрана = (
        st.radio("Платформа", платформи, horizontal=True, key=f"платформа:{chosen}")
        if len(платформи) > 2
        else "всички"
    )
    подтаблица = (
        data.frame if избрана == "всички" else data.frame[data.frame["platform"] == избрана]
    )

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            viz.distribution(подтаблица[chosen], title=f"Разпределение · {chosen}"),
            use_container_width=True,
        )
    with right:
        if target is None:
            st.info(
                "Няма метрики за ангажираност в заредения корпус — само "
                "разпределението на признака е налично.",
                icon="ℹ️",
            )
        else:
            st.plotly_chart(
                viz.binned_means(
                    подтаблица, chosen, target, bins=10,
                    title=f"Внимание по квантили на {chosen} · `{target}`",
                ),
                use_container_width=True,
            )
            if избрана == "всички" and len(платформи) > 2:
                st.caption(
                    "Кривата обединява платформите. Преди да се цитира число от "
                    "нея, виж я и по платформи: при част от признаците наклонът "
                    "сменя знака си между Facebook и YouTube."
                )

with st.expander("Лексикони (за методологичното приложение)"):
    from attentionlab.features.lexicons import lexicon_table

    st.markdown(
        "Съвпадението е по **основа**, не по цяла словоформа — заради българската "
        "морфология. Основата `криз` покрива „кризата“, „кризи“, „кризисен“."
    )
    lexicons = lexicon_table("bg")
    st.dataframe(lexicons, use_container_width=True, hide_index=True)
    st.download_button(
        "Изтегли лексиконите (CSV)",
        lexicons.to_csv(index=False).encode("utf-8-sig"),
        file_name="лексикони_bg.csv",
        mime="text/csv",
    )

st.divider()

# --------------------------------------------------------------------------
#  Анотация с Claude
# --------------------------------------------------------------------------
st.subheader("Семантична анотация с Claude")

st.markdown(
    "Лексиконните признаци не улавят рамкиране и тип на информационната празнина. "
    "Тук Claude кодира извадка по фиксирана кодова книга, а резултатът се сравнява "
    "с лексиконните мерки — това е валидационната таблица за конструктната валидност."
)

if not config.annotation.enabled:
    st.info("Анотацията е изключена. Включи `annotation.enabled: true` в `config.yaml`.", icon="⚙️")
elif not config.annotation.api_key:
    st.warning("Липсва `ANTHROPIC_API_KEY` в `.env` — без него ще се ползват само кеширани кодове.")

sample_size = st.slider(
    "Размер на извадката за анотация",
    min_value=50,
    max_value=min(config.annotation.max_items, max(50, len(data.frame))),
    value=min(300, len(data.frame)),
    step=50,
)

if st.button("Анотирай извадка"):
    sample = data.frame.sample(sample_size, random_state=config.project.random_seed)
    status = st.status("Анотиране…", expanded=True)

    def report(message: str) -> None:
        status.write(message)

    try:
        annotations, run = annotate(sample, config, progress=report)
    except Exception as exc:
        status.update(label="Анотацията се провали", state="error")
        st.error(str(exc))
    else:
        status.update(label="Готово", state="complete")
        st.session_state["annotations"] = (sample, annotations)

        summary = pd.DataFrame(
            [
                {"показател": "заявени", "стойност": run.requested},
                {"показател": "от кеша", "стойност": run.from_cache},
                {"показател": "нови", "стойност": run.annotated},
                {"показател": "неуспешни", "стойност": run.failed},
                {"показател": "модел", "стойност": run.model},
                {"показател": "партида", "стойност": run.batch_id or "—"},
            ]
        )
        st.dataframe(summary, use_container_width=True, hide_index=True)
        if run.cost_note:
            st.caption(run.cost_note)

if "annotations" in st.session_state:
    sample, annotations = st.session_state["annotations"]
    coded = annotations.dropna(how="all")

    if coded.empty:
        st.info("Все още няма кодирани редове.")
    else:
        st.markdown(f"**{len(coded)} кодирани заглавия.**")

        numeric = [c for c in ANNOTATION_COLUMNS if c != "a_frame"]
        st.dataframe(
            annotations[numeric].describe().T.round(3).reset_index(names="код"),
            use_container_width=True,
            hide_index=True,
        )

        if "a_frame" in annotations:
            frames = annotations["a_frame"].value_counts().rename("брой").reset_index()
            frames.columns = ["рамка", "брой"]
            st.plotly_chart(
                viz.bar(frames, "рамка", "брой", title="Разпределение на рамките"),
                use_container_width=True,
            )

        agreement = agreement_with_lexicon(annotations, sample)
        if not agreement.empty:
            st.markdown("**Съгласуваност между Claude и лексиконните признаци**")
            st.dataframe(agreement, use_container_width=True, hide_index=True)
            weak = agreement[agreement["Spearman ρ"].abs() < 0.2]
            if not weak.empty:
                st.warning(
                    "Ниска съгласуваност при: "
                    + ", ".join(weak["конструкт"])
                    + ". Лексиконът вероятно не покрива достатъчно езика на корпуса."
                )
