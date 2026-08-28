"""Страница „Отчет“ — пускане на всички експерименти и изнасяне за текста."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from _bootstrap import page, require_data

from attentionlab.experiments import all_experiments
from attentionlab.export import export_result, summary_report, to_latex

config = page("Отчет", "📄")

st.title("Отчет")
st.markdown(
    "Пуска всички експерименти с настройките по подразбиране и подготвя материала "
    "за текста: CSV, LaTeX таблици, фигури и обобщение в Markdown."
)

data = require_data()
if data is None:
    st.stop()

experiments = all_experiments(config)

st.info(
    "A2, B2, C1, S4, S5 и S7 кодират текст или изображения — първото им пускане "
    "отнема минути (после резултатът се кешира и е моментален). E1–E5 изискват "
    "метрики и затова работят върху YouTube; върху платформа без метрики се "
    "отказват с обяснение.",
    icon="⏱",
)

selected = st.multiselect(
    "Кои експерименти да се изпълнят",
    [f"{e.id} — {e.title}" for e in experiments],
    default=[f"{e.id} — {e.title}" for e in experiments],
)

if st.button("Изпълни избраните", type="primary"):
    chosen = [e for e in experiments if f"{e.id} — {e.title}" in selected]
    results = []
    progress = st.progress(0.0, text="Подготовка…")

    for i, experiment in enumerate(chosen):
        progress.progress(i / max(len(chosen), 1), text=f"{experiment.id} — {experiment.title}")
        try:
            result = experiment.run(data)
        except Exception as exc:
            st.warning(f"{experiment.id} се провали: {exc}")
            continue
        results.append(result)
        if result.tables or result.figures:
            export_result(result, config)

    progress.progress(1.0, text="Готово")
    st.session_state["report_results"] = results

    if results:
        path = summary_report(results, config)
        st.success(f"Обобщението е записано в `{path}`.")

results = st.session_state.get("report_results", [])

if not results:
    st.info("Още няма изпълнени експерименти в този отчет.")
    st.stop()

st.divider()
st.subheader("Обобщение")

overview = pd.DataFrame(
    [
        {
            "№": r.experiment_id,
            "експеримент": r.title,
            "обобщение": r.summary,
            "таблици": len(r.tables),
            "фигури": len(r.figures),
            "бележки": len(r.notes),
        }
        for r in results
    ]
)
st.dataframe(overview, use_container_width=True, hide_index=True)

st.divider()
st.subheader("Ключови числа")

metrics_rows = []
for result in results:
    for name, value in result.metrics.items():
        metrics_rows.append(
            {
                "експеримент": result.experiment_id,
                "метрика": name,
                "стойност": round(value, 4) if isinstance(value, float) else value,
            }
        )

if metrics_rows:
    metrics_frame = pd.DataFrame(metrics_rows)
    st.dataframe(metrics_frame, use_container_width=True, hide_index=True)
    st.download_button(
        "Изтегли всички метрики (CSV)",
        metrics_frame.to_csv(index=False).encode("utf-8-sig"),
        file_name="метрики.csv",
        mime="text/csv",
    )

st.divider()
st.subheader("LaTeX таблици")

table_options: dict[str, tuple[str, pd.DataFrame]] = {}
for result in results:
    for name, table in result.tables.items():
        table_options[f"{result.experiment_id} · {name}"] = (result.experiment_id, table)

if table_options:
    chosen_label = st.selectbox("Таблица", list(table_options))
    experiment_id, table = table_options[chosen_label]
    latex = to_latex(table, caption=chosen_label, label=f"tab:{experiment_id}")
    st.code(latex, language="latex")
    st.download_button(
        "Изтегли .tex",
        latex.encode("utf-8"),
        file_name=f"{experiment_id}.tex",
        mime="text/x-tex",
    )

st.divider()
st.subheader("Бележки и ограничения")

for result in results:
    if result.notes:
        st.markdown(f"**{result.experiment_id} — {result.title}**")
        for note in result.notes:
            st.markdown(f"- {note}")

st.caption(
    "Всички установени връзки са корелационни. Наблюдателният дизайн не позволява "
    "причинни твърдения — това ограничение трябва да присъства и в текста."
)
