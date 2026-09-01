"""Страница „Експерименти“ — изпълнение на един експеримент с избрани параметри."""

from __future__ import annotations

import streamlit as st

from _bootstrap import page, require_data, show_notes

from attentionlab.experiments import Param, all_experiments
from attentionlab.export import export_result

config = page("Експерименти", "🧪")

st.title("Експерименти")

data = require_data()
if data is None:
    st.stop()

experiments = all_experiments(config)
labels = [f"{exp.id} — {exp.title}" for exp in experiments]

selection = st.selectbox("Експеримент", labels, index=0)
experiment = experiments[labels.index(selection)]

st.markdown(f"### {experiment.id} — {experiment.title}")
st.markdown(f"**Изследователски въпрос.** {experiment.question}")

meta_left, meta_right = st.columns(2)
meta_left.caption(f"Модалности: {', '.join(experiment.modalities)}")
meta_right.caption(f"Конструкт: {experiment.construct}")

if experiment.requires:
    st.caption("Изисква: " + ", ".join(f"`{r}`" for r in experiment.requires))

st.caption(f"Обхват по платформи: **{experiment.platform_scope}**")
if experiment.platform_scope == "обединен":
    st.warning(
        "Резултатът е **едно число за целия корпус**. Facebook и YouTube дават "
        "противоположни коефициенти при валентността и при негативността, тъй че "
        "обединената стойност е претеглена средна от два ефекта и не описва нито "
        "едната платформа. Отчетът и `run_experiments.py` пускат и разбивка; тук "
        "изборът е твой — задай параметъра `platform`, ако цитираш число.",
        icon="⚖️",
    )

st.divider()

# --------------------------------------------------------------------------
#  Параметри
# --------------------------------------------------------------------------
st.subheader("Параметри")


def render(param: Param):
    key = f"{experiment.id}:{param.name}"
    match param.kind:
        case "int":
            return st.number_input(
                param.label,
                min_value=int(param.minimum) if param.minimum is not None else None,
                max_value=int(param.maximum) if param.maximum is not None else None,
                value=int(param.default),
                step=int(param.step or 1),
                help=param.help or None,
                key=key,
            )
        case "float":
            return st.slider(
                param.label,
                min_value=float(param.minimum if param.minimum is not None else 0.0),
                max_value=float(param.maximum if param.maximum is not None else 1.0),
                value=float(param.default),
                step=float(param.step or 0.05),
                help=param.help or None,
                key=key,
            )
        case "bool":
            return st.checkbox(param.label, value=bool(param.default), help=param.help or None, key=key)
        case "select":
            options = list(param.options)
            index = options.index(param.default) if param.default in options else 0
            return st.selectbox(param.label, options, index=index, help=param.help or None, key=key)
        case "multiselect":
            return st.multiselect(
                param.label, list(param.options), default=list(param.default), help=param.help or None, key=key
            )
        case _:
            return st.text_input(param.label, value=str(param.default), help=param.help or None, key=key)


values: dict = {}
if experiment.params:
    columns = st.columns(min(3, len(experiment.params)))
    for i, param in enumerate(experiment.params):
        with columns[i % len(columns)]:
            values[param.name] = render(param)
else:
    st.caption("Този експеримент няма настройваеми параметри.")

run_column, export_column = st.columns([1, 3])
run_clicked = run_column.button("Изпълни", type="primary", use_container_width=True)
auto_export = export_column.checkbox(
    "Изнеси резултатите на диска", value=True,
    help="Записва CSV, LaTeX, фигури и manifest.json в `outputs/`.",
)

# --------------------------------------------------------------------------
#  Изпълнение
# --------------------------------------------------------------------------
if run_clicked:
    with st.spinner(f"Изпълнение на {experiment.id}…"):
        try:
            result = experiment.run(data, **values)
        except Exception as exc:
            st.error(f"Експериментът се провали: {exc}")
            st.exception(exc)
            result = None

    if result is not None:
        st.session_state.setdefault("results", {})[experiment.id] = result
        if auto_export and (result.tables or result.figures):
            folder = export_result(result, config)
            st.caption(f"Резултатите са записани в `{folder}`.")

result = st.session_state.get("results", {}).get(experiment.id)

if result is None:
    st.info("Натисни **Изпълни**, за да видиш резултати.")
    st.stop()

st.divider()
st.subheader("Резултат")

if result.summary:
    st.success(result.summary)

show_notes(result.notes)

if result.metrics:
    metric_columns = st.columns(min(4, len(result.metrics)))
    for i, (name, value) in enumerate(result.metrics.items()):
        formatted = f"{value:.4f}" if isinstance(value, float) else str(value)
        metric_columns[i % len(metric_columns)].metric(name, formatted)

if result.figures:
    st.markdown("#### Фигури")
    figure_names = list(result.figures)
    tabs = st.tabs(figure_names)
    for tab, name in zip(tabs, figure_names):
        with tab:
            st.plotly_chart(result.figures[name], use_container_width=True)

if result.tables:
    st.markdown("#### Таблици")
    for name, table in result.tables.items():
        st.markdown(f"**{name}**")
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.download_button(
            "Изтегли CSV",
            table.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{result.experiment_id}_{name}.csv",
            mime="text/csv",
            key=f"download:{result.experiment_id}:{name}",
        )
