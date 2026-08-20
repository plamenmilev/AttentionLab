"""Общи помощни функции за страниците на приложението.

Streamlit пуска всеки файл като самостоятелен скрипт, затова коренът на проекта
се добавя към `sys.path` тук, а не във всяка страница поотделно.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from attentionlab.config import Config, get_config  # noqa: E402
from attentionlab.pipeline import AnalysisData, build_analysis_frame  # noqa: E402


def page(title: str, icon: str = "📊") -> Config:
    """Единна начална настройка на страница; връща конфигурацията."""
    st.set_page_config(page_title=f"{title} · AttentionLab", page_icon=icon, layout="wide")
    config = get_config()
    _sidebar(config)
    return config


def _sidebar(config: Config) -> None:
    with st.sidebar:
        st.markdown("### AttentionLab")
        st.caption(config.project.name)
        st.divider()

        available = sum(1 for d in config.datasets if d.exists())
        st.metric("Налични датасета", f"{available} / {len(config.datasets)}")

        data = st.session_state.get("analysis_data")
        if data is not None:
            st.metric("Наблюдения", f"{len(data.frame):,}".replace(",", " "))
            st.metric("Признаци", len(data.feature_columns))

        st.divider()
        st.caption(
            f"Ембединги: `{config.embeddings.provider}`  \n"
            f"Разделяне: `{config.stats.split}`  \n"
            f"Корекция: `{config.stats.multiple_testing}`"
        )


@st.cache_data(show_spinner="Извличане на признаци…")
def _cached_frame(_config_signature: str, use_cache: bool) -> AnalysisData:
    return build_analysis_frame(use_cache=use_cache)


def get_data(*, force: bool = False) -> AnalysisData | None:
    """Аналитичната таблица, споделена между страниците."""
    if force:
        st.cache_data.clear()
        st.session_state.pop("analysis_data", None)

    if "analysis_data" not in st.session_state:
        config = get_config()
        signature = f"{len(config.datasets)}:{config.embeddings.provider}"
        try:
            data = _cached_frame(signature, not force)
        except Exception as exc:  # показваме грешката, вместо да чупим страницата
            st.error(f"Грешка при подготовката на данните: {exc}")
            return None
        if data.frame.empty:
            return None
        st.session_state["analysis_data"] = data

    return st.session_state.get("analysis_data")


def require_data() -> AnalysisData | None:
    """Взима данните или показва указание какво да се направи."""
    data = get_data()
    if data is None:
        st.warning(
            "Няма заредени данни. Отвори страница **Данни**, за да посочиш файловете "
            "или да генерираш демонстрационен набор."
        )
        if st.button("Към страница „Данни“"):
            st.switch_page("pages/1_Данни.py")
    return data


def show_notes(notes: list[str]) -> None:
    for note in notes:
        st.info(note, icon="ℹ️")
