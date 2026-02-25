from __future__ import annotations

import importlib

import streamlit as st

st.set_page_config(
    page_title="AI From Scratch (Names)",
    page_icon="🧠",
    layout="wide",
)

page_playground = importlib.import_module("pages.1_playground").page_playground
page_compare = importlib.import_module("pages.2_compare").page_compare
page_theory = importlib.import_module("pages.3_theory").page_theory
page_internals = importlib.import_module("pages.4_internals").page_internals

pg = st.navigation(
    [
        st.Page(page_playground, title="Jugar", icon="🎛️", default=True),
        st.Page(page_compare, title="Comparar", icon="📊"),
        st.Page(page_theory, title="Teoría", icon="📚"),
        st.Page(page_internals, title="Por dentro", icon="🔬"),
    ]
)
pg.run()
