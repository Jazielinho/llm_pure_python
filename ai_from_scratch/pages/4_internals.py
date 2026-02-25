from __future__ import annotations

import streamlit as st

from src.app.registry import get_model_registry
from src.app.state import get_state
from src.app.ui import plot_heatmap


def page_internals() -> None:
    st.title("Por dentro")
    st.caption("Visualizaciones para entender qué está haciendo el modelo.")

    state = get_state()
    registry = get_model_registry()
    spec = {m.key: m for m in registry}[state.model_key]
    model = spec.factory()

    internals = model.internals()

    st.subheader("Internals (raw)")
    st.write(internals)

    if "heatmap" in internals:
        hm = internals["heatmap"]
        matrix = hm.get("matrix", [])
        xlabels = hm.get("xlabels", [])
        ylabels = hm.get("ylabels", [])
        title = hm.get("title", "Heatmap")

        if matrix and xlabels and ylabels:
            fig = plot_heatmap(matrix, xlabels, ylabels, title)
            st.pyplot(fig, clear_figure=True)
