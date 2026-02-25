from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.app.state import get_state

CHAPTERS = [
    ("00_intro", "00 — ¿Qué es un modelo de lenguaje?"),
    ("01_ngram", "01 — n-gram (general) + smoothing + sampling"),
    ("02_embeddings_mlp", "02 — Embeddings + MLP LM"),
    ("03_rnn", "03 — RNN (incluye LSTM/GRU)"),
    ("04_attention", "04 — Atención"),
    ("05_transformer_mini", "05 — Mini Transformer"),
    ("06_gpt_mini", "06 — GPT mini"),
]


def _read_markdown(chapter_id: str) -> str:
    path = Path("docs") / "chapters" / f"{chapter_id}.md"
    if not path.exists():
        return f"⚠️ Falta el archivo: `{path}`"
    return path.read_text(encoding="utf-8")


def page_theory() -> None:
    st.title("Teoría")
    st.caption("Capítulos por saltos conceptuales: menos fragmentación, más progreso.")

    state = get_state()

    left, right = st.columns([0.9, 1.6], gap="large")

    with left:
        st.subheader("Capítulos")
        chapter_id = st.radio(
            "Elige un capítulo",
            options=[c[0] for c in CHAPTERS],
            format_func=lambda cid: dict(CHAPTERS)[cid],
            index=1,
        )

        st.divider()
        st.subheader("Acciones")
        if st.button("🎛️ Abrir en Playground (preset)", use_container_width=True):
            state.pending_chapter = chapter_id
            st.success("Preset preparado. Ve a **Jugar** para aplicarlo.")

        st.info(
            "Idea: cada capítulo termina con un experimento. "
            "Aquí preparamos el preset y lo ejecutas en la pestaña **Jugar**."
        )

    with right:
        md = _read_markdown(chapter_id)
        st.markdown(md)
