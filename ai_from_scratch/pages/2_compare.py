from __future__ import annotations

import streamlit as st

from src.app.state import get_state


def page_compare() -> None:
    st.title("Comparar")
    st.caption("Leaderboards reproducibles (misma métrica, mismo dataset, mismas reglas).")

    state = get_state()

    rows = []
    if state.last_fit:
        rows.append(
            {
                "Modelo": state.model_key,
                "Loss final": state.last_fit.history_loss[-1] if state.last_fit.history_loss else None,
                "PPL final": state.last_fit.history_ppl[-1] if state.last_fit.history_ppl else None,
                "Puntos": len(state.last_fit.history_loss),
                "Notas": "Última ejecución en sesión",
            }
        )

    st.dataframe(
        rows if rows else [{"Info": "Aún no hay resultados. Ve a **Jugar** y entrena un modelo."}],
        use_container_width=True,
    )

    st.divider()
    st.button("🏁 Run benchmark (safe presets)", use_container_width=True, disabled=True)
    st.caption("V2: guardaremos resultados en JSON local y ejecutaremos presets fijos.")
