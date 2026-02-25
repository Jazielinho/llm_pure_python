from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..algorithms.base import FitResult


@dataclass
class AppState:
    model_key: str = "ngram"
    preset_key: str = "beginner"

    # “Deep link” desde Teoría a Playground:
    pending_chapter: Optional[str] = None

    last_fit: Optional[FitResult] = None
    last_samples: Optional[list[str]] = None
    last_error: Optional[str] = None


def get_state() -> AppState:
    import streamlit as st

    if "app_state" not in st.session_state:
        st.session_state.app_state = AppState()
    return st.session_state.app_state
