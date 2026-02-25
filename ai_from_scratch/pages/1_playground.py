from __future__ import annotations

import time

import streamlit as st

from src.app.presets import get_presets
from src.app.registry import get_model_registry
from src.app.state import get_state
from src.app.ui import plot_history
from src.core.callbacks import ProgressUpdate
from src.core.dataset import load_names_dataset
from src.core.types import GenerateConfig, TrainConfig


def page_playground() -> None:
    st.title("AI From Scratch — Names")
    st.caption("Cap 1: n-gram (general) + smoothing + sampling. Python puro + visualizaciones claras.")

    state = get_state()
    dataset = load_names_dataset("data/names.txt", seed=1337, val_ratio=0.1)

    presets = get_presets()
    preset_by_key = {p.key: p for p in presets}

    registry = get_model_registry()
    spec_by_key = {m.key: m for m in registry}

    with st.sidebar:
        st.header("Controles")

        model_keys = [m.key for m in registry]
        default_model = state.model_key if state.model_key in model_keys else model_keys[0]
        model_key = st.selectbox(
            "Enfoque",
            options=model_keys,
            format_func=lambda k: spec_by_key[k].title,
            index=model_keys.index(default_model),
        )
        state.model_key = model_key

        preset_keys = [p.key for p in presets]
        default_preset = state.preset_key if state.preset_key in preset_keys else preset_keys[0]
        preset_key = st.selectbox(
            "Preset",
            options=preset_keys,
            format_func=lambda k: preset_by_key[k].title,
            index=preset_keys.index(default_preset),
        )
        state.preset_key = preset_key
        preset = preset_by_key[preset_key]

        st.divider()
        st.subheader("Parámetros (seguros)")

        n_value = st.slider("n (contexto)", preset.n_min, preset.n_max, value=max(preset.n_min, 3), step=1)
        smoothing = st.checkbox("Smoothing (add-k)", value=True)
        add_k = st.select_slider("k (smoothing)", options=[0.0, 0.1, 0.5, 1.0], value=0.5)

        st.divider()
        st.subheader("Sampling")
        temperature = st.slider("Temperatura", 0.1, 2.0, preset.gen.temperature, 0.05)
        top_k = st.selectbox("Top-k", [None, 3, 5, 10, 20, 40], index=3)
        max_new_tokens = st.slider("Longitud", 5, 30, preset.gen.max_new_tokens, 1)
        num_samples = st.slider("Muestras", 5, 60, preset.gen.num_samples, 5)

    left, right = st.columns([1.2, 1.0], gap="large")

    with left:
        st.subheader("Entrenamiento")
        train_btn = st.button("▶️ Entrenar", use_container_width=True)

        progress_bar = st.progress(0, text="Progreso")
        log_area = st.empty()
        chart_area = st.empty()

    with right:
        st.subheader("Nombres generados")
        gen_btn = st.button("✨ Generar", use_container_width=True)
        samples_area = st.empty()

    model = spec_by_key[state.model_key].factory()

    train_cfg = TrainConfig(seed=preset.train.seed, lr=preset.train.lr, max_steps=preset.train.max_steps)
    gen_cfg = GenerateConfig(
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )

    def on_progress(update: ProgressUpdate) -> None:
        progress_bar.progress(
            update.percent,
            text=f"Paso {update.metrics.step} — loss={update.metrics.loss:.4f} | ppl={update.metrics.ppl:.2f}",
        )
        if update.note:
            log_area.info(update.note)
        if update.sample:
            samples_area.write(update.sample)

    if state.pending_chapter:
        st.info(f"Preset aplicado desde Teoría: {state.pending_chapter}")
        state.pending_chapter = None

    if train_btn:
        try:
            state.last_error = None
            t0 = time.time()

            if hasattr(model, "set_hparams"):
                model.set_hparams(n=n_value, smoothing=smoothing, add_k=add_k)

            fit = model.fit(train_text=dataset.train, cfg=train_cfg, on_progress=on_progress)
            state.last_fit = fit
            dt = time.time() - t0
            log_area.success(f"Entrenamiento completado en {dt:.2f}s")

            fig = plot_history(fit.history_loss, fit.history_ppl)
            chart_area.pyplot(fig, clear_figure=True)

        except Exception as e:
            state.last_error = str(e)
            log_area.error(state.last_error)

    if gen_btn:
        try:
            if hasattr(model, "set_hparams"):
                model.set_hparams(n=n_value, smoothing=smoothing, add_k=add_k)

            samples = model.generate(prompt="", cfg=gen_cfg)
            state.last_samples = samples
            samples_area.write(samples)
        except Exception as e:
            samples_area.error(str(e))

    with st.expander("Ajustes avanzados / Por dentro"):
        internals = model.internals()
        st.write(internals)
