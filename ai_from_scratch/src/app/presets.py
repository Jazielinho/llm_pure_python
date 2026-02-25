from __future__ import annotations

from dataclasses import dataclass

from ..core.types import GenerateConfig, TrainConfig


@dataclass(frozen=True)
class Preset:
    key: str
    title: str
    train: TrainConfig
    gen: GenerateConfig
    n_min: int
    n_max: int


def get_presets() -> list[Preset]:
    """Presets seguros para la UI (evita combinaciones que rompan experiencia)."""
    return [
        Preset(
            key="beginner",
            title="Principiante",
            train=TrainConfig(seed=1337, max_steps=50, lr=0.1),
            gen=GenerateConfig(num_samples=20, max_new_tokens=14, temperature=0.9, top_k=10),
            n_min=1,
            n_max=5,
        ),
        Preset(
            key="fast",
            title="Rápido (demo)",
            train=TrainConfig(seed=1337, max_steps=20, lr=0.1),
            gen=GenerateConfig(num_samples=20, max_new_tokens=12, temperature=1.0, top_k=5),
            n_min=1,
            n_max=4,
        ),
        Preset(
            key="advanced",
            title="Avanzado (safe)",
            train=TrainConfig(seed=1337, max_steps=100, lr=0.1),
            gen=GenerateConfig(num_samples=30, max_new_tokens=18, temperature=1.1, top_k=20),
            n_min=2,
            n_max=6,
        ),
    ]
