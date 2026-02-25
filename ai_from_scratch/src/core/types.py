from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class TrainConfig:
    """Configuración de entrenamiento.

    Nota: En n-grams el “entrenamiento” es conteo/normalización, pero mantenemos
    este contrato porque luego MLP/RNN/Transformer lo necesitarán.
    """

    seed: int = 1337
    max_steps: int = 200  # límite duro para UI (aunque n-gram no lo use mucho)
    lr: float = 0.1  # placeholder para futuros modelos


@dataclass(frozen=True)
class GenerateConfig:
    """Configuración de generación (sampling)."""

    num_samples: int = 20
    max_new_tokens: int = 16
    temperature: float = 1.0
    top_k: Optional[int] = None


@dataclass(frozen=True)
class TrainMetrics:
    """Métricas mínimas para graficar y comparar."""

    step: int
    loss: float
    ppl: float
