from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional

from ..core.callbacks import ProgressCallback
from ..core.types import GenerateConfig, TrainConfig


@dataclass(frozen=True)
class FitResult:
    """Resultado de entrenamiento para visualización y comparación."""

    history_loss: list[float]
    history_ppl: list[float]
    seconds: float


class LanguageModel(ABC):
    """Contrato mínimo para cualquier modelo del proyecto.

    Streamlit solo depende de esta interfaz.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Nombre corto del modelo (UI/leaderboard)."""

    @abstractmethod
    def fit(
        self,
        *,
        train_text: list[str],
        cfg: TrainConfig,
        on_progress: Optional[ProgressCallback] = None,
    ) -> FitResult:
        """Entrena/ajusta el modelo.

        Requisitos:
        - Determinista con cfg.seed.
        - Respeta límites “seguros” (cfg.max_steps / early exit si procede).
        - Llama on_progress periódicamente.
        """

    @abstractmethod
    def generate(self, *, prompt: str, cfg: GenerateConfig) -> list[str]:
        """Genera una lista de strings."""

    @abstractmethod
    def internals(self) -> Dict[str, object]:
        """Devuelve artefactos serializables para visualizaciones internas."""
