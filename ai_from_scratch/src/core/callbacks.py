from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

from .types import TrainMetrics


@dataclass(frozen=True)
class ProgressUpdate:
    """Evento de progreso emitido por el entrenamiento.

    percent: 0..100
    metrics: loss/ppl actuales
    sample: muestras opcionales (p.ej., nombres generados durante training)
    note: texto corto para logs
    """

    percent: int
    metrics: TrainMetrics
    sample: Optional[list[str]] = None
    note: Optional[str] = None


class ProgressCallback(Protocol):
    """Callback para actualizar UI desde entrenamiento."""

    def __call__(self, update: ProgressUpdate) -> None:
        ...
