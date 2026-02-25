from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..algorithms.base import LanguageModel
from ..algorithms.ngram.ngram import NGramModel
from ..algorithms.ngram.ngram_reference import ReferenceNGramModel

ModelFactory = Callable[[], LanguageModel]


@dataclass(frozen=True)
class ModelSpec:
    key: str
    title: str
    factory: ModelFactory


def get_model_registry() -> list[ModelSpec]:
    """Modelos disponibles. V1: n-gram (referencia funcional)."""
    return [
        ModelSpec(key="ngram", title="n-gram (Tu implementación)", factory=lambda: NGramModel()),
        ModelSpec(key="ngram_ref", title="n-gram (Referencia)", factory=lambda: ReferenceNGramModel()),
    ]
