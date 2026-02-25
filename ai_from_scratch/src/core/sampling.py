from __future__ import annotations

import random
from typing import Optional


def apply_temperature(probs: list[float], temperature: float) -> list[float]:
    t = max(1e-6, float(temperature))
    adjusted = [p ** (1.0 / t) for p in probs]
    s = sum(adjusted)
    if s <= 0:
        n = len(probs)
        return [1.0 / n for _ in range(n)]
    return [p / s for p in adjusted]


def apply_top_k(probs: list[float], top_k: Optional[int]) -> list[float]:
    if top_k is None:
        return probs
    k = max(1, int(top_k))
    idx = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:k]
    masked = [0.0] * len(probs)
    for i in idx:
        masked[i] = probs[i]
    s = sum(masked)
    if s <= 0:
        n = len(probs)
        return [1.0 / n for _ in range(n)]
    return [p / s for p in masked]


def sample_categorical(probs: list[float], rng: random.Random) -> int:
    r = rng.random()
    c = 0.0
    for i, p in enumerate(probs):
        c += p
        if r <= c:
            return i
    return len(probs) - 1
