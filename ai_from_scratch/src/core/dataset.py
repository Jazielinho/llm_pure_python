from __future__ import annotations

from dataclasses import dataclass
from typing import List

import random
import streamlit as st


@dataclass(frozen=True)
class NamesDataset:
    train: List[str]
    val: List[str]


@st.cache_data
def load_names_dataset(path: str, seed: int = 1337, val_ratio: float = 0.1) -> NamesDataset:
    """Carga names.txt (1 nombre por línea) y hace split reproducible."""
    with open(path, "r", encoding="utf-8") as f:
        names = [ln.strip() for ln in f.readlines() if ln.strip()]

    rng = random.Random(seed)
    rng.shuffle(names)

    n_val = max(1, int(len(names) * val_ratio))
    val = names[:n_val]
    train = names[n_val:]
    return NamesDataset(train=train, val=val)
