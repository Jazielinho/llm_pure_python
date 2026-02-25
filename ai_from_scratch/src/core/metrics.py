from __future__ import annotations

import math


def nll_to_ppl(avg_nll: float) -> float:
    if avg_nll <= 0:
        return 1.0
    return math.exp(min(20.0, avg_nll))
