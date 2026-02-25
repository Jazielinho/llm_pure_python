from __future__ import annotations

import math
import random
import time
from typing import Dict, Optional, Tuple

from ..base import FitResult, LanguageModel
from ...core.callbacks import ProgressCallback, ProgressUpdate
from ...core.metrics import nll_to_ppl
from ...core.sampling import apply_temperature, apply_top_k, sample_categorical
from ...core.types import GenerateConfig, TrainConfig, TrainMetrics

BOS = "^"
EOS = "$"


class ReferenceNGramModel(LanguageModel):
    """n-gram mínimo funcional (char-level), para que el front tenga vida."""

    def __init__(self) -> None:
        self.n = 3
        self.smoothing = True
        self.add_k = 0.5
        self.vocab: list[str] = []
        self.stoi: dict[str, int] = {}
        self.itos: dict[int, str] = {}
        self.counts: dict[Tuple[int, ...], dict[int, int]] = {}
        self._rng = random.Random(1337)

    @property
    def name(self) -> str:
        return "n-gram (ref)"

    def set_hparams(self, *, n: int, smoothing: bool, add_k: float) -> None:
        self.n = max(1, int(n))
        self.smoothing = bool(smoothing)
        self.add_k = float(add_k)

    def fit(
        self,
        *,
        train_text: list[str],
        cfg: TrainConfig,
        on_progress: Optional[ProgressCallback] = None,
    ) -> FitResult:
        t0 = time.time()
        self._rng = random.Random(cfg.seed)

        chars = set(BOS + EOS)
        for w in train_text:
            chars.update(w.lower())
        self.vocab = sorted(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        v_size = len(self.vocab)

        self.counts = {}
        history_loss: list[float] = []
        history_ppl: list[float] = []

        batches = max(1, min(cfg.max_steps, 200))
        words_per_batch = max(1, len(train_text) // batches)

        def nll_for_word(word: str) -> float:
            seq = [BOS] * (self.n - 1) + list(word.lower()) + [EOS]
            ids = [self.stoi[c] for c in seq]
            nll = 0.0
            for t in range(self.n - 1, len(ids)):
                ctx = tuple(ids[t - (self.n - 1) : t])
                nxt = ids[t]
                dist = self._dist(ctx, v_size)
                p = max(1e-12, dist[nxt])
                nll += -math.log(p)
            return nll / max(1, (len(ids) - (self.n - 1)))

        for step in range(batches):
            start = step * words_per_batch
            end = len(train_text) if step == batches - 1 else (step + 1) * words_per_batch
            chunk = train_text[start:end]

            for w in chunk:
                seq = [BOS] * (self.n - 1) + list(w.lower()) + [EOS]
                ids = [self.stoi[c] for c in seq]
                for t in range(self.n - 1, len(ids)):
                    ctx = tuple(ids[t - (self.n - 1) : t])
                    nxt = ids[t]
                    self.counts.setdefault(ctx, {})
                    self.counts[ctx][nxt] = self.counts[ctx].get(nxt, 0) + 1

            avg_nll = sum(nll_for_word(w) for w in chunk) / len(chunk) if chunk else 0.0
            ppl = nll_to_ppl(avg_nll)

            history_loss.append(avg_nll)
            history_ppl.append(ppl)

            if on_progress:
                percent = int((step + 1) / batches * 100)
                on_progress(
                    ProgressUpdate(
                        percent=percent,
                        metrics=TrainMetrics(step=step + 1, loss=avg_nll, ppl=ppl),
                        note=f"Batch {step + 1}/{batches} | n={self.n} | smoothing={self.smoothing} (k={self.add_k})",
                    )
                )

        return FitResult(history_loss=history_loss, history_ppl=history_ppl, seconds=time.time() - t0)

    def _dist(self, ctx: Tuple[int, ...], v_size: int) -> list[float]:
        cnts = self.counts.get(ctx, {})
        total = sum(cnts.values())
        if self.smoothing:
            k = self.add_k
            denom = total + k * v_size
            return [((cnts.get(i, 0) + k) / denom) for i in range(v_size)]
        if total == 0:
            return [1.0 / v_size for _ in range(v_size)]
        return [(cnts.get(i, 0) / total) for i in range(v_size)]

    def generate(self, *, prompt: str, cfg: GenerateConfig) -> list[str]:
        out: list[str] = []
        v_size = len(self.vocab)
        bos_id = self.stoi[BOS]
        for _ in range(cfg.num_samples):
            ctx = [self.stoi[BOS]] * (self.n - 1)
            name_chars: list[str] = []
            for _t in range(cfg.max_new_tokens):
                dist = self._dist(tuple(ctx), v_size)
                dist[bos_id] = 0.0
                s = sum(dist)
                if s > 0:
                    dist = [p / s for p in dist]
                dist = apply_temperature(dist, cfg.temperature)
                dist = apply_top_k(dist, cfg.top_k)
                nxt = sample_categorical(dist, self._rng)
                ch = self.itos[nxt]
                if ch == EOS:
                    break
                name_chars.append(ch)
                if self.n > 1:
                    ctx = (ctx + [nxt])[-(self.n - 1) :]
            out.append("".join(name_chars).title())
        return out

    def internals(self) -> Dict[str, object]:
        top = self.vocab[: min(30, len(self.vocab))]
        idx = [self.stoi[c] for c in top]
        matrix: list[list[float]] = []
        if self.n >= 2:
            for a in idx:
                dist = self._dist((a,), len(self.vocab))
                matrix.append([dist[b] for b in idx])

        return {
            "vocab_size": len(self.vocab),
            "vocab_preview": top,
            "heatmap": {
                "title": "Bigram heatmap (recortado)",
                "xlabels": top,
                "ylabels": top,
                "matrix": matrix if matrix else [],
            },
            "hint": "Cuando implementes tu NGramModel, devuelve aquí tablas/matrices para Por dentro.",
        }
