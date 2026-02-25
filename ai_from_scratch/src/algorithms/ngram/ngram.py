from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from ..base import FitResult, LanguageModel
from ...core.callbacks import ProgressCallback, ProgressUpdate
from ...core.metrics import nll_to_ppl
from ...core.sampling import apply_temperature, apply_top_k, sample_categorical
from ...core.types import GenerateConfig, TrainConfig, TrainMetrics

BOS = "^"
EOS = "$"


@dataclass
class NGramHParams:
    """Hiperparámetros del n-gram (controlados por UI)."""

    n: int = 3
    smoothing: bool = True
    add_k: float = 0.5


class NGramModel(LanguageModel):
    """Modelo n-gram (general) en Python puro.

    Implementa:
    - Conteos de n-gram sobre caracteres (char-level).
    - Estimación de P(next_char | context) con smoothing opcional.
    - Generación con sampling (temperature + top-k).

    Requisitos de diseño:
    - No dependas de Streamlit.
    - Devuelve internals serializables (listas/dicts) para visualización.
    """

    def __init__(self) -> None:
        self._hp = NGramHParams()
        self.vocab: list[str] = []
        self.stoi: dict[str, int] = {}
        self.itos: dict[int, str] = {}
        self.counts: dict[Tuple[int, ...], dict[int, int]] = {}
        self._rng = random.Random(1337)

    @property
    def name(self) -> str:
        return "n-gram"

    def set_hparams(self, *, n: int, smoothing: bool, add_k: float) -> None:
        """Actualiza hiperparámetros desde la UI."""
        self._hp = NGramHParams(n=max(1, int(n)), smoothing=bool(smoothing), add_k=max(0.0, float(add_k)))

    def fit(
        self,
        *,
        train_text: list[str],
        cfg: TrainConfig,
        on_progress: Optional[ProgressCallback] = None,
    ) -> FitResult:
        """Ajusta el modelo a train_text.

        Sugerencia:
        - Prepara un vocab de caracteres (incluye token de inicio/fin).
        - Construye un dict: context(tuple[int]) -> counts(dict[int,int])
        - Si quieres una curva “bonita” para UI, puedes simular pasos:
          - procesa en minibatches de nombres y calcula NLL parcial
          - emite ProgressUpdate cada X batches

        Debe:
        - ser determinista con cfg.seed
        - emitir on_progress si se pasa
        """
        t0 = time.time()
        self._rng = random.Random(cfg.seed)

        chars = {BOS, EOS}
        clean_words = [w.strip().lower() for w in train_text if w and w.strip()]
        for w in clean_words:
            chars.update(w)

        self.vocab = sorted(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.counts = {}

        v_size = len(self.vocab)
        history_loss: list[float] = []
        history_ppl: list[float] = []

        if not clean_words or v_size == 0:
            return FitResult(history_loss=[0.0], history_ppl=[1.0], seconds=time.time() - t0)

        steps = max(1, min(cfg.max_steps, len(clean_words), 200))
        words_per_step = max(1, math.ceil(len(clean_words) / steps))

        def word_nll(word: str) -> float:
            ids = self._word_to_ids(word)
            total_nll = 0.0
            pred_count = 0
            for t in range(self._hp.n - 1, len(ids)):
                ctx = tuple(ids[t - (self._hp.n - 1) : t])
                nxt = ids[t]
                p = max(1e-12, self._dist(ctx, v_size)[nxt])
                total_nll += -math.log(p)
                pred_count += 1
            return total_nll / max(1, pred_count)

        for step in range(steps):
            start = step * words_per_step
            end = min(len(clean_words), (step + 1) * words_per_step)
            chunk = clean_words[start:end]

            for w in chunk:
                ids = self._word_to_ids(w)
                for t in range(self._hp.n - 1, len(ids)):
                    ctx = tuple(ids[t - (self._hp.n - 1) : t])
                    nxt = ids[t]
                    row = self.counts.setdefault(ctx, {})
                    row[nxt] = row.get(nxt, 0) + 1

            avg_nll = sum(word_nll(w) for w in chunk) / len(chunk) if chunk else 0.0
            ppl = nll_to_ppl(avg_nll)
            history_loss.append(avg_nll)
            history_ppl.append(ppl)

            if on_progress is not None:
                on_progress(
                    ProgressUpdate(
                        percent=int((step + 1) * 100 / steps),
                        metrics=TrainMetrics(step=step + 1, loss=avg_nll, ppl=ppl),
                        note=(
                            f"Batch {step + 1}/{steps} | n={self._hp.n} | "
                            f"smoothing={self._hp.smoothing} (k={self._hp.add_k})"
                        ),
                    )
                )

        return FitResult(history_loss=history_loss, history_ppl=history_ppl, seconds=time.time() - t0)

    def _word_to_ids(self, word: str) -> list[int]:
        seq = [BOS] * (self._hp.n - 1) + list(word.lower()) + [EOS]
        return [self.stoi[c] for c in seq]

    def _dist(self, ctx: Tuple[int, ...], vocab_size: int) -> list[float]:
        cnts = self.counts.get(ctx, {})
        total = sum(cnts.values())
        if self._hp.smoothing:
            k = self._hp.add_k
            denom = total + k * vocab_size
            if denom <= 0:
                return [1.0 / vocab_size for _ in range(vocab_size)]
            return [((cnts.get(i, 0) + k) / denom) for i in range(vocab_size)]
        if total == 0:
            return [1.0 / vocab_size for _ in range(vocab_size)]
        return [(cnts.get(i, 0) / total) for i in range(vocab_size)]

    def generate(self, *, prompt: str, cfg: GenerateConfig) -> list[str]:
        """Genera cfg.num_samples strings.

        Debe aplicar:
        - temperature
        - top-k
        y detener por fin-de-secuencia o max_new_tokens.
        """
        if not self.vocab:
            raise RuntimeError("El modelo no está entrenado. Ejecuta fit() antes de generar.")

        out: list[str] = []
        v_size = len(self.vocab)
        clean_prompt = (prompt or "").lower().strip()

        bos_id = self.stoi[BOS]

        for _ in range(cfg.num_samples):
            prefix = [ch for ch in clean_prompt if ch in self.stoi]
            generated = list(prefix)

            if self._hp.n > 1:
                ctx_chars = [BOS] * (self._hp.n - 1)
                ctx_chars.extend(prefix)
                ctx_ids = [self.stoi[c] for c in ctx_chars[-(self._hp.n - 1) :]]
            else:
                ctx_ids = []

            for _t in range(cfg.max_new_tokens):
                dist = self._dist(tuple(ctx_ids), v_size)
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
                generated.append(ch)
                if self._hp.n > 1:
                    ctx_ids = (ctx_ids + [nxt])[-(self._hp.n - 1) :]

            out.append("".join(generated).title())
        return out

    def internals(self) -> Dict[str, object]:
        """Devuelve artefactos para visualización.

        Recomendado (V1):
        - vocab (lista de chars)
        - top_next_chars(por prefijo) (tabla pequeña)
        - heatmap bigram si n>=2 (matriz pequeña recortada)
        """
        top_vocab = self.vocab[: min(30, len(self.vocab))]
        top_next_chars: list[dict[str, object]] = []

        if self.vocab:
            empty_ctx = tuple([self.stoi[BOS]] * (self._hp.n - 1)) if self._hp.n > 1 else tuple()
            dist = self._dist(empty_ctx, len(self.vocab))
            best = sorted(range(len(dist)), key=lambda i: dist[i], reverse=True)[:8]
            top_next_chars.append(
                {
                    "context": "<BOS>",
                    "top": [{"char": self.itos[i], "p": round(dist[i], 4)} for i in best],
                }
            )

            if self._hp.n >= 2:
                for ch in top_vocab[:5]:
                    ctx = (self.stoi[ch],)
                    d = self._dist(ctx, len(self.vocab))
                    best_i = sorted(range(len(d)), key=lambda i: d[i], reverse=True)[:5]
                    top_next_chars.append(
                        {
                            "context": ch,
                            "top": [{"char": self.itos[i], "p": round(d[i], 4)} for i in best_i],
                        }
                    )

        matrix: list[list[float]] = []
        xlabels: list[str] = []
        ylabels: list[str] = []
        if self._hp.n >= 2 and self.vocab:
            xlabels = top_vocab
            ylabels = top_vocab
            ids = [self.stoi[c] for c in top_vocab]
            for a in ids:
                row_dist = self._dist((a,), len(self.vocab))
                matrix.append([row_dist[b] for b in ids])

        return {
            "name": self.name,
            "n": self._hp.n,
            "smoothing": self._hp.smoothing,
            "add_k": self._hp.add_k,
            "vocab_size": len(self.vocab),
            "vocab_preview": top_vocab,
            "num_contexts": len(self.counts),
            "top_next_chars": top_next_chars,
            "heatmap": {
                "title": "Bigram heatmap (recortado)",
                "xlabels": xlabels,
                "ylabels": ylabels,
                "matrix": matrix,
            },
        }
