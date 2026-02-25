from __future__ import annotations

import matplotlib.pyplot as plt


def plot_history(loss: list[float], ppl: list[float]) -> plt.Figure:
    """Crea un gráfico simple (loss y ppl) sin seaborn."""
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(loss, label="Loss")
    ax.plot(ppl, label="Perplejidad (PPL)")
    ax.set_xlabel("Paso")
    ax.set_ylabel("Valor")
    ax.legend()
    ax.grid(True, alpha=0.2)
    return fig


def plot_heatmap(matrix: list[list[float]], xlabels: list[str], ylabels: list[str], title: str) -> plt.Figure:
    """Heatmap básico para matrices (p.ej. bigram)."""
    fig = plt.figure()
    ax = fig.add_subplot(111)
    im = ax.imshow(matrix, aspect="auto")
    ax.set_title(title)
    ax.set_xticks(range(len(xlabels)))
    ax.set_xticklabels(xlabels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig
