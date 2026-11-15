"""Plots: confusion matrices and grouped metric bar chart (matplotlib only)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless backend: figures are saved to disk
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from src.metrics import METRIC_KEYS, METRIC_LABELS

CLASS_NAMES = ["Healthy", "Disorder"]


def plot_confusion_matrix(y_true, y_pred, title, path):
    """Confusion matrix pooled over all cross-validation folds."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks([0, 1], labels=CLASS_NAMES)
    ax.set_yticks([0, 1], labels=CLASS_NAMES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    threshold = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i, j]:d}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_metric_comparison(summary, path, n_folds):
    """Grouped bar chart (mean +/- std over folds) of all metrics for all models."""
    models = list(summary.keys())
    x = np.arange(len(models))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, key in enumerate(METRIC_KEYS):
        means = [summary[m][key][0] for m in models]
        stds = [summary[m][key][1] for m in models]
        ax.bar(
            x + (i - 1.5) * width,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=METRIC_LABELS[key],
        )

    ax.set_xticks(x, labels=models)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score (mean ± std)")
    ax.set_title(f"{n_folds}-fold cross-validation: performance comparison")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
