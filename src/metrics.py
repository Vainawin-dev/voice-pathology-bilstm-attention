"""Evaluation metrics and cross-validation aggregation."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

METRIC_KEYS = ("acc", "prec", "rec", "f1")
METRIC_LABELS = {"acc": "Accuracy", "prec": "Precision", "rec": "Recall", "f1": "F1-score"}


def compute_metrics(y_true, y_pred):
    """Binary metrics with the pathological class (1) as the positive class."""
    return {
        "acc": accuracy_score(y_true, y_pred),
        "prec": precision_score(y_true, y_pred, zero_division=0),
        "rec": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def summarize(fold_results):
    """Mean and standard deviation across folds.

    ``fold_results`` maps model name -> {metric: [value per fold]}.
    Returns model name -> {metric: (mean, std)}.
    """
    return {
        name: {k: (float(np.mean(v[k])), float(np.std(v[k]))) for k in METRIC_KEYS}
        for name, v in fold_results.items()
    }


def format_summary_table(summary):
    """Human-readable table (mean +/- std over folds)."""
    header = f"{'Model':<10} | {'Accuracy':<15} | {'Precision':<15} | {'Recall':<15} | {'F1-score':<15}"
    lines = [header, "-" * len(header)]
    for name, m in summary.items():
        cells = [f"{m[k][0]:.4f} ± {m[k][1]:.4f}" for k in METRIC_KEYS]
        lines.append(f"{name:<10} | " + " | ".join(f"{c:<15}" for c in cells))
    return "\n".join(lines)
