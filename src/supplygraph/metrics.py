"""Binary classification metrics shared by every model (baselines now, GNNs later).

PR-AUC (average precision) is the primary metric: disruptions are rare, and PR-AUC measures how well
the positives are ranked without being inflated by the many easy negatives (unlike ROC-AUC).
A random model's PR-AUC equals the positive rate, which is reported alongside as the reference.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, precision_recall_curve,
                             roc_auc_score)


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Probability threshold that maximises F1. Call on VALIDATION data only."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)[:-1]
    return float(thr[int(np.argmax(f1))])


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    two_classes = len(np.unique(y)) == 2
    return {
        "n": int(len(y)), "positives": int(y.sum()), "prevalence": float(y.mean()),
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "precision": float(precision), "recall": float(recall),
        "f1": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
        "pr_auc": float(average_precision_score(y, p)) if two_classes else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if two_classes else float("nan"),
        "brier": float(brier_score_loss(y, p)),
    }


def bootstrap_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 1000, seed: int = 0, groups=None) -> dict:
    """95% percentile intervals for PR-AUC and ROC-AUC.
    groups=None resamples rows. Rows of the same week are correlated, so row intervals are too narrow;
    pass groups=<week of each row> to resample whole weeks instead (block bootstrap). With few weeks
    (e.g. 6 test weeks) the block intervals are wide: that width is the honest uncertainty."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    blocks = None
    if groups is not None:
        g = np.asarray(groups)
        if len(g) != len(y):
            raise ValueError("groups must have one entry per row")
        blocks = [np.flatnonzero(g == k) for k in np.unique(g)]
    stats = {"pr_auc": [], "roc_auc": []}
    for _ in range(n_boot):
        if blocks is None:
            i = rng.integers(0, len(y), len(y))
        else:
            i = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        if y[i].min() == y[i].max():
            continue
        stats["pr_auc"].append(average_precision_score(y[i], p[i]))
        stats["roc_auc"].append(roc_auc_score(y[i], p[i]))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items()}
