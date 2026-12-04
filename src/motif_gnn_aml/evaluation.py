"""Strict split-isolated evaluation metrics for imbalanced AML detection."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def recall_at_top_k(y_true: np.ndarray, y_prob: np.ndarray, frac: float) -> float:
    """Compute fraction of positives captured in top `frac` highest-risk predictions."""
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0 or len(y_true) == 0:
        return 0.0
    k = max(1, int(np.ceil(len(y_true) * frac)))
    top_idx = np.argsort(y_prob)[::-1][:k]
    return float(np.sum(y_true[top_idx] == 1) / n_pos)


def find_best_f1_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: np.ndarray | None = None,
) -> float:
    """Select the probability threshold maximizing F1 strictly on a validation split."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    if grid is None:
        grid = np.linspace(0.05, 0.95, 37)

    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in grid:
        y_pred = (y_prob >= thresh).astype(int)
        score = f1_score(y_true, y_pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return round(best_thresh, 4)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Compute imbalanced classification metrics on a single held-out split."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    has_both_classes = len(np.unique(y_true_arr)) == 2
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr)) if np.any(y_true_arr == 1) else 0.0
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else 0.0

    prec = float(precision_score(y_true_arr, y_pred, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))
    r_at_1 = recall_at_top_k(y_true_arr, y_prob_arr, 0.01)
    r_at_5 = recall_at_top_k(y_true_arr, y_prob_arr, 0.05)

    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    return {
        "n_samples": int(len(y_true_arr)),
        "n_positives": int(np.sum(y_true_arr == 1)),
        "threshold": float(threshold),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "f1": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "recall_at_1pct": round(r_at_1, 4),
        "recall_at_5pct": round(r_at_5, 4),
        "confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
    }
