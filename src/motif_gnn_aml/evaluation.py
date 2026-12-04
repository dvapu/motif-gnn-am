"""Strict split-isolated evaluation metrics for imbalanced AML detection."""

from typing import Callable, Dict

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
        "lift_at_5pct": round(lift_at_top_k(y_true_arr, y_prob_arr, 0.05), 4),
        "ece": round(expected_calibration_error(y_true_arr, y_prob_arr), 4),
        "brier": round(brier_score(y_true_arr, y_prob_arr), 4),
        "confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
    }


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE) with equal-width confidence bins."""
    y_true_a = np.asarray(y_true, dtype=float).ravel()
    y_prob_a = np.asarray(y_prob, dtype=float).ravel()
    if y_true_a.shape != y_prob_a.shape:
        raise ValueError("y_true and y_prob must have the same shape")
    if y_true_a.size == 0:
        return 0.0
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    y_prob_a = np.clip(y_prob_a, 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob_a, bin_edges[1:-1], right=False)

    n = y_true_a.size
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())
        if count == 0:
            continue
        acc = float(y_true_a[mask].mean())
        conf = float(y_prob_a[mask].mean())
        ece += (count / n) * abs(acc - conf)
    return float(ece)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier score = mean((y_prob - y_true)^2). Lower is better."""
    y_true_a = np.asarray(y_true, dtype=float).ravel()
    y_prob_a = np.asarray(y_prob, dtype=float).ravel()
    if y_true_a.shape != y_prob_a.shape:
        raise ValueError("y_true and y_prob must have the same shape")
    if y_true_a.size == 0:
        return 0.0
    return float(np.mean((y_prob_a - y_true_a) ** 2))


def lift_at_top_k(y_true: np.ndarray, y_prob: np.ndarray, frac: float) -> float:
    """Lift at top-k fraction = precision@top_k / base_rate."""
    y_true_a = np.asarray(y_true, dtype=float).ravel()
    y_prob_a = np.asarray(y_prob, dtype=float).ravel()
    if y_true_a.shape != y_prob_a.shape:
        raise ValueError("y_true and y_prob must have the same shape")
    if y_true_a.size == 0:
        return 0.0
    if not (0.0 < frac <= 1.0):
        raise ValueError("frac must be in (0, 1]")

    base_rate = float(y_true_a.mean())
    if base_rate <= 0.0:
        return 0.0

    k = max(1, int(np.ceil(frac * y_true_a.size)))
    order = np.argsort(-y_prob_a, kind="mergesort")
    precision_at_k = float(y_true_a[order[:k]].mean())
    return float(precision_at_k / base_rate)


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Stratified bootstrap confidence interval preserving class prevalence."""
    y_true_a = np.asarray(y_true, dtype=float).ravel()
    y_prob_a = np.asarray(y_prob, dtype=float).ravel()
    if y_true_a.shape != y_prob_a.shape:
        raise ValueError("y_true and y_prob must have the same shape")
    if y_true_a.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "std": 0.0, "n_bootstrap": 0}
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1")

    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_true_a == 1)
    neg_idx = np.flatnonzero(y_true_a == 0)
    n_pos, n_neg = pos_idx.size, neg_idx.size

    if n_pos == 0 or n_neg == 0:
        point = float(metric_fn(y_true_a, y_prob_a))
        return {"mean": point, "ci_low": point, "ci_high": point, "std": 0.0, "n_bootstrap": 0}

    scores = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        sample_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        sample_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([sample_pos, sample_neg])
        scores[i] = float(metric_fn(y_true_a[idx], y_prob_a[idx]))

    scores = scores[np.isfinite(scores)]
    if scores.size == 0:
        point = float(metric_fn(y_true_a, y_prob_a))
        return {"mean": point, "ci_low": point, "ci_high": point, "std": 0.0, "n_bootstrap": 0}

    return {
        "mean": float(scores.mean()),
        "ci_low": float(np.quantile(scores, alpha / 2.0)),
        "ci_high": float(np.quantile(scores, 1.0 - alpha / 2.0)),
        "std": float(scores.std(ddof=1)) if scores.size > 1 else 0.0,
        "n_bootstrap": int(scores.size),
    }


def paired_bootstrap_pvalue(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-sided paired bootstrap p-value for H0: metric(A) == metric(B)."""
    y_true_a = np.asarray(y_true, dtype=float).ravel()
    pa = np.asarray(probs_a, dtype=float).ravel()
    pb = np.asarray(probs_b, dtype=float).ravel()
    if not (y_true_a.shape == pa.shape == pb.shape):
        raise ValueError("y_true, probs_a, probs_b must have the same shape")
    if y_true_a.size == 0:
        return {"observed_diff": 0.0, "p_value": 1.0, "mean_diff": 0.0, "n_bootstrap": 0}
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1")

    observed_diff = float(metric_fn(y_true_a, pa)) - float(metric_fn(y_true_a, pb))
    pos_idx = np.flatnonzero(y_true_a == 1)
    neg_idx = np.flatnonzero(y_true_a == 0)
    n_pos, n_neg = pos_idx.size, neg_idx.size
    if n_pos == 0 or n_neg == 0:
        return {"observed_diff": observed_diff, "p_value": 1.0, "mean_diff": observed_diff, "n_bootstrap": 0}

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        sample_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        sample_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([sample_pos, sample_neg])
        diffs[i] = float(metric_fn(y_true_a[idx], pa[idx])) - float(metric_fn(y_true_a[idx], pb[idx]))

    diffs = diffs[np.isfinite(diffs)]
    if diffs.size == 0:
        return {"observed_diff": observed_diff, "p_value": 1.0, "mean_diff": observed_diff, "n_bootstrap": 0}

    p_left = float(np.mean(diffs <= 0.0))
    p_right = float(np.mean(diffs >= 0.0))
    return {
        "observed_diff": observed_diff,
        "p_value": float(min(1.0, 2.0 * min(p_left, p_right))),
        "mean_diff": float(diffs.mean()),
        "n_bootstrap": int(diffs.size),
    }
