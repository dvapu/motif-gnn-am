"""Unit tests for statistical rigor & calibration utilities in evaluation.py."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from motif_gnn_aml.evaluation import (
    brier_score,
    bootstrap_metric_ci,
    expected_calibration_error,
    lift_at_top_k,
    paired_bootstrap_pvalue,
)


def _pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(average_precision_score(y_true, y_prob))


def test_expected_calibration_error():
    assert expected_calibration_error([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0]) == pytest.approx(0.0)
    assert expected_calibration_error([1, 1, 1, 1], [0.0, 0.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert expected_calibration_error([0, 1, 1, 1], [0.1, 0.1, 0.9, 0.9]) == pytest.approx(0.25)
    assert expected_calibration_error([], []) == 0.0
    with pytest.raises(ValueError):
        expected_calibration_error([0, 1], [0.1])
    with pytest.raises(ValueError):
        expected_calibration_error([0, 1], [0.1, 0.9], n_bins=0)


def test_brier_score_and_lift():
    assert brier_score([0, 1], [0.2, 0.8]) == pytest.approx(0.04)
    assert brier_score([], []) == 0.0

    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    p = np.linspace(0.9, 0.0, 10)
    assert lift_at_top_k(y, p, frac=0.2) == pytest.approx(5.0)
    assert lift_at_top_k(y, p, frac=1.0) == pytest.approx(1.0)
    assert lift_at_top_k(np.zeros(10), p, frac=0.2) == 0.0
    with pytest.raises(ValueError):
        lift_at_top_k(y, p, frac=0.0)


def test_bootstrap_metric_ci_deterministic_and_valid():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=300).astype(float)
    p = np.where(y == 1, 0.7, 0.3) + rng.normal(0, 0.1, 300)
    p = np.clip(p, 0.0, 1.0)

    ci_a = bootstrap_metric_ci(y, p, _pr_auc, n_bootstrap=150, seed=42)
    ci_b = bootstrap_metric_ci(y, p, _pr_auc, n_bootstrap=150, seed=42)
    assert ci_a == ci_b
    point = _pr_auc(y, p)
    assert ci_a["ci_low"] <= point <= ci_a["ci_high"]
    assert ci_a["n_bootstrap"] == 150


def test_paired_bootstrap_pvalue_identical_vs_better():
    rng = np.random.default_rng(7)
    n = 300
    y = np.zeros(n, dtype=float)
    y[:60] = 1.0
    probs_good = np.clip(np.where(y == 1, 0.85, 0.15) + rng.normal(0, 0.05, n), 0, 1)
    probs_rand = rng.random(n)

    same = paired_bootstrap_pvalue(y, probs_good, probs_good, _pr_auc, n_bootstrap=150, seed=42)
    assert same["observed_diff"] == pytest.approx(0.0)
    assert same["p_value"] == pytest.approx(1.0)

    diff = paired_bootstrap_pvalue(y, probs_good, probs_rand, _pr_auc, n_bootstrap=200, seed=42)
    assert diff["observed_diff"] > 0.3
    assert diff["p_value"] < 0.05
