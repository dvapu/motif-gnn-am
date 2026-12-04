"""Scientific integrity and zero-leakage audit tests."""

import numpy as np
import pandas as pd

from motif_gnn_aml.behavior import compute_all_behavior_scores
from motif_gnn_aml.community import run_louvain
from motif_gnn_aml.datasets import generate_leakage_free_synthetic
from motif_gnn_aml.features import extract_node_features, scale_features_by_train_mask
from motif_gnn_aml.graph_builder import build_transaction_graph
from motif_gnn_aml.motif_mining import (
    aggregate_motif_scores,
    detect_cycles,
    detect_fan_in,
    detect_fan_out,
    detect_pass_through,
)


def test_synthetic_generator_has_no_leaked_columns():
    accounts_df, _ = generate_leakage_free_synthetic(num_accounts=60, num_normal_tx=120, seed=42)
    assert "baseline_risk" not in accounts_df.columns
    assert "account_type" not in accounts_df.columns


def test_feature_extraction_is_invariant_to_label_permutation():
    accounts_df, tx_df = generate_leakage_free_synthetic(num_accounts=80, num_normal_tx=180, seed=42)
    tx_flipped = tx_df.copy()
    tx_flipped["is_suspicious"] = ~tx_flipped["is_suspicious"].astype(bool)

    def _compute_features(df_tx: pd.DataFrame) -> np.ndarray:
        g = build_transaction_graph(accounts_df, df_tx)
        m = aggregate_motif_scores(
            g, detect_fan_out(g), detect_fan_in(g), detect_pass_through(g), detect_cycles(g)
        )
        c = run_louvain(g, m)
        b = compute_all_behavior_scores(df_tx, accounts_df)
        _, x_raw, _, _ = extract_node_features(g, accounts_df, df_tx, m, c, b)
        return x_raw

    x1 = _compute_features(tx_df)
    x2 = _compute_features(tx_flipped)
    np.testing.assert_allclose(x1, x2, atol=1e-7)


def test_scaler_fits_exclusively_on_train_mask():
    rng = np.random.default_rng(42)
    x_raw = rng.normal(loc=0.0, scale=1.0, size=(20, 4)).astype(np.float32)
    train_mask = np.zeros(20, dtype=bool)
    train_mask[:12] = True

    x_mutated = x_raw.copy()
    x_mutated[12:] += 5000.0  # Massive shift strictly in val/test rows

    _, scaler_orig = scale_features_by_train_mask(x_raw, train_mask)
    _, scaler_mut = scale_features_by_train_mask(x_mutated, train_mask)

    np.testing.assert_allclose(scaler_orig.mean_, scaler_mut.mean_, atol=1e-6)
    np.testing.assert_allclose(scaler_orig.scale_, scaler_mut.scale_, atol=1e-6)
