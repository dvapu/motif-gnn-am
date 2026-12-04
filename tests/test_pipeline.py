"""End-to-end integration tests for the leakage-free AML pipeline."""

import pytest

from motif_gnn_aml.datasets import generate_leakage_free_synthetic
from motif_gnn_aml.pipeline import run_account_pipeline


@pytest.mark.parametrize("arch", ["mlp", "gcn", "graphsage", "gat"])
def test_pipeline_runs_cleanly_on_synthetic(arch: str):
    accounts_df, transactions_df = generate_leakage_free_synthetic(
        num_accounts=160, num_normal_tx=400, seed=42
    )
    res = run_account_pipeline(accounts_df, transactions_df, arch=arch, seed=42)

    assert res["graph_summary"]["num_nodes"] == 160
    assert res["features"].shape == (160, 8)
    for split_key in ("motif_only", "gnn_only", "hybrid_val_tuned"):
        metrics = res["test_metrics"][split_key]
        assert 0.0 <= metrics["pr_auc"] <= 1.0
        assert 0.0 <= metrics["roc_auc"] <= 1.0
        assert metrics["n_samples"] == int(res["masks"]["test"].sum())
