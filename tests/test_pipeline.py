"""End-to-end integration tests for the leakage-free AML pipeline."""

import numpy as np
import pytest

from motif_gnn_aml.datasets import generate_leakage_free_synthetic
from motif_gnn_aml.models import train_and_evaluate_model
from motif_gnn_aml.pipeline import run_account_pipeline


@pytest.mark.parametrize("arch", ["mlp", "gcn", "graphsage", "res_graphsage", "gat"])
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


def test_focal_loss_training_runs_cleanly():
    rng = np.random.default_rng(42)
    n = 60
    x_scaled = rng.normal(size=(n, 8)).astype(np.float32)
    y = np.zeros(n, dtype=np.int64)
    y[:10] = 1
    edge_index = np.array([[0, 1, 2, 10, 11], [1, 2, 0, 11, 12]], dtype=np.int64)
    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    train_mask[:40] = True
    val_mask[40:] = True

    probs, details = train_and_evaluate_model(
        x_scaled=x_scaled,
        y=y,
        edge_index=edge_index,
        train_mask=train_mask,
        val_mask=val_mask,
        arch="res_graphsage",
        epochs=15,
        loss_type="focal",
        seed=42,
    )
    assert probs.shape == (n,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert "ResidualGraphSAGE" in details["model_architecture"]
