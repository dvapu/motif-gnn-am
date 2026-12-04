"""End-to-end leakage-free pipeline for account-level AML graph experiments."""

import networkx as nx
import numpy as np
import pandas as pd

from motif_gnn_aml.behavior import compute_all_behavior_scores
from motif_gnn_aml.community import get_community_summary, run_louvain
from motif_gnn_aml.config import RANDOM_SEED, RISK_THRESHOLD_PASS
from motif_gnn_aml.evaluation import evaluate_predictions, find_best_f1_threshold
from motif_gnn_aml.features import extract_node_features, scale_features_by_train_mask
from motif_gnn_aml.graph_builder import build_transaction_graph, get_graph_summary
from motif_gnn_aml.models import train_and_evaluate_model
from motif_gnn_aml.motif_mining import (
    aggregate_motif_scores,
    detect_cycles,
    detect_fan_in,
    detect_fan_out,
    detect_pass_through,
)
from motif_gnn_aml.scoring import apply_friction_delay, calculate_risk_scores


def make_stratified_masks(
    y: np.ndarray,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create stratified train/val/test boolean masks over labeled nodes."""
    rng = np.random.default_rng(seed)
    n = len(y)
    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)

    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_tr = max(1, int(len(idx) * train_ratio)) if len(idx) >= 3 else max(1, len(idx) - 2)
        n_va = max(1, int(len(idx) * val_ratio)) if len(idx) >= 3 else min(1, max(0, len(idx) - n_tr))
        train_mask[idx[:n_tr]] = True
        val_mask[idx[n_tr : n_tr + n_va]] = True
        test_mask[idx[n_tr + n_va :]] = True

    return train_mask, val_mask, test_mask


def _graph_to_edge_index(graph: nx.MultiDiGraph, node_ids: list[str]) -> np.ndarray:
    node_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    src_list = []
    dst_list = []
    for u, v in graph.edges():
        if u in node_to_idx and v in node_to_idx:
            src_list.append(node_to_idx[u])
            dst_list.append(node_to_idx[v])
    if not src_list:
        return np.empty((2, 0), dtype=np.int64)
    return np.array([src_list, dst_list], dtype=np.int64)


def run_account_pipeline(
    accounts_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    arch: str = "graphsage",
    seed: int = RANDOM_SEED,
    train_mask: np.ndarray | None = None,
    val_mask: np.ndarray | None = None,
    test_mask: np.ndarray | None = None,
) -> dict:
    """Execute the 7-stage leakage-free AML pipeline and evaluate strictly on val/test."""
    graph = build_transaction_graph(accounts_df, transactions_df)
    graph_summary = get_graph_summary(graph)

    fan_out = detect_fan_out(graph)
    fan_in = detect_fan_in(graph)
    pass_through = detect_pass_through(graph)
    cycles = detect_cycles(graph)
    motif_scores = aggregate_motif_scores(graph, fan_out, fan_in, pass_through, cycles)

    community_results = run_louvain(graph, motif_scores, seed=seed)
    community_summary = get_community_summary(community_results)
    behavior_results = compute_all_behavior_scores(transactions_df, accounts_df)

    node_ids, x_raw, y, feat_df = extract_node_features(
        graph, accounts_df, transactions_df, motif_scores, community_results, behavior_results
    )

    if train_mask is None or val_mask is None or test_mask is None:
        train_mask, val_mask, test_mask = make_stratified_masks(y, seed=seed)

    x_scaled, _ = scale_features_by_train_mask(x_raw, train_mask)
    edge_index = _graph_to_edge_index(graph, node_ids)

    gnn_probs, gnn_details = train_and_evaluate_model(
        x_scaled=x_scaled,
        y=y,
        edge_index=edge_index,
        train_mask=train_mask,
        val_mask=val_mask,
        arch=arch,
        seed=seed,
    )
    gnn_scores = {nid: float(round(gnn_probs[i], 4)) for i, nid in enumerate(node_ids)}

    risk_scores = calculate_risk_scores(motif_scores, community_results, behavior_results, gnn_scores)
    decisions = apply_friction_delay(risk_scores)

    hybrid_probs = np.array([risk_scores[nid]["risk_score"] for nid in node_ids], dtype=float)
    motif_only_probs = np.array([motif_scores[nid]["motif_score"] for nid in node_ids], dtype=float)

    val_thresh_gnn = find_best_f1_threshold(y[val_mask], gnn_probs[val_mask])
    val_thresh_hybrid = find_best_f1_threshold(y[val_mask], hybrid_probs[val_mask])

    return {
        "graph_summary": graph_summary,
        "community_summary": community_summary,
        "gnn_details": gnn_details,
        "node_ids": node_ids,
        "y": y,
        "masks": {"train": train_mask, "val": val_mask, "test": test_mask},
        "features": feat_df,
        "decisions": decisions,
        "test_metrics": {
            "motif_only": evaluate_predictions(y[test_mask], motif_only_probs[test_mask], threshold=RISK_THRESHOLD_PASS),
            "gnn_only": evaluate_predictions(y[test_mask], gnn_probs[test_mask], threshold=val_thresh_gnn),
            "hybrid_fixed_040": evaluate_predictions(y[test_mask], hybrid_probs[test_mask], threshold=RISK_THRESHOLD_PASS),
            "hybrid_val_tuned": evaluate_predictions(y[test_mask], hybrid_probs[test_mask], threshold=val_thresh_hybrid),
        },
        "val_metrics": {
            "gnn_only": evaluate_predictions(y[val_mask], gnn_probs[val_mask], threshold=val_thresh_gnn),
            "hybrid": evaluate_predictions(y[val_mask], hybrid_probs[val_mask], threshold=val_thresh_hybrid),
        },
    }
