"""Leakage-free feature engineering and train-only normalization.

Strictly enforces:
1. No ground-truth labels (is_suspicious, isFraud, class) or label-derived
   attributes (e.g. account_type='MULE', leaked baseline_risk) may enter X.
2. StandardScaler is fitted EXCLUSIVELY on train_mask rows and then applied
   to val_mask and test_mask rows.
"""

import math
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

OBSERVABLE_FEATURE_NAMES = [
    "log_monthly_income",
    "log_in_degree",
    "log_out_degree",
    "log_avg_out_amount",
    "log_avg_in_amount",
    "motif_score",
    "community_score",
    "behavior_score",
]


def extract_node_features(
    graph: nx.MultiDiGraph,
    accounts_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    motif_scores: dict[str, dict],
    community_results: dict[str, dict],
    behavior_results: dict[str, dict],
) -> tuple[list[str], np.ndarray, np.ndarray, pd.DataFrame]:
    """Build 8 strictly observable, zero-leakage node features and ground-truth labels.

    Unlike earlier prototypes, this deliberately excludes `baseline_risk` and
    `account_type`, which previously encoded ground-truth labels.
    """
    node_ids = [str(a) for a in accounts_df["account_id"].tolist()]

    out_avg_map: dict[str, float] = {}
    in_avg_map: dict[str, float] = {}
    ground_truth_suspicious: set[str] = set()

    if len(transactions_df) > 0:
        out_avg_map = transactions_df.groupby("source_account")["amount"].mean().to_dict()
        in_avg_map = transactions_df.groupby("destination_account")["amount"].mean().to_dict()
        if "is_suspicious" in transactions_df.columns:
            susp_mask = transactions_df["is_suspicious"].astype(bool)
            susp_txs = transactions_df[susp_mask]
            ground_truth_suspicious = set(susp_txs["source_account"].astype(str)) | set(
                susp_txs["destination_account"].astype(str)
            )

    has_income = "monthly_income" in accounts_df.columns
    income_map = (
        dict(zip(accounts_df["account_id"].astype(str), accounts_df["monthly_income"]))
        if has_income
        else {}
    )

    feature_rows = []
    labels = []
    for acc_id in node_ids:
        raw_inc = income_map.get(acc_id)
        monthly_inc = (
            float(raw_inc)
            if raw_inc is not None and pd.notna(raw_inc) and float(raw_inc) > 0
            else 20_000_000.0
        )
        in_deg = float(graph.in_degree(acc_id)) if acc_id in graph else 0.0
        out_deg = float(graph.out_degree(acc_id)) if acc_id in graph else 0.0
        raw_out = out_avg_map.get(acc_id, 0.0)
        raw_in = in_avg_map.get(acc_id, 0.0)
        avg_out = float(raw_out) if pd.notna(raw_out) and float(raw_out) > 0 else 0.0
        avg_in = float(raw_in) if pd.notna(raw_in) and float(raw_in) > 0 else 0.0

        m_score = float(motif_scores.get(acc_id, {}).get("motif_score", 0.0))
        c_score = float(community_results.get(acc_id, {}).get("community_score", 0.0))
        b_score = float(behavior_results.get(acc_id, {}).get("behavior_score", 0.0))

        feature_rows.append([
            math.log1p(max(0.0, monthly_inc)),
            math.log1p(max(0.0, in_deg)),
            math.log1p(max(0.0, out_deg)),
            math.log1p(max(0.0, avg_out)),
            math.log1p(max(0.0, avg_in)),
            m_score,
            c_score,
            b_score,
        ])
        labels.append(1 if acc_id in ground_truth_suspicious else 0)

    x_raw = np.array(feature_rows, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)

    assert x_raw.shape[1] == len(OBSERVABLE_FEATURE_NAMES)
    assert not np.isnan(x_raw).any(), "NaN values detected in feature matrix"

    feat_df = pd.DataFrame(x_raw, index=node_ids, columns=OBSERVABLE_FEATURE_NAMES)
    return node_ids, x_raw, y, feat_df


def scale_features_by_train_mask(
    x_raw: np.ndarray,
    train_mask: np.ndarray,
) -> tuple[np.ndarray, StandardScaler]:
    """Fit StandardScaler strictly on training rows and transform all rows."""
    if not np.any(train_mask):
        raise ValueError("train_mask must contain at least one True entry")

    scaler = StandardScaler()
    scaler.fit(x_raw[train_mask])
    x_scaled = scaler.transform(x_raw).astype(np.float32)
    return x_scaled, scaler
