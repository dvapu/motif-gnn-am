"""Causal temporal behavioral profiling tests."""

import pandas as pd

from motif_gnn_aml.behavior import compute_all_behavior_scores, score_transaction_behavior


def test_causal_behavior_ignores_future_transactions():
    accs = pd.DataFrame([
        {"account_id": "A1", "monthly_income": 20_000_000.0},
        {"account_id": "B1", "monthly_income": 20_000_000.0},
        {"account_id": "B2", "monthly_income": 20_000_000.0},
    ])
    tx_base = pd.DataFrame([
        {"transaction_id": "T1", "source_account": "A1", "destination_account": "B1", "amount": 2_000_000.0, "timestamp": "2024-03-01 10:00:00"},
    ])
    tx_with_future = pd.DataFrame([
        {"transaction_id": "T1", "source_account": "A1", "destination_account": "B1", "amount": 2_000_000.0, "timestamp": "2024-03-01 10:00:00"},
        {"transaction_id": "T2", "source_account": "A1", "destination_account": "B2", "amount": 90_000_000.0, "timestamp": "2024-03-02 02:00:00"},
    ])
    res_early = compute_all_behavior_scores(tx_base, accs)
    res_late = compute_all_behavior_scores(tx_with_future, accs)
    assert res_early["A1"]["behavior_score"] < res_late["A1"]["behavior_score"]


def test_night_and_new_recipient_elevate_score():
    baseline = {"avg_amount": 2_000_000.0, "common_hours": {9, 10, 14}, "known_recipients": {"R1"}}
    normal = score_transaction_behavior(
        {"amount": 2_000_000.0, "destination_account": "R1", "timestamp": "2024-03-01 10:00:00"},
        baseline,
    )
    anomalous = score_transaction_behavior(
        {"amount": 22_000_000.0, "destination_account": "R_NEW", "timestamp": "2024-03-01 02:00:00"},
        baseline,
        recent_burst_count=4,
    )
    assert normal["behavior_score"] == 0.0
    assert anomalous["behavior_score"] == 1.0
