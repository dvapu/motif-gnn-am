"""Unit tests for temporal graph motif detectors."""

import pandas as pd

from motif_gnn_aml.graph_builder import build_transaction_graph
from motif_gnn_aml.motif_mining import (
    aggregate_motif_scores,
    bfs_paths,
    detect_cycles,
    detect_fan_in,
    detect_fan_out,
    detect_pass_through,
    vf2_motif_search,
)


def _make_accounts(ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame([
        {"account_id": acc, "monthly_income": 20_000_000.0, "created_date": "2023-01-01"}
        for acc in ids
    ])


def test_fan_out_and_fan_in_windows():
    accs = _make_accounts(["HUB", "C1", "C2", "C3", "C4", "C5", "COL"])
    txs = []
    for i, dst in enumerate(["C1", "C2", "C3", "C4", "C5"]):
        txs.append({
            "transaction_id": f"FO_{i}",
            "source_account": "HUB",
            "destination_account": dst,
            "amount": 10_000_000.0,
            "timestamp": f"2024-03-01 10:{i * 3:02d}:00",
        })
        txs.append({
            "transaction_id": f"FI_{i}",
            "source_account": dst,
            "destination_account": "COL",
            "amount": 9_500_000.0,
            "timestamp": f"2024-03-01 11:{i * 3:02d}:00",
        })
    g = build_transaction_graph(accs, pd.DataFrame(txs))
    fo = detect_fan_out(g, window_minutes=30)
    fi = detect_fan_in(g, window_minutes=30)
    assert any(item["account_id"] == "HUB" and item["count"] == 5 for item in fo)
    assert any(item["account_id"] == "COL" and item["count"] == 5 for item in fi)


def test_pass_through_binary_search_boundary():
    accs = _make_accounts(["A", "M", "B", "C"])
    txs = pd.DataFrame([
        {"transaction_id": "T1", "source_account": "A", "destination_account": "M", "amount": 5e7, "timestamp": "2024-03-01 10:00:00"},
        {"transaction_id": "T2", "source_account": "M", "destination_account": "B", "amount": 4.9e7, "timestamp": "2024-03-01 10:15:00"},
        {"transaction_id": "T3", "source_account": "M", "destination_account": "C", "amount": 4.9e7, "timestamp": "2024-03-01 10:16:00"},
    ])
    g = build_transaction_graph(accs, txs)
    pt = detect_pass_through(g, max_minutes=15)
    assert len(pt) == 1
    assert pt[0]["account_id"] == "M"
    assert pt[0]["pairs_count"] == 1
    assert pt[0]["pairs"][0]["out_tx"] == "T2"


def test_cycle_and_vf2_and_aggregate():
    accs = _make_accounts(["N1", "N2", "N3"])
    txs = pd.DataFrame([
        {"transaction_id": "C1", "source_account": "N1", "destination_account": "N2", "amount": 1e7, "timestamp": "2024-03-01 09:00:00"},
        {"transaction_id": "C2", "source_account": "N2", "destination_account": "N3", "amount": 9.8e6, "timestamp": "2024-03-01 09:10:00"},
        {"transaction_id": "C3", "source_account": "N3", "destination_account": "N1", "amount": 9.6e6, "timestamp": "2024-03-01 09:20:00"},
    ])
    g = build_transaction_graph(accs, txs)
    cycles = detect_cycles(g, max_length=4)
    assert len(cycles) == 1
    matches = vf2_motif_search(g, "triangle_cycle")
    assert len(matches) >= 1
    bfs = bfs_paths(g, "N1", max_depth=2)
    assert "N3" in bfs["depth_map"][2]
    agg = aggregate_motif_scores(g, [], [], [], cycles)
    assert agg["N1"]["cycle_score"] == 1.0
