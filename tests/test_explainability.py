"""Unit tests for motif_gnn_aml.explainability."""

from __future__ import annotations

import networkx as nx
import pytest

from motif_gnn_aml.explainability import (
    build_account_explanation,
    export_case_study_markdown,
    export_witness_dot,
)


@pytest.fixture
def sample_graph() -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    g.add_edge("A", "B", amount=100.0, timestamp=1)
    g.add_edge("A", "C", amount=250.0, timestamp=2)
    g.add_edge("B", "D", amount=50.0, timestamp=3)
    g.add_edge("C", "D", amount=75.0, timestamp=4)
    return g


@pytest.fixture
def sample_inputs():
    risk_info = {
        "risk_score": 0.87,
        "decision": "HARD_FREEZE",
        "components": {"motif": 0.9, "community": 0.7, "behavior": 0.8, "gnn": 0.85},
    }
    motif_info = {
        "fan_out_score": 0.9,
        "fan_in_score": 0.0,
        "pass_through_score": 0.4,
        "cycle_score": 0.0,
        "motif_score": 0.75,
        "is_fan_out_hub": True,
        "is_fan_in_hub": False,
    }
    community_info = {
        "community_id": 3,
        "community_size": 12,
        "community_suspicious_ratio": 0.42,
        "community_score": 0.66,
    }
    behavior_info = {
        "behavior_score": 0.55,
        "max_amount_ratio": 4.2,
        "anomalous_tx_count": 3,
        "top_anomaly_details": [
            {"tx_id": "tx-1", "src": "A", "dst": "B"},
            {"tx_id": "tx-2", "src": "A", "dst": "C"},
        ],
    }
    motif_findings = [
        {"type": "fan_out", "nodes": ["A", "B", "C"], "tx_ids": ["tx-1", "tx-2"]},
    ]
    return risk_info, motif_info, community_info, behavior_info, motif_findings


def test_build_account_explanation_structure(sample_inputs):
    exp = build_account_explanation("A", *sample_inputs)
    assert exp["account_id"] == "A"
    assert exp["risk_score"] == pytest.approx(0.87)
    assert exp["decision"] == "HARD_FREEZE"
    assert "A" in exp["witness_nodes"]
    assert "tx-1" in exp["witness_transactions"]
    joined = " ".join(exp["evidence"]).lower()
    assert "fan-out" in joined and "community" in joined and "behavior" in joined


def test_build_account_explanation_handles_missing_fields():
    exp = build_account_explanation("Z", {}, {}, {}, {})
    assert exp["risk_score"] == 0.0
    assert exp["decision"] == "PASS"
    assert exp["witness_nodes"] == ["Z"]


def test_export_witness_dot(sample_graph):
    dot1 = export_witness_dot(sample_graph, "A", hops=1)
    assert dot1.startswith("digraph Witness")
    assert '"A" -> "B"' in dot1
    assert '"D"' not in dot1

    dot2 = export_witness_dot(sample_graph, "A", hops=2)
    assert '"D"' in dot2
    assert '"B" -> "D"' in dot2

    dot_missing = export_witness_dot(sample_graph, "MISSING", hops=1)
    assert "MISSING" in dot_missing


def test_export_case_study_markdown(sample_inputs):
    exp_a = build_account_explanation("A", *sample_inputs)
    exp_b = build_account_explanation("B", {"risk_score": 0.2, "decision": "PASS"}, {}, {}, {})
    md = export_case_study_markdown([exp_b, exp_a], top_k=2)
    assert md.startswith("# Forensic Case Study Report")
    assert md.find("Case 1: Account `A`") < md.find("Case 2: Account `B`")
    assert "No explanations" in export_case_study_markdown([], top_k=3)
