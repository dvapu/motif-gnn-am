# Motif-GNN-AML: Leakage-Free Temporal Graph Motif Mining & GNN Benchmark for Financial Forensics

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/dvapu/motif-gnn-am/actions/workflows/ci.yml/badge.svg)](https://github.com/dvapu/motif-gnn-am/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0009--5806--7826-a6ce39.svg)](https://orcid.org/0009-0009-5806-7826)

**Author:** Dang Van Anh Phu ([ORCID: 0009-0009-5806-7826](https://orcid.org/0009-0009-5806-7826))  
**Affiliation:** Ho Chi Minh City University of Industry and Trade (HUIT) — Non-Commercial Academic Research  

---

## 1. Research Motivation & Problem Statement

Financial forensics and Anti-Money Laundering (AML) face severe class imbalance (< 0.2%–2% illicit activity), adversarial topology shifts over time, and heterophilic transaction neighborhoods where illicit mule accounts deliberately transact with legitimate hubs.

Empirical audits of prototype AML pipelines frequently uncover three methodological pitfalls that inflate reported metrics:
1. **Feature & Attribute Leakage:** Auxiliary attributes (e.g., risk priors or simulator balance-accounting columns) inadvertently encode ground-truth labels.
2. **Statistical & Temporal Leakage:** Fitting normalization scalers across all nodes, evaluating mixed train/test sets, or allowing future edges to pass messages backward to past time steps.
3. **Isotropic Over-Smoothing:** Standard symmetric `GCN` aggregation dilutes rare illicit signals when illicit nodes connect to high-degree legitimate counterparties.

**Motif-GNN-AML** provides a strictly leakage-free, reproducible benchmark combining **causal temporal graph motif mining**, **chronological behavioral profiling**, **Louvain community propagation**, and **split-isolated Graph Neural Networks** (`MLP`, `GCN`, `GraphSAGE`, `GAT`).

---

## 2. Architecture & Methodology

```text
Chronological Transaction Stream (t_1 <= t_2 <= ... <= t_N)
        │
        ├──▶ [1] Causal Structural & Temporal Motifs (src/motif_gnn_aml/motif_mining.py)
        │        • Fan-Out / Fan-In (two-pointer temporal sliding window)
        │        • Rapid Pass-Through (O(N log N) sorted temporal pairing)
        │        • Bounded Temporal Cycles & VF2 Subgraph Isomorphism
        │
        ├──▶ [2] Louvain Community Propagation (src/motif_gnn_aml/community.py)
        │        • Undirected modularity optimization over transaction topology
        │
        ├──▶ [3] Causal Behavioral Profiling (src/motif_gnn_aml/behavior.py)
        │        • Rolling historical baselines strictly from transactions < t
        │
        ├──▶ [4] Split-Isolated GNN & Baselines (src/motif_gnn_aml/models.py)
        │        • Train-only StandardScaler (features.py)
        │        • Validation PR-AUC early stopping (MLP, GCN, GraphSAGE, ResidualGraphSAGE, GAT)
        │        • Optional FocalCrossEntropyLoss for extreme class imbalance
        │        • Strict hold-out eval, bootstrap CIs & calibration (evaluation.py)
        │
        └──▶ [5] Subgraph Explainability & Witness Export (src/motif_gnn_aml/explainability.py)
                 • Forensic evidence synthesis, Graphviz DOT & Markdown case-study reports
```

---

## 3. Reproducible Benchmark Results

All experiments below were executed across 3 random seeds (`[42, 123, 2026]`) with **zero label leakage**, **train-only feature scaling**, **validation PR-AUC checkpoint selection**, and **strictly held-out future temporal test splits**. Full raw logs and JSON outputs are stored in [`results/benchmarks/`](results/benchmarks/ablation_report.md).

### 3.1 Elliptic Bitcoin Full Temporal Graph (203,769 nodes, 234,355 causal edges)
- **Split:** Standard temporal split — Train: steps `1..27` (`2,457` illicit), Val: steps `28..34` (`1,005` illicit), Test: steps `35..49` (`1,083` illicit). Unlabeled (`unknown`) nodes remain in the graph for structural propagation only.

| Model / Variant | PR-AUC | ROC-AUC | F1 | Precision | Recall | Recall@5% |
|---|---:|---:|---:|---:|---:|---:|
| MLP (Raw 165 Features Only) | 0.3955 ± 0.0423 | 0.8682 | 0.4540 | 0.3816 | 0.5660 | 0.3955 |
| MLP + 6 Causal Motif Features | 0.3902 ± 0.0362 | 0.8685 | **0.4683** | **0.4095** | 0.5531 | 0.4106 |
| GCN + Causal Motifs | 0.3126 ± 0.0275 | 0.8321 | 0.3966 | 0.3093 | 0.5574 | 0.3614 |
| GAT + Causal Motifs | 0.3184 ± 0.0295 | 0.8390 | 0.3432 | 0.2359 | **0.6387** | 0.3509 |
| **GraphSAGE + Causal Motifs** | **0.4411 ± 0.0272** | **0.8725** | 0.4605 | 0.3698 | 0.6100 | **0.4173** |

*Key finding:* Inductive ego+neighbor concatenation in `GraphSAGE` combined with causal structural motifs outperforms raw `MLP` by **+4.56 pp PR-AUC** and avoids the over-smoothing degradation seen in `GCN` (`0.3126`) and `GAT` (`0.3184`).

### 3.2 PaySim Real Temporal Stream (Steps 1–48, 453,957 transactions, 369,058 causal edges)
- **Protocol:** `TRANSFER` + `CASH_OUT` stream (`580` frauds total; ~0.11% test prevalence). Simulator balance-error columns (`oldbalanceOrg`, `newbalanceOrig`, etc.) are **explicitly excluded** to test pure intrinsic + causal graph signal.
- **Split:** Chronological — Train: steps `1..28` (`313` frauds), Val: steps `29..36` (`104` frauds), Test: steps `37..48` (`163` frauds).

| Model / Variant | PR-AUC | ROC-AUC | F1 | Precision | Recall | Recall@5% |
|---|---:|---:|---:|---:|---:|---:|
| MLP (Intrinsic Features Only) | 0.0026 ± 0.0008 | 0.4987 | 0.0076 | 0.0101 | 0.0061 | 0.1738 |
| MLP + Causal Graph Motifs | 0.0115 ± 0.0049 | 0.7591 | 0.0146 | 0.0132 | 0.0164 | 0.3906 |
| GCN + Causal Graph Motifs | 0.0102 ± 0.0052 | 0.6746 | **0.0358** | 0.0247 | 0.0655 | 0.3313 |
| **GraphSAGE + Causal Graph Motifs** | **0.0180 ± 0.0083** | **0.7759** | 0.0289 | **0.0253** | **0.0818** | **0.5153** |

*Key finding:* Without simulator balance shortcuts, intrinsic transaction features alone perform at chance (`ROC-AUC 0.4987`), whereas causal motif features (`dest_in_degree`, `1h_burst`, `relay_indicator`) plus `GraphSAGE` message passing raise PR-AUC **6.9×** (`0.0026 → 0.0180`), `ROC-AUC` to **`0.7759`**, and capture **51.53%** of future frauds within the top 5% alerts.

### 3.3 Controlled Synthetic Banking AML Benchmark (420 accounts, 1,576 transactions)
- **Split:** `60% train / 20% val / 20% test` stratified account split with all `baseline_risk` and `account_type` leakage removed (`tests/test_leakage_audit.py`).

| Model / Variant | PR-AUC | ROC-AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Motif-Only Heuristic | 0.9146 ± 0.0294 | 0.9526 | 0.9444 | **0.9833** | 0.9123 |
| GCN (Observable Features) | 0.3119 ± 0.0354 | 0.6371 | 0.4016 | 0.3015 | 0.7017 |
| GAT (Observable Features) | 0.6262 ± 0.1765 | 0.8581 | 0.5396 | 0.5700 | 0.5263 |
| GraphSAGE (Observable Features) | 0.9991 ± 0.0012 | 0.9997 | 0.9744 | 0.9500 | **1.0000** |
| **Hybrid (Motif + Comm + Beh + GraphSAGE)** | **1.0000 ± 0.0000** | **1.0000** | **0.9829** | 0.9667 | **1.0000** |

---

## 4. Quickstart & Automated Leakage Audit

```bash
# Install dependencies (Python 3.10+ with PyTorch & PyTorch Geometric)
pip install -r requirements.txt
pip install -e .

# Run full test suite including automated zero-leakage & causal audit tests
pytest tests/ -v

# Run CLI zero-leakage audit or synthetic benchmark
python -m motif_gnn_aml.cli audit --seeds 42 123
python -m motif_gnn_aml.cli synthetic --arch res_graphsage --seed 42

# Reproduce multi-seed ablation benchmarks
# (Set AML_DATA_ROOT to directory containing elliptic_bitcoin_dataset/ and paysim_dataset/)
python scripts/run_ablation.py
```

Citation metadata is provided in [`CITATION.cff`](CITATION.cff).

---

## 5. 6–12 Month Research Roadmap

1. **Continuous-Time Dynamic Graph Learning:** Extend static snapshot `GraphSAGE` to temporal message-passing architectures (`TGN` / `TGAT` with time-encoding kernels) for streaming transaction graphs.
2. **Multi-Benchmark Cross-Domain Generalization:** Incorporate full-scale `DGraph-Fin` and `IBM AMLSim` cohorts to quantify zero-shot transferability of structural motif features across banking, mobile money, and crypto-asset networks.
3. **Explainable Subgraph Attribution & Open-Source Release:** Pair model risk scores with verifiable causal motif subgraphs (`Fan-Out`, `Fan-In`, `Rapid Pass-Through`, `Cycle`) and publish the reproducible benchmark package alongside an academic preprint.
