# Reproducible Ablation Benchmark Report

Seeds: `[42, 123, 2026]` | Zero Label Leakage Enforced | Train-Only Scaling | Validation PR-AUC Early Stopping

## Elliptic Bitcoin (Full Temporal Graph)

- Metadata: `{'num_nodes': 203769, 'num_edges': 234355, 'num_labeled': 46564, 'train_positives': 2457, 'val_positives': 1005, 'test_positives': 1083, 'split': 'temporal steps 1..27 / 28..34 / 35..49'}`

| Model / Variant | PR-AUC | ROC-AUC | F1 | Precision | Recall | Recall@5% |
|---|---:|---:|---:|---:|---:|---:|
| MLP (Raw Only) | 0.3955 ± 0.0423 | 0.8682 | 0.4540 | 0.3816 | 0.5660 | 0.3955 |
| MLP + Causal Motifs | 0.3902 ± 0.0362 | 0.8685 | 0.4683 | 0.4095 | 0.5531 | 0.4106 |
| GCN + Causal Motifs | 0.3126 ± 0.0275 | 0.8321 | 0.3966 | 0.3093 | 0.5574 | 0.3614 |
| GraphSAGE + Causal Motifs | 0.4411 ± 0.0272 | 0.8725 | 0.4605 | 0.3698 | 0.6100 | 0.4173 |
| GAT + Causal Motifs | 0.3184 ± 0.0295 | 0.8390 | 0.3432 | 0.2359 | 0.6387 | 0.3509 |

## PaySim Real Stream (Steps 1..48)

- Metadata: `{'num_nodes': 453957, 'num_edges': 369058, 'train_positives': 313, 'val_positives': 104, 'test_positives': 163, 'split': 'temporal steps 1..28 / 29..36 / 37..48'}`

| Model / Variant | PR-AUC | ROC-AUC | F1 | Precision | Recall | Recall@5% |
|---|---:|---:|---:|---:|---:|---:|
| MLP (Raw Only) | 0.0026 ± 0.0008 | 0.4987 | 0.0076 | 0.0101 | 0.0061 | 0.1738 |
| MLP + Causal Motifs | 0.0115 ± 0.0049 | 0.7591 | 0.0146 | 0.0132 | 0.0164 | 0.3906 |
| GCN + Causal Motifs | 0.0102 ± 0.0052 | 0.6746 | 0.0358 | 0.0247 | 0.0655 | 0.3313 |
| GraphSAGE + Causal Motifs | 0.0180 ± 0.0083 | 0.7759 | 0.0289 | 0.0253 | 0.0818 | 0.5153 |

## Leakage-Free Synthetic Banking AML (420 accounts, 1,500+ txs)

- Metadata: `{'num_accounts': 420, 'num_transactions': 1576, 'split': '60% train / 20% val / 20% test (stratified account split)'}`

| Model / Variant | PR-AUC | ROC-AUC | F1 | Precision | Recall | Recall@5% |
|---|---:|---:|---:|---:|---:|---:|
| Motif-Only Heuristic | 0.9146 ± 0.0294 | 0.9526 | 0.9444 | 0.9833 | 0.9123 | 0.2632 |
| MLP (Observable Features) | 1.0000 ± 0.0000 | 1.0000 | 0.9829 | 0.9667 | 1.0000 | 0.2632 |
| GCN (Observable Features) | 0.3119 ± 0.0354 | 0.6371 | 0.4016 | 0.3015 | 0.7017 | 0.0877 |
| GraphSAGE (Observable Features) | 0.9991 ± 0.0012 | 0.9997 | 0.9744 | 0.9500 | 1.0000 | 0.2632 |
| GAT (Observable Features) | 0.6262 ± 0.1765 | 0.8581 | 0.5396 | 0.5700 | 0.5263 | 0.1579 |
| Hybrid (Motif+Comm+Beh+GraphSAGE) | 1.0000 ± 0.0000 | 1.0000 | 0.9829 | 0.9667 | 1.0000 | 0.2632 |
