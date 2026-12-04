# motif-gnn-am

[![CI](https://github.com/dvapu/motif-gnn-am/actions/workflows/ci.yml/badge.svg)](https://github.com/dvapu/motif-gnn-am/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0009--5806--7826-a6ce39.svg)](https://orcid.org/0009-0009-5806-7826)

A small research repo for anti-money-laundering (AML) detection on transaction graphs. The idea is simple: instead of feeding a GNN only raw node features, we mine a handful of causal motifs (short directed patterns like fan-in, fan-out, pass-through) and add them as extra features. Then we compare MLP, GCN, GAT, and GraphSAGE on top of those features across three datasets.

This started as a graph mining course project at HUIT and grew into something I could actually run end to end. It is not a production system. Everything here runs on CPU in a few minutes per seed, which was the point.

Author: Dang Van Anh Phu, Ho Chi Minh City University of Industry and Trade (HUIT).
ORCID: [0009-0009-5806-7826](https://orcid.org/0009-0009-5806-7826)
Google Scholar: https://scholar.google.com/citations?user=1usAdekAAAAJ

## What is in here

The package is `motif-gnn-aml` (v0.2.0), MIT licensed. It ships:

- `config.py`, `datasets.py`, `pipeline.py`, `cli.py` for loading data and running experiments
- `graph_builder.py` and `motif_mining.py` for turning a transaction log into a directed graph and counting causal motifs
- `community.py` and `behavior.py` for community-level and per-account behavior features
- `features.py` for assembling the final feature matrix
- `models.py` with `MLPBaseline`, `PurePyTorchGCN`, `PyGGCN`, `PyGGraphSAGE`, `ResidualGraphSAGE`, `PyGGAT`, and `FocalCrossEntropyLoss`
- `scoring.py` and `evaluation.py` for PR-AUC, ROC-AUC, F1, Recall@K, Lift@K, ECE, Brier, bootstrap CI, and paired bootstrap p-values
- `explainability.py` with `build_account_explanation`, `export_witness_dot`, and `export_case_study_markdown`

## Install

```bash
git clone https://github.com/dvapu/motif-gnn-am
cd motif-gnn-am
pip install -e .
```

Python 3.10 or newer. No GPU required.

## Quick start

Run the audit across two seeds:

```bash
python -m motif_gnn_aml.cli audit --seeds 42 123
```

Run the synthetic benchmark with the residual GraphSAGE model:

```bash
python -m motif_gnn_aml.cli synthetic --arch res_graphsage --seed 42
```

Reproduce the full ablation tables below:

```bash
python scripts/run_ablation.py
```

## Data and splits

All three datasets use chronological or stratified splits, and scaling is fit on the training split only. I want to be honest about one thing: an earlier version of this code had a label leak. The split was built after feature scaling and a couple of derived columns (`baseline_risk` among them) were computed on the full frame, so the model was quietly seeing test-set statistics. I caught it while comparing PR-AUC against a dumb baseline and rebuilt the split from scratch. The numbers below are from the clean version. If you fork this and change the pipeline, please re-check the split before trusting anything.

**Elliptic Bitcoin.** 203,769 nodes and 234,355 causal edges. Train steps 1..27 (2,457 illicit), val 28..34 (1,005 illicit), test 35..49 (1,083 illicit). Seeds 42, 123, 2026.

| Model | PR-AUC | ROC-AUC | F1 | Prec | Rec | R@5% |
|---|---|---|---|---|---|---|
| MLP (Raw 165) | 0.3955 ± 0.0423 | 0.8682 | 0.4540 | 0.3816 | 0.5660 | 0.3955 |
| MLP + 6 Causal Motifs | 0.3902 ± 0.0362 | 0.8685 | 0.4683 | 0.4095 | 0.5531 | 0.4106 |
| GCN + Causal Motifs | 0.3126 ± 0.0275 | 0.8321 | 0.3966 | 0.3093 | 0.5574 | 0.3614 |
| GAT + Causal Motifs | 0.3184 ± 0.0295 | 0.8390 | 0.3432 | 0.2359 | 0.6387 | 0.3509 |
| GraphSAGE + Causal Motifs | 0.4411 ± 0.0272 | 0.8725 | 0.4605 | 0.3698 | 0.6100 | 0.4173 |

**PaySim real stream.** Steps 1..48, TRANSFER and CASH_OUT only, 453,957 transactions and 369,058 causal edges. Balance columns are excluded because they trivially encode the label. Train 1..28 (313 frauds), val 29..36 (104), test 37..48 (163).

| Model | PR-AUC | ROC-AUC | F1 | Prec | Rec | R@5% |
|---|---|---|---|---|---|---|
| MLP (Intrinsic only) | 0.0026 ± 0.0008 | 0.4987 | 0.0076 | 0.0101 | 0.0061 | 0.1738 |
| MLP + Causal Motifs | 0.0115 ± 0.0049 | 0.7591 | 0.0146 | 0.0132 | 0.0164 | 0.3906 |
| GCN + Causal Motifs | 0.0102 ± 0.0052 | 0.6746 | 0.0358 | 0.0247 | 0.0655 | 0.3313 |
| GraphSAGE + Causal Motifs | 0.0180 ± 0.0083 | 0.7759 | 0.0289 | 0.0253 | 0.0818 | 0.5153 |

**Synthetic banking AML.** 420 accounts and 1,576 transactions, 60/20/20 stratified split.

| Model | PR-AUC | ROC-AUC | F1 | Prec | Rec |
|---|---|---|---|---|---|
| Motif-Only | 0.9146 ± 0.0294 | 0.9526 | 0.9444 | 0.9833 | 0.9123 |
| GCN | 0.3119 ± 0.0354 | 0.6371 | 0.4016 | 0.3015 | 0.7017 |
| GAT | 0.6262 ± 0.1765 | 0.8581 | 0.5396 | 0.5700 | 0.5263 |
| GraphSAGE | 0.9991 ± 0.0012 | 0.9997 | 0.9744 | 0.9500 | 1.0000 |
| Hybrid (Motif+Comm+Beh+GraphSAGE) | 1.0000 ± 0.0000 | 1.0000 | 0.9829 | 0.9667 | 1.0000 |

## Some notes on the results

The synthetic set is easy and the numbers there should not be read as a claim about real banking data. GraphSAGE and the hybrid model basically saturate it, and the motif-only model already gets PR-AUC 0.9146. That is fine for a sanity check but not much more.

On Elliptic, GraphSAGE with motifs is the best of the four GNNs at PR-AUC 0.4411, and it beats the raw MLP baseline by a small margin. GCN and GAT both underperform the MLP here. My read is that GCN smooths out rare illicit nodes because they are surrounded by licit neighbors, and GAT's attention does not help much when the positive class is this sparse. GraphSAGE keeps self-features separate from the neighborhood aggregation, which seems to matter.

On PaySim, the raw MLP is basically a coin flip (ROC-AUC 0.4987). Adding motifs lifts it to 0.7591, and GraphSAGE with motifs gets 0.7759. The absolute PR-AUC numbers are low because PaySim fraud is around 0.11% of transactions, but the relative jump from intrinsic-only to motif-augmented features is the interesting part. Recall@5% goes from 0.1738 to 0.5153 for GraphSAGE, which is the number I would actually quote.

## Repo layout

Top level has `src/motif_gnn_aml/` for the package, `scripts/run_ablation.py` for the benchmark driver, `tests/` for pytest, and `CITATION.cff` for citation metadata. No nested tree, just those four things.

## Tests

```bash
pytest
```

22 of 22 tests pass on the current commit. The suite covers graph construction, motif counting, feature assembly, model forward passes, metric implementations, and the explainability exporters. It does not cover the ablation script end to end, so if you change the data loaders, run the CLI commands above manually.

## Citation

If you use this code, please cite it via the metadata in [`CITATION.cff`](CITATION.cff). The short form:

```bibtex
@software{dang_motif_gnn_am_2026,
  author = {Dang, Van Anh Phu},
  title = {motif-gnn-am: Causal Motif Features for Graph-Based AML Detection},
  year = {2026},
  url = {https://github.com/dvapu/motif-gnn-am},
  orcid = {0009-0009-5806-7826}
}
```

## License

MIT. See `LICENSE`.

## Contact

Open an issue on GitHub or email me through HUIT. I am a student, so replies may take a few days.
