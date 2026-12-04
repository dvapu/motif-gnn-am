"""Reproducible multi-seed ablation benchmark across Elliptic Bitcoin, PaySim, and Synthetic AML.

Usage:
    python scripts/run_ablation.py
"""

import json
import os
import time
import numpy as np

from motif_gnn_aml.config import BENCHMARK_SEEDS, DATA_ROOT, RESULTS_DIR
from motif_gnn_aml.datasets import (
    generate_leakage_free_synthetic,
    load_elliptic_bitcoin,
    load_paysim_temporal,
)
from motif_gnn_aml.evaluation import evaluate_predictions, find_best_f1_threshold
from motif_gnn_aml.features import scale_features_by_train_mask
from motif_gnn_aml.models import train_and_evaluate_model
from motif_gnn_aml.pipeline import run_account_pipeline


def _summarize_runs(runs: list[dict]) -> dict:
    keys = ["pr_auc", "roc_auc", "f1", "precision", "recall", "recall_at_1pct", "recall_at_5pct"]
    summary = {}
    for k in keys:
        vals = [r[k] for r in runs]
        summary[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
        }
    return summary


def _run_graph_benchmark_ablation(
    benchmark,
    seeds: list[int],
    epochs: int = 75,
    hidden_dim: int = 64,
    lr: float = 0.01,
    val_every: int = 5,
    include_gat: bool = True,
) -> dict:
    """Run multi-seed ablation comparing raw vs motif-augmented features and GNN architectures."""
    all_idx = list(range(benchmark.x_raw.shape[1]))
    motif_set = set(benchmark.motif_feature_indices)
    raw_only_idx = [i for i in all_idx if i not in motif_set]

    configs = [
        ("MLP (Raw Only)", "mlp", raw_only_idx),
        ("MLP + Causal Motifs", "mlp", all_idx),
        ("GCN + Causal Motifs", "gcn", all_idx),
        ("GraphSAGE + Causal Motifs", "graphsage", all_idx),
    ]
    if include_gat:
        configs.append(("GAT + Causal Motifs", "gat", all_idx))

    model_results = {}
    for label, arch, col_idx in configs:
        x_sub = benchmark.x_raw[:, col_idx]
        x_scaled, _ = scale_features_by_train_mask(x_sub, benchmark.train_mask)
        edge_idx = (
            np.empty((2, 0), dtype=np.int64)
            if arch == "mlp"
            else benchmark.edge_index
        )

        seed_runs = []
        t0 = time.time()
        for seed in seeds:
            probs, details = train_and_evaluate_model(
                x_scaled=x_scaled,
                y=benchmark.y,
                edge_index=edge_idx,
                train_mask=benchmark.train_mask,
                val_mask=benchmark.val_mask,
                arch=arch,
                hidden_dim=hidden_dim,
                epochs=epochs,
                lr=lr,
                val_every=val_every,
                seed=seed,
            )
            thresh = find_best_f1_threshold(benchmark.y[benchmark.val_mask], probs[benchmark.val_mask])
            test_eval = evaluate_predictions(benchmark.y[benchmark.test_mask], probs[benchmark.test_mask], threshold=thresh)
            test_eval["best_epoch"] = details["best_epoch"]
            seed_runs.append(test_eval)

        elapsed = round(time.time() - t0, 2)
        model_results[label] = {
            "summary": _summarize_runs(seed_runs),
            "runs": seed_runs,
            "elapsed_seconds": elapsed,
        }
        s = model_results[label]["summary"]
        print(
            f"  [{benchmark.name}] {label:<26} | "
            f"PR-AUC: {s['pr_auc']['mean']:.4f}+/-{s['pr_auc']['std']:.4f} | "
            f"ROC-AUC: {s['roc_auc']['mean']:.4f} | "
            f"F1: {s['f1']['mean']:.4f} | "
            f"R@5%: {s['recall_at_5pct']['mean']:.4f} ({elapsed}s)"
        )

    return {
        "dataset": benchmark.name,
        "metadata": benchmark.metadata,
        "models": model_results,
    }


def _run_synthetic_ablation(seeds: list[int]) -> dict:
    """Run controlled ablation on the leakage-free 7-stage synthetic banking AML graph."""
    accounts_df, transactions_df = generate_leakage_free_synthetic(seed=42)
    buckets: dict[str, list[dict]] = {
        "Motif-Only Heuristic": [],
        "MLP (Observable Features)": [],
        "GCN (Observable Features)": [],
        "GraphSAGE (Observable Features)": [],
        "GAT (Observable Features)": [],
        "Hybrid (Motif+Comm+Beh+GraphSAGE)": [],
    }

    for seed in seeds:
        res_mlp = run_account_pipeline(accounts_df, transactions_df, arch="mlp", seed=seed)
        res_gcn = run_account_pipeline(accounts_df, transactions_df, arch="gcn", seed=seed)
        res_sage = run_account_pipeline(accounts_df, transactions_df, arch="graphsage", seed=seed)
        res_gat = run_account_pipeline(accounts_df, transactions_df, arch="gat", seed=seed)

        buckets["Motif-Only Heuristic"].append(res_sage["test_metrics"]["motif_only"])
        buckets["MLP (Observable Features)"].append(res_mlp["test_metrics"]["gnn_only"])
        buckets["GCN (Observable Features)"].append(res_gcn["test_metrics"]["gnn_only"])
        buckets["GraphSAGE (Observable Features)"].append(res_sage["test_metrics"]["gnn_only"])
        buckets["GAT (Observable Features)"].append(res_gat["test_metrics"]["gnn_only"])
        buckets["Hybrid (Motif+Comm+Beh+GraphSAGE)"].append(res_sage["test_metrics"]["hybrid_val_tuned"])

    model_results = {}
    for label, runs in buckets.items():
        summary = _summarize_runs(runs)
        model_results[label] = {"summary": summary, "runs": runs}
        print(
            f"  [Synthetic Banking AML] {label:<34} | "
            f"PR-AUC: {summary['pr_auc']['mean']:.4f}+/-{summary['pr_auc']['std']:.4f} | "
            f"F1: {summary['f1']['mean']:.4f}"
        )

    return {
        "dataset": "Leakage-Free Synthetic Banking AML (420 accounts, 1,500+ txs)",
        "metadata": {
            "num_accounts": len(accounts_df),
            "num_transactions": len(transactions_df),
            "split": "60% train / 20% val / 20% test (stratified account split)",
        },
        "models": model_results,
    }


def _render_markdown_report(report: dict) -> str:
    lines = [
        "# Reproducible Ablation Benchmark Report",
        "",
        f"Seeds: `{report['seeds']}` | Zero Label Leakage Enforced | Train-Only Scaling | Validation PR-AUC Early Stopping",
        "",
    ]
    for section_key in ("elliptic", "paysim", "synthetic"):
        if section_key not in report:
            continue
        sec = report[section_key]
        lines.append(f"## {sec['dataset']}")
        lines.append("")
        lines.append(f"- Metadata: `{sec['metadata']}`")
        lines.append("")
        lines.append("| Model / Variant | PR-AUC | ROC-AUC | F1 | Precision | Recall | Recall@5% |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for m_name, m_data in sec["models"].items():
            s = m_data["summary"]
            lines.append(
                f"| {m_name} | "
                f"{s['pr_auc']['mean']:.4f} ± {s['pr_auc']['std']:.4f} | "
                f"{s['roc_auc']['mean']:.4f} | "
                f"{s['f1']['mean']:.4f} | "
                f"{s['precision']['mean']:.4f} | "
                f"{s['recall']['mean']:.4f} | "
                f"{s['recall_at_5pct']['mean']:.4f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    seeds = BENCHMARK_SEEDS
    report = {"seeds": seeds}

    json_path = os.path.join(RESULTS_DIR, "ablation_summary.json")
    md_path = os.path.join(RESULTS_DIR, "ablation_report.md")

    def _flush():
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(_render_markdown_report(report))

    print("=== [1/3] Synthetic Banking AML (Leakage-Free 7-Stage Pipeline) ===")
    report["synthetic"] = _run_synthetic_ablation(seeds)
    _flush()

    elliptic_dir = os.path.join(DATA_ROOT, "elliptic_bitcoin_dataset")
    if os.path.exists(os.path.join(elliptic_dir, "elliptic_txs_features.csv")):
        print("\n=== [2/3] Elliptic Bitcoin Full Temporal Graph (203k nodes) ===")
        elliptic = load_elliptic_bitcoin(DATA_ROOT)
        report["elliptic"] = _run_graph_benchmark_ablation(
            elliptic, seeds=seeds, epochs=75, hidden_dim=64, lr=0.01, val_every=5, include_gat=True
        )
        _flush()
    else:
        print("\n[Skip] Elliptic Bitcoin raw files not found under DATA_ROOT.")

    paysim_file = os.path.join(DATA_ROOT, "paysim_dataset", "PS_20174392719_1491204439457_log.csv")
    if os.path.exists(paysim_file):
        print("\n=== [3/3] PaySim Real Temporal Stream (Steps 1..48, 453k txs) ===")
        paysim = load_paysim_temporal(DATA_ROOT, max_step=48)
        report["paysim"] = _run_graph_benchmark_ablation(
            paysim, seeds=seeds, epochs=50, hidden_dim=32, lr=0.01, val_every=10, include_gat=False
        )
        _flush()
    else:
        print("\n[Skip] PaySim raw CSV not found under DATA_ROOT.")

    print(f"\nSaved benchmark artifacts to {json_path} and {md_path}")


if __name__ == "__main__":
    main()
