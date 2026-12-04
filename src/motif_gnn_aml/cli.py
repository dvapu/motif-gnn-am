"""Command-line entry point for motif-gnn-aml.

Subcommands:
    python -m motif_gnn_aml.cli synthetic --arch res_graphsage --seed 42
    python -m motif_gnn_aml.cli audit --seeds 42 123
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import sys
from typing import Sequence

import numpy as np

from motif_gnn_aml import __version__, config
from motif_gnn_aml.behavior import compute_all_behavior_scores
from motif_gnn_aml.community import run_louvain
from motif_gnn_aml.datasets import generate_leakage_free_synthetic
from motif_gnn_aml.features import extract_node_features, scale_features_by_train_mask
from motif_gnn_aml.graph_builder import build_transaction_graph
from motif_gnn_aml.motif_mining import (
    aggregate_motif_scores,
    detect_cycles,
    detect_fan_in,
    detect_fan_out,
    detect_pass_through,
)
from motif_gnn_aml.pipeline import make_stratified_masks, run_account_pipeline

SUPPORTED_ARCHS = ("mlp", "gcn", "graphsage", "res_graphsage", "gat")


@dataclass(frozen=True)
class AuditCheck:
    name: str
    passed: bool
    detail: str


def _cmd_synthetic(args: argparse.Namespace) -> int:
    accounts_df, transactions_df = generate_leakage_free_synthetic(
        num_accounts=args.accounts,
        num_normal_tx=args.normal_tx,
        seed=args.seed,
    )
    res = run_account_pipeline(
        accounts_df=accounts_df,
        transactions_df=transactions_df,
        arch=args.arch,
        seed=args.seed,
    )

    payload = {
        "arch": args.arch,
        "seed": args.seed,
        "graph_summary": res["graph_summary"],
        "gnn_details": res["gnn_details"],
        "test_metrics": res["test_metrics"],
    }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"arch={args.arch} seed={args.seed}")
    print(f"Nodes: {res['graph_summary']['num_nodes']}  Edges: {res['graph_summary']['num_edges']}")
    for variant, metrics in res["test_metrics"].items():
        print(
            f"  {variant:<18} PR-AUC {metrics['pr_auc']:.4f}  "
            f"ROC-AUC {metrics['roc_auc']:.4f}  F1 {metrics['f1']:.4f}  "
            f"R@5% {metrics['recall_at_5pct']:.4f}"
        )
    return 0


def _run_seed_audit(seed: int) -> list[AuditCheck]:
    accounts_df, tx_df = generate_leakage_free_synthetic(
        num_accounts=160, num_normal_tx=400, seed=seed
    )

    no_leaked_cols = (
        "baseline_risk" not in accounts_df.columns
        and "account_type" not in accounts_df.columns
    )
    checks = [
        AuditCheck(
            "schema/no-leaked-columns",
            no_leaked_cols,
            "absent baseline_risk and account_type columns",
        )
    ]

    def _extract(df_tx):
        g = build_transaction_graph(accounts_df, df_tx)
        m = aggregate_motif_scores(
            g, detect_fan_out(g), detect_fan_in(g), detect_pass_through(g), detect_cycles(g)
        )
        c = run_louvain(g, m, seed=seed)
        b = compute_all_behavior_scores(df_tx, accounts_df)
        _, x_raw, y_arr, _ = extract_node_features(g, accounts_df, df_tx, m, c, b)
        return x_raw, y_arr

    x1, y1 = _extract(tx_df)
    tx_flipped = tx_df.copy()
    tx_flipped["is_suspicious"] = ~tx_flipped["is_suspicious"].astype(bool)
    x2, _ = _extract(tx_flipped)
    max_diff = float(np.max(np.abs(x1 - x2)))
    checks.append(
        AuditCheck(
            "features/label-invariance",
            max_diff < 1e-7,
            f"max|X - X_flipped|={max_diff:.2e}",
        )
    )

    train_mask, val_mask, test_mask = make_stratified_masks(y1, seed=seed)
    overlap = int(np.sum(train_mask & val_mask) + np.sum(train_mask & test_mask) + np.sum(val_mask & test_mask))
    checks.append(
        AuditCheck(
            "masks/disjoint",
            overlap == 0 and int(np.sum(train_mask | val_mask | test_mask)) == len(y1),
            f"overlap={overlap}, total={len(y1)}",
        )
    )

    x_mut = x1.copy()
    x_mut[~train_mask] += 5000.0
    _, scaler_orig = scale_features_by_train_mask(x1, train_mask)
    _, scaler_mut = scale_features_by_train_mask(x_mut, train_mask)
    mean_drift = float(np.max(np.abs(scaler_orig.mean_ - scaler_mut.mean_)))
    scale_drift = float(np.max(np.abs(scaler_orig.scale_ - scaler_mut.scale_)))
    checks.append(
        AuditCheck(
            "scaling/train-only-fit",
            mean_drift < 1e-6 and scale_drift < 1e-6,
            f"mean_drift={mean_drift:.2e}, scale_drift={scale_drift:.2e}",
        )
    )
    return checks


def _cmd_audit(args: argparse.Namespace) -> int:
    reports = []
    failures = 0
    for seed in args.seeds:
        checks = _run_seed_audit(seed)
        failures += sum(1 for c in checks if not c.passed)
        reports.append({"seed": seed, "checks": [asdict(c) for c in checks]})

    if args.json:
        print(json.dumps({"reports": reports, "failures": failures}, indent=2))
        return 0 if failures == 0 else 1

    print(f"motif-gnn-am audit (seeds: {', '.join(str(r['seed']) for r in reports)})")
    for rep in reports:
        print(f"seed={rep['seed']}")
        for chk in rep["checks"]:
            tag = "PASS" if chk["passed"] else "FAIL"
            print(f"  [{tag}] {chk['name']:<28} {chk['detail']}")
    total = sum(len(r["checks"]) for r in reports)
    print(f"{total - failures}/{total} checks passed.")
    return 0 if failures == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="motif-gnn-aml",
        description="Temporal motif mining and GNN benchmarks for anti-money laundering.",
    )
    parser.add_argument("--version", action="version", version=f"motif-gnn-aml {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_syn = sub.add_parser("synthetic", help="Train a model on the synthetic graph and print metrics.")
    p_syn.add_argument(
        "--arch",
        choices=SUPPORTED_ARCHS,
        default="graphsage",
        help="model architecture (mlp, gcn, graphsage, res_graphsage, gat)",
    )
    p_syn.add_argument("--seed", type=int, default=config.RANDOM_SEED, help="random seed")
    p_syn.add_argument("--accounts", type=int, default=420, help="number of synthetic accounts")
    p_syn.add_argument("--normal-tx", type=int, default=1500, help="number of normal transactions")
    p_syn.add_argument("--json", action="store_true", help="print output as JSON")
    p_syn.set_defaults(func=_cmd_synthetic)

    p_aud = sub.add_parser("audit", help="Run split-isolation and label-invariance checks.")
    p_aud.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(config.BENCHMARK_SEEDS),
        help="random seeds to check",
    )
    p_aud.add_argument("--json", action="store_true", help="print output as JSON")
    p_aud.set_defaults(func=_cmd_audit)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
