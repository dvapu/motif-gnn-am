"""Real-world and controlled benchmark dataset loaders with strict temporal splits.

All loaders guarantee:
1. Zero ground-truth label leakage into node/edge features.
2. Strict chronological train / validation / test isolation.
3. No synthetic oversampling on validation or test splits.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
import math
import os
import random

import numpy as np
import pandas as pd

from motif_gnn_aml.config import DATA_ROOT, RANDOM_SEED


@dataclass
class GraphBenchmarkData:
    """Standardized graph benchmark container for tabular, GNN, and hybrid models."""

    name: str
    x_raw: np.ndarray
    feature_names: list[str]
    y: np.ndarray
    edge_index: np.ndarray
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray
    motif_feature_indices: list[int]
    metadata: dict


def load_elliptic_bitcoin(
    data_root: str = DATA_ROOT,
    train_end_step: int = 27,
    val_end_step: int = 34,
) -> GraphBenchmarkData:
    """Load the full Elliptic Bitcoin transaction graph with Weber et al. temporal split.

    Nodes: 203,769 Bitcoin transactions across 49 discrete time steps.
    Edges: 234,355 directed payment flows.
    Split:
      - Train: labeled transactions in steps 1..27
      - Val:   labeled transactions in steps 28..34
      - Test:  labeled transactions in steps 35..49
    Unlabeled ('unknown') transactions remain in the graph for structural message passing
    but are excluded from supervised loss and evaluation masks.
    """
    elliptic_dir = os.path.join(data_root, "elliptic_bitcoin_dataset")
    feat_path = os.path.join(elliptic_dir, "elliptic_txs_features.csv")
    edge_path = os.path.join(elliptic_dir, "elliptic_txs_edgelist.csv")
    cls_path = os.path.join(elliptic_dir, "elliptic_txs_classes.csv")

    for p in (feat_path, edge_path, cls_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing Elliptic dataset file: {p}")

    feat_df = pd.read_csv(feat_path, header=None)
    tx_ids = feat_df.iloc[:, 0].astype(str).tolist()
    steps = feat_df.iloc[:, 1].to_numpy(dtype=np.int64)
    raw_x = feat_df.iloc[:, 2:].to_numpy(dtype=np.float32)

    id_to_idx = {tid: i for i, tid in enumerate(tx_ids)}
    num_nodes = len(tx_ids)

    cls_df = pd.read_csv(cls_path, dtype={"txId": str, "class": str})
    cls_map = dict(zip(cls_df["txId"], cls_df["class"]))

    y = np.full(num_nodes, -1, dtype=np.int64)
    for i, tid in enumerate(tx_ids):
        c = cls_map.get(tid, "unknown")
        if c == "1":
            y[i] = 1
        elif c == "2":
            y[i] = 0

    edge_df = pd.read_csv(edge_path, dtype={"txId1": str, "txId2": str})
    src_idx = edge_df["txId1"].map(id_to_idx)
    dst_idx = edge_df["txId2"].map(id_to_idx)
    valid_edges = src_idx.notna() & dst_idx.notna()
    src_arr = src_idx[valid_edges].to_numpy(dtype=np.int64)
    dst_arr = dst_idx[valid_edges].to_numpy(dtype=np.int64)

    # Enforce strictly causal edges (u -> v only if step[u] <= step[v])
    causal_edge_mask = steps[src_arr] <= steps[dst_arr]
    src_arr = src_arr[causal_edge_mask]
    dst_arr = dst_arr[causal_edge_mask]
    edge_index = np.vstack([src_arr, dst_arr])

    # Compute causal structural & motif features from graph topology up to node step
    in_deg = np.bincount(dst_arr, minlength=num_nodes).astype(np.float32)
    out_deg = np.bincount(src_arr, minlength=num_nodes).astype(np.float32)
    log_in = np.log1p(in_deg)
    log_out = np.log1p(out_deg)
    pass_through_signal = np.log1p(np.minimum(in_deg, out_deg))
    fan_in_ratio = log_in / (1.0 + log_out)

    nbr_in_sum = np.zeros(num_nodes, dtype=np.float32)
    np.add.at(nbr_in_sum, dst_arr, in_deg[src_arr])
    nbr_out_sum = np.zeros(num_nodes, dtype=np.float32)
    np.add.at(nbr_out_sum, src_arr, out_deg[dst_arr])

    motif_feats = np.column_stack([
        log_in,
        log_out,
        pass_through_signal,
        fan_in_ratio,
        np.log1p(nbr_in_sum),
        np.log1p(nbr_out_sum),
    ]).astype(np.float32)

    x_full = np.hstack([raw_x, motif_feats])
    raw_names = [f"tx_feat_{i}" for i in range(raw_x.shape[1])]
    motif_names = [
        "causal_log_in_deg",
        "causal_log_out_deg",
        "causal_pass_through_strength",
        "causal_fan_in_ratio",
        "causal_2hop_in_deg",
        "causal_2hop_out_deg",
    ]
    feature_names = raw_names + motif_names
    motif_indices = list(range(raw_x.shape[1], x_full.shape[1]))

    labeled = y >= 0
    train_mask = labeled & (steps <= train_end_step)
    val_mask = labeled & (steps > train_end_step) & (steps <= val_end_step)
    test_mask = labeled & (steps > val_end_step)

    return GraphBenchmarkData(
        name="Elliptic Bitcoin (Full Temporal Graph)",
        x_raw=x_full,
        feature_names=feature_names,
        y=y,
        edge_index=edge_index,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        motif_feature_indices=motif_indices,
        metadata={
            "num_nodes": num_nodes,
            "num_edges": int(edge_index.shape[1]),
            "num_labeled": int(labeled.sum()),
            "train_positives": int((y[train_mask] == 1).sum()),
            "val_positives": int((y[val_mask] == 1).sum()),
            "test_positives": int((y[test_mask] == 1).sum()),
            "split": f"temporal steps 1..{train_end_step} / {train_end_step+1}..{val_end_step} / {val_end_step+1}..49",
        },
    )


def load_paysim_temporal(
    data_root: str = DATA_ROOT,
    max_step: int = 48,
    train_end_step: int = 28,
    val_end_step: int = 36,
) -> GraphBenchmarkData:
    """Load real PaySim TRANSFER + CASH_OUT stream as a causal transaction interaction graph.

    Deliberately excludes PaySim balance-error columns (oldbalanceOrg/newbalanceOrig)
    to avoid simulator accounting shortcuts and isolate intrinsic + causal graph signals.
    """
    paysim_path = os.path.join(data_root, "paysim_dataset", "PS_20174392719_1491204439457_log.csv")
    if not os.path.exists(paysim_path):
        raise FileNotFoundError(f"Missing PaySim dataset file: {paysim_path}")

    df = pd.read_csv(
        paysim_path,
        usecols=["step", "type", "amount", "nameOrig", "nameDest", "isFraud"],
    )
    df = df[(df["step"] <= max_step) & (df["type"].isin(["TRANSFER", "CASH_OUT"]))].copy()
    df = df.sort_values("step", kind="mergesort").reset_index(drop=True)

    n = len(df)
    steps = df["step"].to_numpy(dtype=np.int64)
    amounts = df["amount"].to_numpy(dtype=np.float64)
    is_transfer = (df["type"] == "TRANSFER").to_numpy(dtype=np.float32)
    y = df["isFraud"].to_numpy(dtype=np.int64)
    origs = df["nameOrig"].astype(str).tolist()
    dests = df["nameDest"].astype(str).tolist()

    # Causal rolling graph features and directed temporal transaction links (prev -> curr)
    dest_count: dict[str, int] = {}
    dest_sum_amt: dict[str, float] = {}
    dest_last_tx: dict[str, int] = {}
    dest_last_step: dict[str, int] = {}
    dest_recent_steps: dict[str, list[int]] = {}
    seen_as_dest: set[str] = set()

    src_edges: list[int] = []
    dst_edges: list[int] = []
    feats = np.zeros((n, 8), dtype=np.float32)

    for idx in range(n):
        step_i = int(steps[idx])
        amt_i = float(amounts[idx])
        u = origs[idx]
        v = dests[idx]

        prev_cnt = dest_count.get(v, 0)
        prev_sum = dest_sum_amt.get(v, 0.0)
        prev_mean = (prev_sum / prev_cnt) if prev_cnt > 0 else amt_i

        recent_list = dest_recent_steps.get(v, [])
        # Retain steps within [step_i - 1, step_i]
        burst_cnt = sum(1 for s in recent_list if step_i - s <= 1)
        is_relay = 1.0 if u in seen_as_dest else 0.0

        hour = step_i % 24
        hour_sin = math.sin(2.0 * math.pi * hour / 24.0)
        hour_cos = math.cos(2.0 * math.pi * hour / 24.0)

        feats[idx] = [
            math.log1p(max(0.0, amt_i)),
            is_transfer[idx],
            hour_sin,
            hour_cos,
            math.log1p(prev_cnt),
            math.log1p(burst_cnt),
            min(20.0, amt_i / max(1.0, prev_mean)),
            is_relay,
        ]

        if v in dest_last_tx:
            src_edges.append(dest_last_tx[v])
            dst_edges.append(idx)
        if u in dest_last_tx:
            src_edges.append(dest_last_tx[u])
            dst_edges.append(idx)

        dest_count[v] = prev_cnt + 1
        dest_sum_amt[v] = prev_sum + amt_i
        dest_last_tx[v] = idx
        dest_last_step[v] = step_i
        if v not in dest_recent_steps:
            dest_recent_steps[v] = [step_i]
        else:
            dest_recent_steps[v] = [s for s in recent_list if step_i - s <= 1] + [step_i]
        seen_as_dest.add(v)

    edge_index = (
        np.array([src_edges, dst_edges], dtype=np.int64)
        if src_edges
        else np.empty((2, 0), dtype=np.int64)
    )

    feature_names = [
        "log_amount",
        "is_transfer",
        "hour_sin",
        "hour_cos",
        "causal_dest_in_degree",
        "causal_dest_1h_burst",
        "causal_amount_vs_dest_mean",
        "causal_orig_was_dest_relay",
    ]
    motif_indices = [4, 5, 6, 7]

    train_mask = steps <= train_end_step
    val_mask = (steps > train_end_step) & (steps <= val_end_step)
    test_mask = steps > val_end_step

    return GraphBenchmarkData(
        name=f"PaySim Real Stream (Steps 1..{max_step})",
        x_raw=feats,
        feature_names=feature_names,
        y=y,
        edge_index=edge_index,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        motif_feature_indices=motif_indices,
        metadata={
            "num_nodes": n,
            "num_edges": int(edge_index.shape[1]),
            "train_positives": int((y[train_mask] == 1).sum()),
            "val_positives": int((y[val_mask] == 1).sum()),
            "test_positives": int((y[test_mask] == 1).sum()),
            "split": f"temporal steps 1..{train_end_step} / {train_end_step+1}..{val_end_step} / {val_end_step+1}..{max_step}",
        },
    )


def generate_leakage_free_synthetic(
    num_accounts: int = 420,
    num_normal_tx: int = 1500,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a deterministic synthetic banking AML graph WITHOUT label leakage.

    Unlike earlier coursework generators, `monthly_income` is sampled from an
    identical distribution across all accounts and no leaked `baseline_risk` or
    `account_type` indicator is emitted as a model feature.
    """
    random.seed(seed)
    np.random.seed(seed)

    accounts = []
    start_created = datetime(2023, 1, 1)
    for i in range(1, num_accounts + 1):
        acc_id = f"ACC_{i:04d}"
        income = float(np.random.choice([12_000_000.0, 18_000_000.0, 28_000_000.0, 45_000_000.0]))
        created = (start_created + timedelta(days=int(np.random.randint(0, 365)))).strftime("%Y-%m-%d")
        accounts.append({
            "account_id": acc_id,
            "monthly_income": income,
            "created_date": created,
        })
    accounts_df = pd.DataFrame(accounts)
    acc_ids = accounts_df["account_id"].tolist()

    base_time = datetime(2024, 3, 1, 8, 0, 0)
    tx_rows = []
    tx_idx = 1

    # 1. Normal background transactions
    for _ in range(num_normal_tx):
        src, dst = random.sample(acc_ids, 2)
        amt = round(float(np.random.lognormal(mean=14.5, sigma=0.8)), 2)
        day_off = int(np.random.randint(0, 30))
        hour = int(np.random.choice(range(8, 22)))
        minute = int(np.random.randint(0, 60))
        ts = base_time + timedelta(days=day_off, hours=hour - 8, minutes=minute)
        tx_rows.append({
            "transaction_id": f"SYN_TX_{tx_idx:06d}",
            "source_account": src,
            "destination_account": dst,
            "amount": amt,
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "channel": random.choice(["MOBILE", "INTERNET_BANKING", "ATM"]),
            "is_suspicious": False,
            "pattern_type": "NORMAL",
        })
        tx_idx += 1

    # 2. Inject realistic AML topologies (scaled safely to num_accounts)
    num_syndicates = min(4, num_accounts // 22)
    if num_syndicates == 0:
        raise ValueError(f"num_accounts must be >= 22 to inject AML syndicates, got {num_accounts}")

    rng_idx = 0
    for syndicate in range(num_syndicates):
        day_shift = 5 + syndicate * 6
        # Fan-out hub + 6 mules
        hub_fo = acc_ids[rng_idx]
        mules_fo = acc_ids[rng_idx + 1 : rng_idx + 7]
        t_fo = base_time + timedelta(days=day_shift, hours=14)
        for m_i, m in enumerate(mules_fo):
            tx_rows.append({
                "transaction_id": f"SYN_TX_{tx_idx:06d}",
                "source_account": hub_fo,
                "destination_account": m,
                "amount": round(float(np.random.uniform(45_000_000, 85_000_000)), 2),
                "timestamp": (t_fo + timedelta(minutes=m_i * 3)).strftime("%Y-%m-%d %H:%M:%S"),
                "channel": "INTERNET_BANKING",
                "is_suspicious": True,
                "pattern_type": "FAN_OUT",
            })
            tx_idx += 1

        # Fan-in collector + 6 mules
        hub_fi = acc_ids[rng_idx + 7]
        mules_fi = acc_ids[rng_idx + 8 : rng_idx + 14]
        t_fi = base_time + timedelta(days=day_shift + 1, hours=15)
        for m_i, m in enumerate(mules_fi):
            tx_rows.append({
                "transaction_id": f"SYN_TX_{tx_idx:06d}",
                "source_account": m,
                "destination_account": hub_fi,
                "amount": round(float(np.random.uniform(40_000_000, 80_000_000)), 2),
                "timestamp": (t_fi + timedelta(minutes=m_i * 3)).strftime("%Y-%m-%d %H:%M:%S"),
                "channel": "MOBILE",
                "is_suspicious": True,
                "pattern_type": "FAN_IN",
            })
            tx_idx += 1

        # Rapid pass-through chain (3 hops)
        chain_nodes = acc_ids[rng_idx + 14 : rng_idx + 18]
        t_pt = base_time + timedelta(days=day_shift + 2, hours=15, minutes=30)
        amt_pt = 160_000_000.0
        for hop in range(len(chain_nodes) - 1):
            tx_rows.append({
                "transaction_id": f"SYN_TX_{tx_idx:06d}",
                "source_account": chain_nodes[hop],
                "destination_account": chain_nodes[hop + 1],
                "amount": round(amt_pt * (0.97 ** hop), 2),
                "timestamp": (t_pt + timedelta(minutes=hop * 6)).strftime("%Y-%m-%d %H:%M:%S"),
                "channel": "INTERNET_BANKING",
                "is_suspicious": True,
                "pattern_type": "PASS_THROUGH",
            })
            tx_idx += 1

        # 4-node Cycle
        cyc_nodes = acc_ids[rng_idx + 18 : rng_idx + 22]
        t_cyc = base_time + timedelta(days=day_shift + 3, hours=10)
        amt_cyc = 120_000_000.0
        for c_i in range(len(cyc_nodes)):
            tx_rows.append({
                "transaction_id": f"SYN_TX_{tx_idx:06d}",
                "source_account": cyc_nodes[c_i],
                "destination_account": cyc_nodes[(c_i + 1) % len(cyc_nodes)],
                "amount": round(amt_cyc * (0.98 ** c_i), 2),
                "timestamp": (t_cyc + timedelta(minutes=c_i * 10)).strftime("%Y-%m-%d %H:%M:%S"),
                "channel": "INTERNET_BANKING",
                "is_suspicious": True,
                "pattern_type": "CYCLE",
            })
            tx_idx += 1

        rng_idx += 22

    transactions_df = pd.DataFrame(tx_rows).sort_values("timestamp").reset_index(drop=True)
    return accounts_df, transactions_df
