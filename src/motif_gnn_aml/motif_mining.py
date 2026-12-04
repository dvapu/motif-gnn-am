"""Temporal graph motif mining detectors for AML financial forensics.

Implements:
1. Fan-Out detector (two-pointer temporal sliding window)
2. Fan-In detector (two-pointer temporal sliding window)
3. Rapid Pass-Through detector (O(N log N) sorted temporal pairing)
4. Bounded Cycle detector (simple_cycles with temporal proximity check)
5. BFS chain traversal & VF2 subgraph isomorphism matching
"""

from bisect import bisect_right
from collections import deque
from datetime import datetime, timedelta
import itertools

import networkx as nx
import pandas as pd

from motif_gnn_aml.config import (
    FAN_IN_MIN_DEGREE,
    FAN_OUT_MIN_DEGREE,
    MAX_CYCLE_LENGTH,
    PASS_THROUGH_MAX_MINUTES,
    TEMPORAL_WINDOW_MINUTES,
)


def _edge_timestamp(edge_data: dict) -> pd.Timestamp:
    raw = edge_data.get("timestamp")
    if raw is None or pd.isna(raw):
        return pd.Timestamp.min
    return pd.to_datetime(raw)


def _calculate_degree_score(unique_count: int, min_degree: int = 5) -> float:
    """Normalize unique counterparty count within window to [0.0, 1.0]."""
    if unique_count < 3:
        return 0.0
    if unique_count == 3:
        return 0.4
    if unique_count == 4:
        return 0.7
    step_above = max(0, unique_count - max(4, min_degree - 1))
    return min(1.0, 0.7 + step_above * 0.15)


def filter_edges_by_time(
    graph: nx.MultiDiGraph,
    start_time: datetime | str,
    end_time: datetime | str,
) -> nx.MultiDiGraph:
    """Return a non-mutating subgraph containing only edges inside [start_time, end_time]."""
    st_dt = pd.to_datetime(start_time)
    et_dt = pd.to_datetime(end_time)

    sub = nx.MultiDiGraph()
    for node, attrs in graph.nodes(data=True):
        sub.add_node(node, **attrs)

    for u, v, k, data in graph.edges(data=True, keys=True):
        ts = data.get("timestamp")
        if ts is not None and not pd.isna(ts):
            ts_dt = pd.to_datetime(ts)
            if st_dt <= ts_dt <= et_dt:
                sub.add_edge(u, v, key=k, **data)

    return sub


def _detect_sliding_window_degree(
    graph: nx.MultiDiGraph,
    mode: str,
    window_minutes: int,
    min_degree: int,
) -> list[dict]:
    """Shared two-pointer sliding window detector for Fan-Out ('out') and Fan-In ('in')."""
    findings = []
    window_delta = timedelta(minutes=window_minutes)
    is_out = mode == "out"
    pattern_type = "FAN_OUT" if is_out else "FAN_IN"

    for node in graph.nodes():
        edges = list(
            graph.out_edges(node, data=True, keys=True)
            if is_out
            else graph.in_edges(node, data=True, keys=True)
        )
        if len(edges) < 3:
            continue

        sorted_edges = sorted(edges, key=lambda e: _edge_timestamp(e[3]))
        timestamps = [_edge_timestamp(e[3]) for e in sorted_edges]

        best_window = None
        max_unique = 0
        left = 0

        for right in range(len(sorted_edges)):
            right_time = timestamps[right]
            if right_time is pd.Timestamp.min:
                continue

            while left < right:
                left_time = timestamps[left]
                if left_time is pd.Timestamp.min or (right_time - left_time) > window_delta:
                    left += 1
                else:
                    break

            window_edges = sorted_edges[left : right + 1]
            counterparties = {e[1] if is_out else e[0] for e in window_edges}

            if len(counterparties) > max_unique:
                max_unique = len(counterparties)
                best_window = {
                    "account_id": node,
                    "pattern_type": pattern_type,
                    "score": _calculate_degree_score(max_unique, min_degree),
                    "related_transaction_ids": [e[3].get("transaction_id", e[2]) for e in window_edges],
                    "related_accounts": list(counterparties),
                    "count": max_unique,
                    "window_start": window_edges[0][3].get("timestamp"),
                    "window_end": window_edges[-1][3].get("timestamp"),
                }

        if best_window and best_window["count"] >= 3:
            findings.append(best_window)

    return findings


def detect_fan_out(
    graph: nx.MultiDiGraph,
    window_minutes: int = TEMPORAL_WINDOW_MINUTES,
    min_degree: int = FAN_OUT_MIN_DEGREE,
) -> list[dict]:
    """Detect Fan-Out dispersal from one source to >= 3 unique destinations in window."""
    return _detect_sliding_window_degree(graph, "out", window_minutes, min_degree)


def detect_fan_in(
    graph: nx.MultiDiGraph,
    window_minutes: int = TEMPORAL_WINDOW_MINUTES,
    min_degree: int = FAN_IN_MIN_DEGREE,
) -> list[dict]:
    """Detect Fan-In aggregation from >= 3 unique sources into one destination in window."""
    return _detect_sliding_window_degree(graph, "in", window_minutes, min_degree)


def detect_pass_through(
    graph: nx.MultiDiGraph,
    max_minutes: int = PASS_THROUGH_MAX_MINUTES,
) -> list[dict]:
    """Detect Rapid Pass-Through: incoming credit forwarded out within (0, max_minutes].

    Uses binary search over sorted outgoing timestamps for O((|E_in| + |E_out|) log |E_out|)
    complexity per node instead of quadratic pairing.
    """
    findings = []
    max_delta = timedelta(minutes=max_minutes)

    for node in graph.nodes():
        in_edges = list(graph.in_edges(node, data=True, keys=True))
        out_edges = list(graph.out_edges(node, data=True, keys=True))
        if not in_edges or not out_edges:
            continue

        valid_out = []
        for edge in out_edges:
            ts = _edge_timestamp(edge[3])
            if ts is not pd.Timestamp.min:
                valid_out.append((ts, edge))
        if not valid_out:
            continue

        valid_out.sort(key=lambda item: item[0])
        out_times = [item[0] for item in valid_out]

        matched_pairs = []
        related_txs = set()
        related_nodes = set()

        for in_edge in in_edges:
            t_in = _edge_timestamp(in_edge[3])
            if t_in is pd.Timestamp.min:
                continue

            start_idx = bisect_right(out_times, t_in)
            end_idx = bisect_right(out_times, t_in + max_delta)
            for idx in range(start_idx, end_idx):
                t_out, out_edge = valid_out[idx]
                diff = t_out - t_in
                in_tx = in_edge[3].get("transaction_id", in_edge[2])
                out_tx = out_edge[3].get("transaction_id", out_edge[2])
                matched_pairs.append({
                    "in_tx": in_tx,
                    "out_tx": out_tx,
                    "source": in_edge[0],
                    "dest": out_edge[1],
                    "gap_minutes": diff.total_seconds() / 60.0,
                })
                related_txs.add(in_tx)
                related_txs.add(out_tx)
                related_nodes.add(in_edge[0])
                related_nodes.add(out_edge[1])

        if matched_pairs:
            score = min(1.0, 0.5 + len(matched_pairs) * 0.25)
            findings.append({
                "account_id": node,
                "pattern_type": "PASS_THROUGH",
                "score": score,
                "related_transaction_ids": list(related_txs),
                "related_accounts": list(related_nodes),
                "pairs_count": len(matched_pairs),
                "pairs": matched_pairs,
            })

    return findings


def detect_cycles(
    graph: nx.MultiDiGraph,
    max_length: int = MAX_CYCLE_LENGTH,
    max_cycles_inspect: int = 500,
    max_hours: float = 4.0,
) -> list[dict]:
    """Detect bounded directed transaction cycles occurring within a tight time span."""
    simple_graph = nx.DiGraph()
    for u, v in graph.edges():
        if u != v:
            simple_graph.add_edge(u, v)

    findings = []
    try:
        cycle_gen = nx.simple_cycles(simple_graph, length_bound=max_length)
    except TypeError:
        cycle_gen = nx.simple_cycles(simple_graph)

    max_delta = timedelta(hours=max_hours)

    for cycle in itertools.islice(cycle_gen, max_cycles_inspect):
        c_len = len(cycle)
        if not (2 <= c_len <= max_length):
            continue

        step_candidates_list = []
        for i in range(c_len):
            u, v = cycle[i], cycle[(i + 1) % c_len]
            edge_dict = graph.get_edge_data(u, v) or {}
            cands = []
            for k, d in edge_dict.items():
                ts = d.get("timestamp")
                tx_id = d.get("transaction_id", k)
                ts_dt = pd.to_datetime(ts) if ts is not None and not pd.isna(ts) else None
                cands.append((tx_id, ts_dt))
            step_candidates_list.append(cands)

        has_full_ts = all(any(item[1] is not None for item in cands) for cands in step_candidates_list)
        cycle_txs = []
        min_span = None

        if has_full_ts:
            step0_cands = sorted(
                [c for c in step_candidates_list[0] if c[1] is not None],
                key=lambda c: c[1],
                reverse=True,
            )
            best_combo = None
            best_span = None

            for tx0, t0 in step0_cands:
                curr_combo = [(tx0, t0)]
                possible = True
                for step_idx in range(1, c_len):
                    valid = [
                        c for c in step_candidates_list[step_idx]
                        if c[1] is not None and abs(c[1] - t0) <= max_delta
                    ]
                    if not valid:
                        possible = False
                        break
                    curr_combo.append(min(valid, key=lambda c: abs(c[1] - t0)))

                if possible and len(curr_combo) == c_len:
                    combo_ts = [c[1] for c in curr_combo]
                    span = max(combo_ts) - min(combo_ts)
                    if span <= max_delta:
                        best_span = span
                        best_combo = curr_combo
                        break

            if best_combo is None:
                continue
            min_span = best_span
            cycle_txs = [c[0] for c in best_combo]
        else:
            cycle_txs = [cands[0][0] for cands in step_candidates_list if cands]

        findings.append({
            "cycle_nodes": cycle,
            "length": c_len,
            "score": 1.0,
            "related_transaction_ids": cycle_txs,
            "span_minutes": round(min_span.total_seconds() / 60.0, 2) if min_span else 0.0,
        })

    return findings


def bfs_paths(
    graph: nx.MultiDiGraph,
    start_node: str,
    max_depth: int = 2,
) -> dict:
    """Breadth-first traversal from start_node up to max_depth."""
    if start_node not in graph:
        return {"depth_map": {d: [] for d in range(max_depth + 1)}, "paths": []}

    visited = {start_node}
    queue = deque([(start_node, 0, [start_node])])
    depth_map = {d: [] for d in range(max_depth + 1)}
    depth_map[0].append(start_node)
    all_paths = [[start_node]]

    while queue:
        curr, depth, path = queue.popleft()
        if depth >= max_depth:
            continue
        for neighbor in graph.successors(curr):
            if neighbor not in visited:
                visited.add(neighbor)
                next_path = path + [neighbor]
                depth_map[depth + 1].append(neighbor)
                all_paths.append(next_path)
                queue.append((neighbor, depth + 1, next_path))

    return {"depth_map": depth_map, "paths": all_paths}


def vf2_motif_search(
    graph: nx.MultiDiGraph,
    motif_type: str = "triangle_cycle",
    limit: int = 100,
) -> list[dict]:
    """Subgraph isomorphism matching for canonical AML structural motif templates."""
    simple_graph = nx.DiGraph()
    for u, v in graph.edges():
        if u != v:
            simple_graph.add_edge(u, v)

    templates = {
        "triangle_cycle": [(0, 1), (1, 2), (2, 0)],
        "cycle_3": [(0, 1), (1, 2), (2, 0)],
        "cycle_4": [(0, 1), (1, 2), (2, 3), (3, 0)],
        "pass_through": [(0, 1), (1, 2)],
        "fan_out_3": [(0, 1), (0, 2), (0, 3)],
        "fan_in_3": [(1, 0), (2, 0), (3, 0)],
    }
    template = nx.DiGraph()
    template.add_edges_from(templates.get(motif_type, templates["triangle_cycle"]))

    matcher = nx.algorithms.isomorphism.DiGraphMatcher(simple_graph, template)
    return [
        {v: k for k, v in match.items()}
        for match in itertools.islice(matcher.subgraph_isomorphisms_iter(), limit)
    ]


def aggregate_motif_scores(
    graph: nx.MultiDiGraph,
    fan_out_findings: list[dict],
    fan_in_findings: list[dict],
    pass_through_findings: list[dict],
    cycle_findings: list[dict],
) -> dict[str, dict]:
    """Aggregate normalized motif scores per node across all graph nodes."""
    scores = {
        node: {
            "fan_out_score": 0.0,
            "fan_in_score": 0.0,
            "pass_through_score": 0.0,
            "cycle_score": 0.0,
            "motif_score": 0.0,
            "is_fan_out_hub": False,
            "is_fan_in_hub": False,
        }
        for node in graph.nodes()
    }

    for item in fan_out_findings:
        acc = item["account_id"]
        if acc in scores:
            scores[acc]["fan_out_score"] = max(scores[acc]["fan_out_score"], item["score"])
            scores[acc]["is_fan_out_hub"] = True
        for dest_acc in item.get("related_accounts", []):
            if dest_acc in scores:
                scores[dest_acc]["fan_out_score"] = max(
                    scores[dest_acc]["fan_out_score"], round(item["score"] * 0.65, 4)
                )

    for item in fan_in_findings:
        acc = item["account_id"]
        if acc in scores:
            scores[acc]["fan_in_score"] = max(scores[acc]["fan_in_score"], item["score"])
            scores[acc]["is_fan_in_hub"] = True
        for src_acc in item.get("related_accounts", []):
            if src_acc in scores:
                scores[src_acc]["fan_in_score"] = max(
                    scores[src_acc]["fan_in_score"], round(item["score"] * 0.65, 4)
                )

    for item in pass_through_findings:
        acc = item["account_id"]
        if acc in scores:
            scores[acc]["pass_through_score"] = max(scores[acc]["pass_through_score"], item["score"])

    for item in cycle_findings:
        for node in item["cycle_nodes"]:
            if node in scores:
                scores[node]["cycle_score"] = max(scores[node]["cycle_score"], item["score"])

    for data in scores.values():
        data["motif_score"] = max(
            data["fan_out_score"],
            data["fan_in_score"],
            data["pass_through_score"],
            data["cycle_score"],
        )

    return scores
