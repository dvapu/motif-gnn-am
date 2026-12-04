"""Subgraph explainability and witness export for motif-gnn-am.

Provides:
- build_account_explanation: structured English forensic evidence bullets & witness IDs
- export_witness_dot: Graphviz DOT witness subgraph for academic paper figures
- export_case_study_markdown: academic Markdown case-study report
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Sequence

import networkx as nx

__all__ = [
    "build_account_explanation",
    "export_witness_dot",
    "export_case_study_markdown",
]


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return default if value is None else float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return default if value is None else int(value)
    except (TypeError, ValueError):
        return default


def _fmt_pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def _fmt_score(x: float) -> str:
    return f"{x:.4f}"


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return list(value)
    try:
        return list(value)
    except TypeError:
        return [value]


def _add_unique(seq: List[Any], items: Iterable[Any]) -> None:
    for it in items:
        if it is None:
            continue
        if it not in seq:
            seq.append(it)


def _collect_witness_ids(
    behavior_info: Dict[str, Any],
    motif_findings: Optional[Sequence[Dict[str, Any]]],
) -> tuple[List[Any], List[Any]]:
    witness_nodes: List[Any] = []
    witness_txs: List[Any] = []

    if motif_findings:
        for finding in motif_findings:
            if not isinstance(finding, dict):
                continue
            for key in ("nodes", "accounts", "related_accounts", "cycle_nodes"):
                _add_unique(witness_nodes, _as_list(finding.get(key)))
            for key in ("tx_ids", "transactions", "related_transaction_ids", "edges"):
                _add_unique(witness_txs, _as_list(finding.get(key)))

    details = behavior_info.get("top_anomaly_details") if isinstance(behavior_info, dict) else None
    detail_items = details if isinstance(details, list) else ([details] if isinstance(details, dict) else [])
    for d in detail_items:
        if not isinstance(d, dict):
            continue
        tx_id = d.get("tx_id") or d.get("transaction_id") or d.get("id")
        if tx_id is not None:
            _add_unique(witness_txs, [tx_id])
        for key in ("src", "dst", "source", "target", "from", "to"):
            if key in d and d[key] is not None:
                _add_unique(witness_nodes, [d[key]])

    return witness_nodes, witness_txs


def build_account_explanation(
    account_id: Any,
    risk_info: Dict[str, Any],
    motif_info: Dict[str, Any],
    community_info: Dict[str, Any],
    behavior_info: Dict[str, Any],
    motif_findings: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a structured, human-readable forensic explanation for an account."""
    risk_info = risk_info or {}
    motif_info = motif_info or {}
    community_info = community_info or {}
    behavior_info = behavior_info or {}

    risk_score = _safe_float(risk_info.get("risk_score", risk_info.get("score", 0.0)))
    decision = str(risk_info.get("decision", "PASS"))
    components = risk_info.get("components") or risk_info.get("component_scores") or {}

    motif_score = _safe_float(motif_info.get("motif_score", 0.0))
    fan_out_score = _safe_float(motif_info.get("fan_out_score", 0.0))
    fan_in_score = _safe_float(motif_info.get("fan_in_score", 0.0))
    pass_through_score = _safe_float(motif_info.get("pass_through_score", 0.0))
    cycle_score = _safe_float(motif_info.get("cycle_score", 0.0))
    is_fan_out_hub = bool(motif_info.get("is_fan_out_hub", False))
    is_fan_in_hub = bool(motif_info.get("is_fan_in_hub", False))

    community_id = community_info.get("community_id")
    community_size = _safe_int(community_info.get("community_size", 0))
    community_suspicious_ratio = _safe_float(community_info.get("community_suspicious_ratio", 0.0))
    community_score = _safe_float(community_info.get("community_score", 0.0))

    behavior_score = _safe_float(behavior_info.get("behavior_score", 0.0))
    max_amount_ratio = _safe_float(behavior_info.get("max_amount_ratio", 0.0))
    anomalous_tx_count = _safe_int(behavior_info.get("anomalous_tx_count", 0))

    witness_nodes, witness_txs = _collect_witness_ids(behavior_info, motif_findings)
    if account_id not in witness_nodes:
        witness_nodes.insert(0, account_id)

    evidence: List[str] = [
        f"Account {account_id} received a composite risk score of {_fmt_score(risk_score)} with decision '{decision}'."
    ]

    if is_fan_out_hub or fan_out_score > 0.0:
        evidence.append(
            f"Fan-out motif detected: out-degree hub score {_fmt_score(fan_out_score)} "
            f"(hub={'yes' if is_fan_out_hub else 'no'})."
        )
    if is_fan_in_hub or fan_in_score > 0.0:
        evidence.append(
            f"Fan-in motif detected: in-degree hub score {_fmt_score(fan_in_score)} "
            f"(hub={'yes' if is_fan_in_hub else 'no'})."
        )
    if pass_through_score > 0.0:
        evidence.append(
            f"Pass-through layering pattern observed with score {_fmt_score(pass_through_score)} (rapid in/out transfers)."
        )
    if cycle_score > 0.0:
        evidence.append(
            f"Cyclic fund-routing pattern observed with score {_fmt_score(cycle_score)} (short cycles <= 5 hops)."
        )
    if motif_score > 0.0:
        evidence.append(f"Aggregated motif score: {_fmt_score(motif_score)}.")

    if community_id is not None:
        evidence.append(
            f"Belongs to community {community_id} of size {community_size} "
            f"with suspicious-ratio {_fmt_pct(community_suspicious_ratio)} "
            f"(community score {_fmt_score(community_score)})."
        )

    if behavior_score > 0.0 or anomalous_tx_count > 0:
        evidence.append(
            f"Behavioral anomaly score {_fmt_score(behavior_score)} with {anomalous_tx_count} "
            f"anomalous transaction(s); peak amount ratio {_fmt_score(max_amount_ratio)}x historical baseline."
        )

    if motif_findings:
        for finding in motif_findings:
            if not isinstance(finding, dict):
                continue
            mtype = finding.get("type") or finding.get("pattern_type") or finding.get("motif_type") or "motif"
            nodes = _as_list(finding.get("nodes") or finding.get("related_accounts") or finding.get("cycle_nodes"))
            txs = _as_list(finding.get("tx_ids") or finding.get("related_transaction_ids") or finding.get("transactions"))
            if nodes or txs:
                evidence.append(f"Concrete {mtype} instance involves nodes {nodes} and transactions {txs}.")

    if isinstance(components, dict) and components:
        comp_str = ", ".join(f"{k}={_fmt_score(_safe_float(v))}" for k, v in components.items())
        evidence.append(f"Risk component breakdown: {comp_str}.")

    summary = (
        f"Account {account_id} flagged as {decision} with risk {_fmt_score(risk_score)}; "
        f"motif={_fmt_score(motif_score)}, community={_fmt_score(community_score)}, "
        f"behavior={_fmt_score(behavior_score)}."
    )

    return {
        "account_id": account_id,
        "risk_score": risk_score,
        "decision": decision,
        "motif_score": motif_score,
        "community_score": community_score,
        "behavior_score": behavior_score,
        "component_scores": {
            "motif": motif_score,
            "community": community_score,
            "behavior": behavior_score,
            "risk": risk_score,
        },
        "evidence": evidence,
        "witness_nodes": witness_nodes,
        "witness_transactions": witness_txs,
        "summary": summary,
    }


def _edge_label(data: Dict[str, Any]) -> str:
    parts: List[str] = []
    for key in ("amount", "value", "weight"):
        if key in data and data[key] is not None:
            try:
                parts.append(f"{float(data[key]):.2f}")
            except (TypeError, ValueError):
                parts.append(str(data[key]))
            break
    for key in ("timestamp", "time", "step"):
        if key in data and data[key] is not None:
            parts.append(str(data[key]))
            break
    return " | ".join(parts)


def export_witness_dot(graph: nx.Graph, account_id: Any, hops: int = 1) -> str:
    """Export a Graphviz DOT digraph of the witness subgraph around `account_id`."""
    if account_id not in graph:
        return (
            "digraph Witness {\n"
            f'  "{account_id}" [label="{account_id} (not in graph)", color=red, style=filled, fillcolor="#ffd6d6"];\n'
            "}\n"
        )

    hops = max(0, int(hops))
    undirected = graph.to_undirected(as_view=True) if graph.is_directed() else graph
    visited = {account_id}
    frontier: deque = deque([(account_id, 0)])
    while frontier:
        node, depth = frontier.popleft()
        if depth >= hops:
            continue
        for nbr in undirected.neighbors(node):
            if nbr not in visited:
                visited.add(nbr)
                frontier.append((nbr, depth + 1))

    lines: List[str] = [
        "digraph Witness {",
        "  rankdir=LR;",
        '  node [shape=box, style="rounded,filled", fontname="Helvetica"];',
        '  edge [fontname="Helvetica", fontsize=9];',
    ]

    for node in sorted(visited, key=str):
        label = str(node)
        if node == account_id:
            lines.append(f'  "{node}" [label="{label}", fillcolor="#ff6b6b", color="#c92a2a", penwidth=2.0];')
        else:
            lines.append(f'  "{node}" [label="{label}", fillcolor="#e7f5ff", color="#1c7ed6"];')

    edge_iter = (
        graph.edges(keys=True, data=True)
        if graph.is_multigraph()
        else ((u, v, None, d) for u, v, d in graph.edges(data=True))
    )

    for u, v, _key, data in edge_iter:
        if u not in visited or v not in visited:
            continue
        label = _edge_label(data or {})
        is_incident = (u == account_id) or (v == account_id)
        color = "#c92a2a" if is_incident else "#868e96"
        penwidth = "2.0" if is_incident else "1.0"
        label_attr = f', label="{label}"' if label else ""
        lines.append(f'  "{u}" -> "{v}" [color="{color}", penwidth={penwidth}{label_attr}];')

    lines.append("}")
    return "\n".join(lines) + "\n"


def export_case_study_markdown(
    explanations: Sequence[Dict[str, Any]],
    top_k: int = 5,
) -> str:
    """Render an academic Markdown case-study report from account explanations."""
    if not explanations:
        return "# Case Study Report\n\n_No explanations provided._\n"

    ranked = sorted(
        explanations,
        key=lambda e: _safe_float(e.get("risk_score", 0.0)),
        reverse=True,
    )[: max(1, int(top_k))]

    lines: List[str] = [
        "# Forensic Case Study Report",
        "",
        f"Top-{len(ranked)} highest-risk accounts identified by the motif-gnn-am pipeline.",
        "",
        "## Summary Table",
        "",
        "| Rank | Account | Risk | Decision | Motif | Community | Behavior | Witness Nodes | Witness Txs |",
        "|-----:|:--------|-----:|:---------|------:|----------:|---------:|--------------:|------------:|",
    ]
    for i, exp in enumerate(ranked, start=1):
        comp = exp.get("component_scores", {}) or {}
        lines.append(
            "| {rank} | `{acc}` | {risk:.4f} | {dec} | {motif:.4f} | {comm:.4f} | {beh:.4f} | {wn} | {wt} |".format(
                rank=i,
                acc=exp.get("account_id", "?"),
                risk=_safe_float(exp.get("risk_score", 0.0)),
                dec=exp.get("decision", "?"),
                motif=_safe_float(comp.get("motif", exp.get("motif_score", 0.0))),
                comm=_safe_float(comp.get("community", exp.get("community_score", 0.0))),
                beh=_safe_float(comp.get("behavior", exp.get("behavior_score", 0.0))),
                wn=len(exp.get("witness_nodes", []) or []),
                wt=len(exp.get("witness_transactions", []) or []),
            )
        )
    lines.extend(["", "## Case Details", ""])

    for i, exp in enumerate(ranked, start=1):
        acc = exp.get("account_id", "?")
        lines.extend([
            f"### Case {i}: Account `{acc}`",
            "",
            f"- **Risk score:** {_safe_float(exp.get('risk_score', 0.0)):.4f}",
            f"- **Decision:** {exp.get('decision', '?')}",
        ])
        wn = exp.get("witness_nodes", []) or []
        wt = exp.get("witness_transactions", []) or []
        if wn:
            lines.append("- **Witness nodes:** " + ", ".join(f"`{n}`" for n in wn))
        if wt:
            lines.append("- **Witness transactions:** " + ", ".join(f"`{t}`" for t in wt))
        lines.append("")
        evidence = exp.get("evidence", []) or []
        if evidence:
            lines.extend(["**Forensic evidence:**", ""])
            for bullet in evidence:
                lines.append(f"- {bullet}")
            lines.append("")

    return "\n".join(lines) + "\n"
