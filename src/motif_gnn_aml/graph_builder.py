"""Transaction graph construction utilities preserving multi-edges and timestamps."""

import networkx as nx
import pandas as pd


def build_transaction_graph(
    accounts_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
) -> nx.MultiDiGraph:
    """Construct a directed multigraph representing financial transaction flows.

    MultiDiGraph is required so multiple timestamped transactions between the same
    account pair are preserved rather than overwritten.
    """
    graph = nx.MultiDiGraph()

    for row in accounts_df.itertuples(index=False):
        node_id = str(row.account_id)
        attrs = {"account_id": node_id}
        if hasattr(row, "monthly_income") and pd.notna(row.monthly_income):
            attrs["monthly_income"] = float(row.monthly_income)
        if hasattr(row, "created_date") and pd.notna(row.created_date):
            attrs["created_date"] = str(row.created_date)
        graph.add_node(node_id, **attrs)

    timestamps = pd.to_datetime(transactions_df["timestamp"])
    for idx, row in enumerate(transactions_df.itertuples(index=False)):
        src = str(row.source_account)
        dest = str(row.destination_account)
        tx_id = str(getattr(row, "transaction_id", f"TX_{idx}"))
        ts = timestamps.iloc[idx]
        if src not in graph:
            graph.add_node(src, account_id=src)
        if dest not in graph:
            graph.add_node(dest, account_id=dest)

        graph.add_edge(
            src,
            dest,
            key=tx_id,
            transaction_id=tx_id,
            amount=float(row.amount),
            timestamp=ts,
            channel=str(getattr(row, "channel", "UNKNOWN")),
        )

    return graph


def to_simple_digraph(graph: nx.MultiDiGraph, weight_attr: str = "amount") -> nx.DiGraph:
    """Project MultiDiGraph to simple DiGraph by aggregating edge weights and counts."""
    simple_graph = nx.DiGraph()
    for node, attrs in graph.nodes(data=True):
        simple_graph.add_node(node, **attrs)

    for u, v, data in graph.edges(data=True):
        val = data.get(weight_attr, 1.0)
        try:
            val = float(val)
        except (ValueError, TypeError):
            val = 1.0
        if simple_graph.has_edge(u, v):
            simple_graph[u][v]["weight"] += val
            simple_graph[u][v]["tx_count"] += 1
        else:
            simple_graph.add_edge(u, v, weight=val, tx_count=1)

    return simple_graph


def get_graph_summary(graph: nx.MultiDiGraph) -> dict:
    """Return structural summary statistics of the transaction graph."""
    num_nodes = graph.number_of_nodes()
    num_edges = graph.number_of_edges()
    density = nx.density(graph) if num_nodes > 1 else 0.0
    return {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "density": density,
        "is_multigraph": graph.is_multigraph(),
        "is_directed": graph.is_directed(),
    }
