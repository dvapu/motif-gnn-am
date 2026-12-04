"""Louvain community detection on undirected graph projection."""

import networkx as nx
from motif_gnn_aml.config import RANDOM_SEED


def run_louvain(
    graph: nx.MultiDiGraph,
    motif_scores: dict[str, dict],
    seed: int = RANDOM_SEED,
) -> dict[str, dict]:
    """Partition transaction graph into communities and propagate neighborhood motif density."""
    undirected = nx.Graph()
    for node, attrs in graph.nodes(data=True):
        undirected.add_node(node, **attrs)

    for u, v in graph.edges():
        if u != v:
            if undirected.has_edge(u, v):
                undirected[u][v]["weight"] += 1.0
            else:
                undirected.add_edge(u, v, weight=1.0)

    undirected.remove_edges_from(nx.selfloop_edges(undirected))

    partition: dict[str, int] = {}
    if undirected.number_of_edges() > 0:
        comm_sets = nx.community.louvain_communities(undirected, weight="weight", seed=seed)
        for c_id, members in enumerate(comm_sets):
            for node in members:
                partition[node] = c_id

    next_comm_id = max(partition.values(), default=-1) + 1
    for node in graph.nodes():
        if node not in partition:
            partition[node] = next_comm_id
            next_comm_id += 1

    community_members: dict[int, list[str]] = {}
    for node, c_id in partition.items():
        community_members.setdefault(c_id, []).append(node)

    community_stats = {}
    for c_id, members in community_members.items():
        c_size = len(members)
        m_scores = [motif_scores.get(m, {}).get("motif_score", 0.0) for m in members]
        avg_motif = sum(m_scores) / max(1, c_size)
        suspicious_ratio = sum(1 for s in m_scores if s >= 0.40) / max(1, c_size)
        community_stats[c_id] = {
            "size": c_size,
            "community_score": round(avg_motif, 4),
            "suspicious_ratio": round(suspicious_ratio, 4),
        }

    return {
        node: {
            "community_id": partition[node],
            "community_size": community_stats[partition[node]]["size"],
            "community_suspicious_ratio": community_stats[partition[node]]["suspicious_ratio"],
            "community_score": community_stats[partition[node]]["community_score"],
        }
        for node in graph.nodes()
    }


def get_community_summary(community_results: dict[str, dict]) -> dict:
    """Summarize community sizes and high-risk cluster counts."""
    unique_communities = {v["community_id"] for v in community_results.values()}
    sizes = [v["community_size"] for v in community_results.values()]
    high_risk = {
        v["community_id"]
        for v in community_results.values()
        if v["community_score"] >= 0.40
    }
    return {
        "num_communities": len(unique_communities),
        "avg_community_size": sum(sizes) / max(1, len(sizes)),
        "num_suspicious_communities": len(high_risk),
    }
