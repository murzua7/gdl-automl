"""Compute graph-level statistics (fingerprint) from parsed data using NetworkX."""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np

# Thresholds for expensive metric computation
_MAX_NODES_FOR_CLUSTERING = 500_000
_SAMPLE_SIZE = 50_000


def compute_fingerprint(parsed_data: dict[str, Any]) -> dict[str, Any]:
    """Compute a fingerprint dict from a parsed data structure.

    Returns dict with keys:
        node_count, edge_count, density, avg_clustering, homophily,
        is_point_cloud, avg_degree, num_components, is_large, has_positions
    """
    nodes = parsed_data["nodes"]
    edge_index = parsed_data["edge_index"]
    labels = parsed_data["labels"]
    positions = parsed_data["positions"]
    meta = parsed_data["metadata"]

    num_nodes = meta["num_nodes"]
    # For undirected graphs stored as bidirectional edges, get unique edge count
    num_edges = meta["num_edges"]

    is_point_cloud = meta.get("is_point_cloud", False)
    if not is_point_cloud and positions is not None and num_edges == 0:
        is_point_cloud = True

    is_large = num_nodes > 100_000

    # Build a NetworkX graph for metric computation
    G = _build_networkx_graph(edge_index, num_nodes)

    density = nx.density(G)
    avg_degree = (2.0 * num_edges) / num_nodes if num_nodes > 0 else 0.0

    # Clustering coefficient — skip for very large graphs
    avg_clustering = None
    if num_nodes <= _MAX_NODES_FOR_CLUSTERING and num_edges > 0:
        avg_clustering = nx.average_clustering(G)
    elif num_nodes > _MAX_NODES_FOR_CLUSTERING and num_edges > 0:
        # Sample subgraph
        sample_nodes = list(np.random.default_rng(42).choice(
            num_nodes, size=min(_SAMPLE_SIZE, num_nodes), replace=False
        ))
        subG = G.subgraph(sample_nodes)
        avg_clustering = nx.average_clustering(subG)

    # Connected components
    num_components = nx.number_connected_components(G) if num_edges > 0 else num_nodes

    # Homophily (requires labels)
    homophily = None
    if labels is not None and edge_index.shape[1] > 0:
        homophily = _compute_homophily(edge_index, labels)

    return {
        "node_count": num_nodes,
        "edge_count": num_edges,
        "density": density,
        "avg_clustering": avg_clustering,
        "homophily": homophily,
        "is_point_cloud": is_point_cloud,
        "avg_degree": avg_degree,
        "num_components": num_components,
        "is_large": is_large,
        "has_positions": positions is not None,
    }


def _build_networkx_graph(edge_index: np.ndarray, num_nodes: int) -> nx.Graph:
    """Build an undirected NetworkX graph from a (2, E) edge index."""
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    if edge_index.shape[1] > 0:
        edges = list(zip(edge_index[0].tolist(), edge_index[1].tolist()))
        G.add_edges_from(edges)
    return G


def _compute_homophily(edge_index: np.ndarray, labels: np.ndarray) -> float:
    """Edge homophily: fraction of edges connecting same-label nodes."""
    src, dst = edge_index[0], edge_index[1]
    same_label = (labels[src] == labels[dst]).sum()
    return float(same_label) / len(src) if len(src) > 0 else 0.0
