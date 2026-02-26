"""Tests for core.fingerprint — graph statistics computation."""

import numpy as np
import pytest

from core.fingerprint import compute_fingerprint


def _make_parsed(
    num_nodes: int,
    edges: list[tuple[int, int]],
    labels: list[int] | None = None,
    positions: bool = False,
):
    """Helper to build a parsed_data dict for testing."""
    edge_arr = np.array(edges, dtype=np.int64).T if edges else np.zeros((2, 0), dtype=np.int64)
    # Make undirected: add reverse edges
    if edge_arr.shape[1] > 0:
        edge_arr = np.concatenate([edge_arr, edge_arr[[1, 0]]], axis=1)

    pos = np.random.rand(num_nodes, 3).astype(np.float32) if positions else None

    return {
        "nodes": np.eye(num_nodes, dtype=np.float32),
        "edge_index": edge_arr,
        "labels": np.array(labels, dtype=np.int64) if labels else None,
        "positions": pos,
        "metadata": {
            "source_format": "csv",
            "has_features": False,
            "has_labels": labels is not None,
            "has_positions": positions,
            "num_nodes": num_nodes,
            "num_edges": len(edges),
        },
    }


class TestTriangleGraph:
    """A complete 3-node graph (triangle) has known metrics."""

    @pytest.fixture
    def triangle_fp(self):
        data = _make_parsed(3, [(0, 1), (1, 2), (0, 2)])
        return compute_fingerprint(data)

    def test_counts(self, triangle_fp):
        assert triangle_fp["node_count"] == 3
        assert triangle_fp["edge_count"] == 3

    def test_density(self, triangle_fp):
        assert triangle_fp["density"] == pytest.approx(1.0)

    def test_clustering(self, triangle_fp):
        assert triangle_fp["avg_clustering"] == pytest.approx(1.0)

    def test_not_point_cloud(self, triangle_fp):
        assert triangle_fp["is_point_cloud"] is False

    def test_not_large(self, triangle_fp):
        assert triangle_fp["is_large"] is False


class TestHomophily:
    def test_perfect_homophily(self):
        # All edges connect same-label nodes
        data = _make_parsed(4, [(0, 1), (2, 3)], labels=[0, 0, 1, 1])
        fp = compute_fingerprint(data)
        assert fp["homophily"] == pytest.approx(1.0)

    def test_zero_homophily(self):
        # All edges connect different-label nodes
        data = _make_parsed(4, [(0, 1), (2, 3)], labels=[0, 1, 0, 1])
        fp = compute_fingerprint(data)
        assert fp["homophily"] == pytest.approx(0.0)

    def test_no_labels_gives_none(self):
        data = _make_parsed(3, [(0, 1), (1, 2)])
        fp = compute_fingerprint(data)
        assert fp["homophily"] is None


class TestPointCloud:
    def test_no_edges_with_positions_is_point_cloud(self):
        data = _make_parsed(10, [], positions=True)
        data["metadata"]["is_point_cloud"] = True
        fp = compute_fingerprint(data)
        assert fp["is_point_cloud"] is True

    def test_edges_with_positions_is_not_point_cloud(self):
        data = _make_parsed(3, [(0, 1), (1, 2)], positions=True)
        fp = compute_fingerprint(data)
        assert fp["is_point_cloud"] is False


class TestComponents:
    def test_disconnected_graph(self):
        # Two disconnected edges: {0,1} and {2,3}
        data = _make_parsed(4, [(0, 1), (2, 3)])
        fp = compute_fingerprint(data)
        assert fp["num_components"] == 2

    def test_connected_graph(self):
        data = _make_parsed(3, [(0, 1), (1, 2), (0, 2)])
        fp = compute_fingerprint(data)
        assert fp["num_components"] == 1
