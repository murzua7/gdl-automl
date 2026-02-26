"""Tests for core.recommender — rule-based model selection."""

import pytest

from core.recommender import recommend


class TestPointCloud:
    def test_point_cloud_recommends_pointnet(self):
        fp = {
            "node_count": 1000,
            "edge_count": 0,
            "density": 0.0,
            "avg_clustering": None,
            "homophily": None,
            "is_point_cloud": True,
            "avg_degree": 0.0,
            "num_components": 1000,
            "is_large": False,
            "has_positions": True,
        }
        result = recommend(fp)
        assert result["model_name"] == "PointNetPlusPlus"


class TestManifold:
    def test_manifold_mesh_recommends_diffusionnet(self):
        fp = {
            "node_count": 500,
            "edge_count": 1200,
            "density": 0.02,
            "avg_clustering": 0.5,
            "homophily": None,
            "is_point_cloud": False,
            "avg_degree": 4.8,
            "num_components": 1,
            "is_large": False,
            "has_positions": True,
        }
        result = recommend(fp)
        assert result["model_name"] == "DiffusionNet"


class TestHomophilyBased:
    def test_low_homophily_recommends_gat(self):
        fp = {
            "node_count": 500,
            "edge_count": 1000,
            "density": 0.008,
            "avg_clustering": 0.1,
            "homophily": 0.1,
            "is_point_cloud": False,
            "avg_degree": 4.0,
            "num_components": 1,
            "is_large": False,
            "has_positions": False,
        }
        result = recommend(fp)
        assert result["model_name"] == "GAT"

    def test_low_homophily_high_degree_recommends_mixhop(self):
        fp = {
            "node_count": 500,
            "edge_count": 5000,
            "density": 0.04,
            "avg_clustering": 0.2,
            "homophily": 0.15,
            "is_point_cloud": False,
            "avg_degree": 20.0,
            "num_components": 1,
            "is_large": False,
            "has_positions": False,
        }
        result = recommend(fp)
        assert result["model_name"] == "MixHop"

    def test_high_homophily_recommends_gcn(self):
        fp = {
            "node_count": 2708,
            "edge_count": 5429,
            "density": 0.0015,
            "avg_clustering": 0.24,
            "homophily": 0.81,
            "is_point_cloud": False,
            "avg_degree": 4.01,
            "num_components": 1,
            "is_large": False,
            "has_positions": False,
        }
        result = recommend(fp)
        assert result["model_name"] == "GCN"


class TestLargeGraph:
    def test_large_graph_recommends_graphsage(self):
        fp = {
            "node_count": 200_000,
            "edge_count": 1_000_000,
            "density": 5e-5,
            "avg_clustering": None,
            "homophily": None,
            "is_point_cloud": False,
            "avg_degree": 10.0,
            "num_components": 1,
            "is_large": True,
            "has_positions": False,
        }
        result = recommend(fp)
        assert result["model_name"] == "GraphSAGE"


class TestDefault:
    def test_no_signal_defaults_to_gcn(self):
        fp = {
            "node_count": 100,
            "edge_count": 200,
            "density": 0.04,
            "avg_clustering": 0.1,
            "homophily": None,
            "is_point_cloud": False,
            "avg_degree": 4.0,
            "num_components": 1,
            "is_large": False,
            "has_positions": False,
        }
        result = recommend(fp)
        assert result["model_name"] == "GCN"


class TestAlternatives:
    def test_recommendation_has_alternatives(self):
        fp = {
            "node_count": 500,
            "edge_count": 1000,
            "density": 0.008,
            "avg_clustering": 0.1,
            "homophily": 0.1,
            "is_point_cloud": False,
            "avg_degree": 4.0,
            "num_components": 1,
            "is_large": False,
            "has_positions": False,
        }
        result = recommend(fp)
        assert "alternatives" in result
        assert isinstance(result["alternatives"], list)

    def test_suggested_config_present(self):
        fp = {
            "node_count": 100,
            "edge_count": 200,
            "density": 0.04,
            "avg_clustering": 0.1,
            "homophily": 0.8,
            "is_point_cloud": False,
            "avg_degree": 4.0,
            "num_components": 1,
            "is_large": False,
            "has_positions": False,
        }
        result = recommend(fp)
        cfg = result["suggested_config"]
        assert "hidden_channels" in cfg
        assert "learning_rate" in cfg
        assert "epochs" in cfg
