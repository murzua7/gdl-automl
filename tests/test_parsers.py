"""Tests for core.parsers — CSV, PLY, and OBJ file parsing."""

from pathlib import Path

import numpy as np
import pytest

from core.parsers import parse_file

FIXTURES = Path(__file__).parent / "fixtures"


class TestCSVParser:
    def test_basic_edge_csv(self):
        data = (FIXTURES / "small_graph_edges.csv").read_bytes()
        result = parse_file(data, "small_graph_edges.csv")

        assert result["metadata"]["source_format"] == "csv"
        assert result["metadata"]["num_nodes"] == 10
        assert result["metadata"]["num_edges"] == 12
        assert result["edge_index"].shape[0] == 2
        assert result["edge_index"].shape[1] == 12
        assert result["nodes"].shape == (10, 10)  # identity features

    def test_labels_extracted(self):
        data = (FIXTURES / "small_graph_edges.csv").read_bytes()
        result = parse_file(data, "small_graph_edges.csv")
        assert result["labels"] is not None
        assert result["labels"].shape == (10,)
        assert result["metadata"]["has_labels"] is True

    def test_no_positions_for_csv(self):
        data = (FIXTURES / "small_graph_edges.csv").read_bytes()
        result = parse_file(data, "small_graph_edges.csv")
        assert result["positions"] is None
        assert result["metadata"]["has_positions"] is False

    def test_tab_separated(self):
        csv_text = "src\tdst\n0\t1\n1\t2\n2\t0\n"
        result = parse_file(csv_text.encode(), "graph.csv")
        assert result["metadata"]["num_nodes"] == 3
        assert result["metadata"]["num_edges"] == 3

    def test_unsupported_format_raises(self):
        with pytest.raises(ValueError, match="Unsupported file format"):
            parse_file(b"data", "file.xyz")


class TestPLYParser:
    def test_cube_ply(self):
        data = (FIXTURES / "cube.ply").read_bytes()
        result = parse_file(data, "cube.ply")

        assert result["metadata"]["source_format"] == "ply"
        assert result["metadata"]["num_nodes"] == 8
        assert result["metadata"]["has_positions"] is True
        assert result["positions"].shape == (8, 3)
        # Cube has 12 triangles -> 18 unique edges
        assert result["metadata"]["num_edges"] == 18
        # edge_index has both directions
        assert result["edge_index"].shape[1] == 36

    def test_no_labels_for_mesh(self):
        data = (FIXTURES / "cube.ply").read_bytes()
        result = parse_file(data, "cube.ply")
        assert result["labels"] is None


class TestOBJParser:
    def test_cube_obj(self):
        data = (FIXTURES / "cube.obj").read_bytes()
        result = parse_file(data, "cube.obj")

        assert result["metadata"]["source_format"] == "obj"
        assert result["metadata"]["num_nodes"] == 8
        assert result["metadata"]["has_positions"] is True
        assert result["positions"].shape == (8, 3)
        # Same cube, same edge count
        assert result["metadata"]["num_edges"] == 18

    def test_edge_index_valid_range(self):
        data = (FIXTURES / "cube.obj").read_bytes()
        result = parse_file(data, "cube.obj")
        num_nodes = result["metadata"]["num_nodes"]
        assert result["edge_index"].min() >= 0
        assert result["edge_index"].max() < num_nodes
