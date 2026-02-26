"""Parse .csv, .ply, and .obj files into a normalized graph representation."""

from __future__ import annotations

import csv
import io
from typing import Any

import numpy as np
import pandas as pd
import trimesh


def parse_file(file_bytes: bytes, filename: str) -> dict[str, Any]:
    """Route to the correct parser based on file extension.

    Returns a normalized dict:
        nodes:     (N, D) float array — features or positions
        edge_index: (2, E) int array — source/target pairs
        labels:    (N,) int array or None
        positions: (N, 3) float array or None
        metadata:  dict with source_format, counts, flags
    """
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext == "csv":
        return _parse_csv(file_bytes)
    elif ext == "ply":
        return _parse_mesh(file_bytes, ext)
    elif ext == "obj":
        return _parse_mesh(file_bytes, ext)
    else:
        raise ValueError(f"Unsupported file format '.{ext}'. Supported: .csv, .ply, .obj")


# ---------------------------------------------------------------------------
# CSV parsing
# ---------------------------------------------------------------------------

_EDGE_SRC_NAMES = {"source", "src", "from", "head"}
_EDGE_DST_NAMES = {"target", "dst", "to", "tail"}
_LABEL_NAMES = {"label", "class", "y", "target_label"}


def _detect_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",\t;|")
        return dialect.delimiter
    except csv.Error:
        return ","


def _find_column(columns: list[str], candidates: set[str]) -> str | None:
    lower_map = {c.lower().strip(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _parse_csv(file_bytes: bytes) -> dict[str, Any]:
    text = file_bytes.decode("utf-8-sig")
    delimiter = _detect_delimiter(text)
    df = pd.read_csv(io.StringIO(text), delimiter=delimiter)
    df.columns = [c.strip() for c in df.columns]

    src_col = _find_column(df.columns.tolist(), _EDGE_SRC_NAMES)
    dst_col = _find_column(df.columns.tolist(), _EDGE_DST_NAMES)

    if src_col and dst_col:
        return _parse_edge_csv(df, src_col, dst_col)
    else:
        # Fallback: treat first two columns as source/target
        if len(df.columns) >= 2:
            return _parse_edge_csv(df, df.columns[0], df.columns[1])
        raise ValueError(
            "CSV must have at least two columns interpretable as edges "
            "(source/target or src/dst)."
        )


def _parse_edge_csv(
    df: pd.DataFrame, src_col: str, dst_col: str
) -> dict[str, Any]:
    # Build node set and remap to 0-indexed
    all_nodes = pd.concat([df[src_col], df[dst_col]]).unique()
    node_map = {n: i for i, n in enumerate(sorted(all_nodes))}
    num_nodes = len(node_map)

    src = df[src_col].map(node_map).values.astype(np.int64)
    dst = df[dst_col].map(node_map).values.astype(np.int64)
    edge_index = np.stack([src, dst], axis=0)

    # Check for node features / labels in remaining columns
    remaining = [c for c in df.columns if c not in (src_col, dst_col)]
    label_col = _find_column(remaining, _LABEL_NAMES)

    # Try to load a companion nodes file? For now, features come from edge CSV extras.
    # Node features default to identity if nothing else is available.
    nodes = np.eye(num_nodes, dtype=np.float32)

    labels = None
    if label_col:
        # Labels are per-edge in this CSV; we need per-node labels.
        # Build from the source column side (common in edge-list + label formats).
        node_labels = np.full(num_nodes, -1, dtype=np.int64)
        for _, row in df.iterrows():
            nid = node_map[row[src_col]]
            node_labels[nid] = int(row[label_col])
        if (node_labels >= 0).all():
            labels = node_labels

    return {
        "nodes": nodes,
        "edge_index": edge_index,
        "labels": labels,
        "positions": None,
        "metadata": {
            "source_format": "csv",
            "has_features": False,
            "has_labels": labels is not None,
            "has_positions": False,
            "num_nodes": num_nodes,
            "num_edges": edge_index.shape[1],
        },
    }


# ---------------------------------------------------------------------------
# Mesh parsing (PLY / OBJ)
# ---------------------------------------------------------------------------


def _faces_to_edges(faces: np.ndarray) -> np.ndarray:
    """Convert (M, 3) triangle faces to (2, E) undirected edge index."""
    edges = set()
    for f in faces:
        for i in range(3):
            a, b = int(f[i]), int(f[(i + 1) % 3])
            edge = (min(a, b), max(a, b))
            edges.add(edge)
    if not edges:
        return np.zeros((2, 0), dtype=np.int64)
    arr = np.array(sorted(edges), dtype=np.int64).T
    # Make undirected: add reverse edges
    return np.concatenate([arr, arr[[1, 0]]], axis=1)


def _parse_mesh(file_bytes: bytes, ext: str) -> dict[str, Any]:
    mesh = trimesh.load(
        io.BytesIO(file_bytes),
        file_type=ext,
        process=False,
    )

    if isinstance(mesh, trimesh.Scene):
        # Merge all geometries in the scene
        mesh = mesh.dump(concatenate=True)

    vertices = np.array(mesh.vertices, dtype=np.float32)
    num_nodes = len(vertices)

    if hasattr(mesh, "faces") and mesh.faces is not None and len(mesh.faces) > 0:
        edge_index = _faces_to_edges(mesh.faces)
        is_point_cloud = False
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        is_point_cloud = True

    return {
        "nodes": vertices,
        "edge_index": edge_index,
        "labels": None,
        "positions": vertices,
        "metadata": {
            "source_format": ext,
            "has_features": False,
            "has_labels": False,
            "has_positions": True,
            "num_nodes": num_nodes,
            "num_edges": edge_index.shape[1] // 2,  # undirected count
            "is_point_cloud": is_point_cloud,
        },
    }
