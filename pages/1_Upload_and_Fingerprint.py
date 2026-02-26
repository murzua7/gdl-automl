"""Page 1: Upload dataset files and compute data fingerprint."""

import streamlit as st
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from core.parsers import parse_file
from core.fingerprint import compute_fingerprint

st.set_page_config(page_title="Upload & Fingerprint", page_icon="📊", layout="wide")
st.title("Upload & Fingerprint")
st.markdown("Upload a graph (.csv), mesh (.ply), or point cloud (.obj/.ply) to analyze its structure.")

# ── File Upload ──────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Choose a dataset file",
    type=["csv", "ply", "obj"],
    help="CSV with edges (source, target columns), PLY mesh, or OBJ mesh.",
)

if uploaded is not None:
    file_bytes = uploaded.getvalue()
    filename = uploaded.name

    # ── Parse ─────────────────────────────────────────────────────────
    try:
        with st.spinner("Parsing file..."):
            parsed = parse_file(file_bytes, filename)
        st.session_state["parsed_data"] = parsed
        st.success(f"Parsed **{filename}** — {parsed['metadata']['num_nodes']} nodes, "
                   f"{parsed['metadata']['num_edges']} edges")
    except Exception as e:
        st.error(f"Failed to parse file: {e}")
        st.stop()

    # ── Fingerprint ───────────────────────────────────────────────────
    try:
        with st.spinner("Computing fingerprint..."):
            fp = compute_fingerprint(parsed)
        st.session_state["fingerprint"] = fp
    except Exception as e:
        st.error(f"Fingerprint computation failed: {e}")
        st.stop()

    # ── Display fingerprint table ─────────────────────────────────────
    st.subheader("Data Fingerprint")

    display_data = {
        "Metric": [
            "Node Count",
            "Edge Count",
            "Graph Density",
            "Avg Clustering Coeff",
            "Homophily Ratio",
            "Avg Degree",
            "Connected Components",
            "Is Point Cloud",
            "Is Large Graph (>100K)",
        ],
        "Value": [
            f"{fp['node_count']:,}",
            f"{fp['edge_count']:,}",
            f"{fp['density']:.6f}",
            f"{fp['avg_clustering']:.4f}" if fp['avg_clustering'] is not None else "N/A (too large or no edges)",
            f"{fp['homophily']:.4f}" if fp['homophily'] is not None else "N/A (no labels)",
            f"{fp['avg_degree']:.2f}",
            str(fp["num_components"]),
            "Yes" if fp["is_point_cloud"] else "No",
            "Yes" if fp["is_large"] else "No",
        ],
    }
    st.table(pd.DataFrame(display_data))

    # ── Graph Visualization (small graphs only) ───────────────────────
    MAX_VIS_NODES = 500
    if fp["node_count"] <= MAX_VIS_NODES and not fp["is_point_cloud"]:
        st.subheader("Graph Visualization")
        edge_index = parsed["edge_index"]
        G = nx.Graph()
        G.add_nodes_from(range(fp["node_count"]))
        if edge_index.shape[1] > 0:
            edges = list(zip(edge_index[0].tolist(), edge_index[1].tolist()))
            G.add_edges_from(edges)

        fig, ax = plt.subplots(figsize=(8, 6))
        pos = nx.spring_layout(G, seed=42)
        node_colors = parsed["labels"] if parsed["labels"] is not None else "steelblue"
        nx.draw(
            G, pos, ax=ax,
            node_size=30,
            node_color=node_colors,
            edge_color="#cccccc",
            width=0.5,
            with_labels=False,
            cmap=plt.cm.Set2,
        )
        ax.set_title(f"{fp['node_count']} nodes, {fp['edge_count']} edges")
        st.pyplot(fig)
        plt.close(fig)
    elif fp["is_point_cloud"] and parsed["positions"] is not None and fp["node_count"] <= 10_000:
        st.subheader("Point Cloud Visualization")
        pts = parsed["positions"]
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1, alpha=0.6)
        ax.set_title(f"{fp['node_count']} points")
        st.pyplot(fig)
        plt.close(fig)
    elif fp["node_count"] > MAX_VIS_NODES:
        st.info(f"Graph has {fp['node_count']:,} nodes — too large for inline visualization.")

else:
    st.info("Upload a file to begin analysis.")
    if "fingerprint" in st.session_state:
        st.markdown("---")
        st.markdown("*Previous fingerprint is still available in session. "
                     "Navigate to **Recommendation** to see model suggestions.*")
