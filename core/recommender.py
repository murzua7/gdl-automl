"""Rule-based model recommendation engine mapping fingerprints to PyG architectures."""

from __future__ import annotations

from typing import Any

from core.schemas import ModelName

# ---------------------------------------------------------------------------
# Configurable thresholds
# ---------------------------------------------------------------------------
HOMOPHILY_LOW_THRESHOLD = 0.3
DENSITY_MANIFOLD_THRESHOLD = 0.01
CLUSTERING_MANIFOLD_THRESHOLD = 0.3
LARGE_GRAPH_NODE_THRESHOLD = 100_000
HIGH_DEGREE_THRESHOLD = 10

# ---------------------------------------------------------------------------
# Default hyper-parameter configs per model
# ---------------------------------------------------------------------------
MODEL_DEFAULTS: dict[ModelName, dict[str, Any]] = {
    ModelName.GCN: {
        "hidden_channels": 64,
        "num_layers": 2,
        "learning_rate": 0.01,
        "weight_decay": 5e-4,
        "epochs": 200,
        "dropout": 0.5,
    },
    ModelName.GAT: {
        "hidden_channels": 64,
        "num_layers": 2,
        "learning_rate": 0.005,
        "weight_decay": 5e-4,
        "epochs": 200,
        "dropout": 0.6,
    },
    ModelName.GRAPHSAGE: {
        "hidden_channels": 128,
        "num_layers": 2,
        "learning_rate": 0.01,
        "weight_decay": 5e-4,
        "epochs": 100,
        "dropout": 0.5,
        "batch_size": 1024,
        "num_neighbors": [25, 10],
    },
    ModelName.MIXHOP: {
        "hidden_channels": 64,
        "num_layers": 2,
        "learning_rate": 0.01,
        "weight_decay": 5e-4,
        "epochs": 200,
        "dropout": 0.5,
    },
    ModelName.POINTNET_PP: {
        "hidden_channels": 128,
        "num_layers": 3,
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "epochs": 200,
        "dropout": 0.5,
        "batch_size": 32,
    },
    ModelName.DIFFUSION_NET: {
        "hidden_channels": 128,
        "num_layers": 4,
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "epochs": 200,
        "dropout": 0.0,
    },
}


def recommend(fingerprint: dict[str, Any]) -> dict[str, Any]:
    """Produce a model recommendation from a data fingerprint.

    Returns:
        model_name:       str
        pyg_class:        str (import path)
        rationale:        str (human-readable)
        suggested_config: dict of hyperparameters
        alternatives:     list of {model_name, rationale}
    """
    candidates = _evaluate_rules(fingerprint)
    primary = candidates[0]
    alternatives = candidates[1:3]  # up to 2 alternatives

    return {
        "model_name": primary["model_name"].value,
        "pyg_class": _PYG_CLASSES[primary["model_name"]],
        "rationale": primary["rationale"],
        "suggested_config": {
            **MODEL_DEFAULTS[primary["model_name"]],
            "model_name": primary["model_name"].value,
        },
        "alternatives": [
            {"model_name": a["model_name"].value, "rationale": a["rationale"]}
            for a in alternatives
        ],
    }


_PYG_CLASSES: dict[ModelName, str] = {
    ModelName.GCN: "torch_geometric.nn.models.GCN",
    ModelName.GAT: "torch_geometric.nn.models.GAT",
    ModelName.GRAPHSAGE: "torch_geometric.nn.models.GraphSAGE",
    ModelName.MIXHOP: "torch_geometric.nn.conv.MixHopConv",
    ModelName.POINTNET_PP: "torch_geometric.nn.models.PointNetPlusPlus",
    ModelName.DIFFUSION_NET: "custom.DiffusionNet",
}


def _evaluate_rules(fp: dict[str, Any]) -> list[dict[str, Any]]:
    """Evaluate rules in priority order and return all matching candidates."""
    candidates: list[dict[str, Any]] = []

    # Rule 1: Point cloud
    if fp.get("is_point_cloud"):
        candidates.append({
            "model_name": ModelName.POINTNET_PP,
            "rationale": (
                "Point cloud data without explicit edges. PointNet++ learns "
                "hierarchical features directly from point coordinates."
            ),
        })

    # Rule 2: Manifold mesh
    if (
        fp.get("has_positions")
        and not fp.get("is_point_cloud")
        and fp.get("density", 0) > DENSITY_MANIFOLD_THRESHOLD
        and (fp.get("avg_clustering") or 0) > CLUSTERING_MANIFOLD_THRESHOLD
    ):
        candidates.append({
            "model_name": ModelName.DIFFUSION_NET,
            "rationale": (
                "Manifold-like mesh with moderate density and high clustering. "
                "DiffusionNet excels at learning on surfaces via heat diffusion."
            ),
        })

    # Rule 3: Low homophily → GAT or MixHop
    homophily = fp.get("homophily")
    if homophily is not None and homophily < HOMOPHILY_LOW_THRESHOLD:
        if fp.get("avg_degree", 0) > HIGH_DEGREE_THRESHOLD:
            candidates.append({
                "model_name": ModelName.MIXHOP,
                "rationale": (
                    "Low homophily with high average degree. MixHop captures "
                    "multi-hop neighborhood patterns useful for heterophilic graphs."
                ),
            })
        candidates.append({
            "model_name": ModelName.GAT,
            "rationale": (
                "Low homophily — neighbors often have different labels. "
                "GAT's attention mechanism selectively weighs informative neighbors."
            ),
        })

    # Rule 4: Large graph → GraphSAGE
    if fp.get("is_large") or fp.get("node_count", 0) > LARGE_GRAPH_NODE_THRESHOLD:
        candidates.append({
            "model_name": ModelName.GRAPHSAGE,
            "rationale": (
                "Large graph benefits from inductive, sampling-based training. "
                "GraphSAGE scales efficiently via neighbor sampling."
            ),
        })

    # Rule 5: Moderate-to-high homophily → GCN
    if homophily is not None and homophily >= HOMOPHILY_LOW_THRESHOLD:
        candidates.append({
            "model_name": ModelName.GCN,
            "rationale": (
                "Moderate-to-high homophily. GCN's spectral smoothing "
                "works well when neighbors tend to share labels."
            ),
        })

    # Default: GCN as safe fallback
    if not candidates:
        candidates.append({
            "model_name": ModelName.GCN,
            "rationale": (
                "No strong structural signal detected. GCN is a robust "
                "general-purpose baseline for graph learning."
            ),
        })

    # Deduplicate (keep first occurrence = highest priority)
    seen = set()
    unique = []
    for c in candidates:
        if c["model_name"] not in seen:
            seen.add(c["model_name"])
            unique.append(c)

    return unique
