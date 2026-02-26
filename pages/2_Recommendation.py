"""Page 2: Display model recommendation and editable hyperparameters."""

import streamlit as st

from core.recommender import recommend, MODEL_DEFAULTS
from core.schemas import ModelName

st.set_page_config(page_title="Recommendation", page_icon="🧠", layout="wide")
st.title("Model Recommendation")

if "fingerprint" not in st.session_state:
    st.warning("No fingerprint available. Upload and analyze a dataset first.")
    st.stop()

fp = st.session_state["fingerprint"]
rec = recommend(fp)
st.session_state["recommendation"] = rec

# ── Primary Recommendation ────────────────────────────────────────────
st.subheader(f"Recommended: {rec['model_name']}")
st.markdown(f"**Why:** {rec['rationale']}")
st.markdown(f"**PyG class:** `{rec['pyg_class']}`")

# ── Alternatives ──────────────────────────────────────────────────────
if rec["alternatives"]:
    st.subheader("Alternatives")
    for alt in rec["alternatives"]:
        with st.expander(alt["model_name"]):
            st.markdown(alt["rationale"])

# ── Editable Hyperparameters ──────────────────────────────────────────
st.subheader("Hyperparameters")
st.markdown("Adjust the training configuration before sending to Colab.")

cfg = rec["suggested_config"]

col1, col2 = st.columns(2)
with col1:
    model_choice = st.selectbox(
        "Model",
        options=[m.value for m in ModelName],
        index=[m.value for m in ModelName].index(cfg["model_name"]),
    )
    hidden = st.number_input("Hidden Channels", value=cfg["hidden_channels"], min_value=8, step=8)
    num_layers = st.number_input("Num Layers", value=cfg["num_layers"], min_value=1, max_value=10)
    lr = st.number_input("Learning Rate", value=cfg["learning_rate"], min_value=1e-5, max_value=1.0, format="%.5f")

with col2:
    epochs = st.number_input("Epochs", value=cfg["epochs"], min_value=1, max_value=5000)
    dropout = st.slider("Dropout", min_value=0.0, max_value=0.9, value=cfg["dropout"], step=0.05)
    weight_decay = st.number_input("Weight Decay", value=cfg.get("weight_decay", 5e-4), min_value=0.0, max_value=0.1, format="%.5f")
    task_type = st.selectbox(
        "Task Type",
        options=["node_classification", "graph_classification", "regression"],
        index=0,
    )

# Optional: batch settings for GraphSAGE / PointNet++
batch_size = None
num_neighbors = None
if model_choice in ("GraphSAGE", "PointNetPlusPlus"):
    st.markdown("---")
    st.markdown("**Sampling / Batching**")
    batch_size = st.number_input("Batch Size", value=cfg.get("batch_size", 1024) or 1024, min_value=1)
    if model_choice == "GraphSAGE":
        neighbors_str = st.text_input(
            "Num Neighbors (comma-separated per layer)",
            value=",".join(str(n) for n in (cfg.get("num_neighbors") or [25, 10])),
        )
        try:
            num_neighbors = [int(x.strip()) for x in neighbors_str.split(",")]
        except ValueError:
            st.error("Num Neighbors must be comma-separated integers.")

# Store the user-edited config
edited_config = {
    "model_name": model_choice,
    "hidden_channels": hidden,
    "num_layers": num_layers,
    "learning_rate": lr,
    "weight_decay": weight_decay,
    "epochs": epochs,
    "dropout": dropout,
    "task_type": task_type,
    "batch_size": batch_size,
    "num_neighbors": num_neighbors,
}
st.session_state["edited_config"] = edited_config

st.success("Configuration ready. Proceed to **Training** to launch on Colab.")
