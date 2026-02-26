"""Page 3: Connect to Colab and launch model training."""

import streamlit as st

from core.colab_bridge import ColabBridge, ColabConnectionError
from core.schemas import TrainRequest, TrainingConfig, ModelName

st.set_page_config(page_title="Training", page_icon="🚀", layout="wide")
st.title("Training")

# ── Sidebar: Connection Settings ──────────────────────────────────────
st.sidebar.header("Colab Connection")
colab_url = st.sidebar.text_input(
    "Ngrok URL",
    value=st.session_state.get("colab_url", ""),
    placeholder="https://xxxx-xx-xx.ngrok-free.app",
    help="Paste the ngrok URL printed by the Colab notebook.",
)
st.session_state["colab_url"] = colab_url

drive_path = st.sidebar.text_input(
    "Google Drive Dataset Path",
    value=st.session_state.get("drive_path", ""),
    placeholder="/content/drive/MyDrive/datasets/my_graph.csv",
    help="Path to the dataset file on Google Drive (accessible from Colab).",
)
st.session_state["drive_path"] = drive_path

dataset_format = st.sidebar.selectbox(
    "Dataset Format",
    options=["csv", "ply", "obj"],
    index=0,
)

# ── Connection Check ──────────────────────────────────────────────────
if not colab_url:
    st.info("Enter the Colab ngrok URL in the sidebar to connect.")
    st.stop()

bridge = ColabBridge(colab_url)

if st.sidebar.button("Test Connection"):
    try:
        health = bridge.health_check()
        st.session_state["connection_status"] = "connected"
        st.sidebar.success(
            f"Connected! GPU: {health.gpu_name or 'N/A'} "
            f"({'available' if health.gpu_available else 'not available'})"
        )
    except ColabConnectionError as e:
        st.session_state["connection_status"] = "error"
        st.sidebar.error(str(e))

# ── Training Configuration ────────────────────────────────────────────
st.subheader("Training Configuration")

if "edited_config" not in st.session_state:
    st.warning("No model configuration found. Go to **Recommendation** first to select a model.")
    st.stop()

cfg = st.session_state["edited_config"]
st.json(cfg)

# ── Launch Training ───────────────────────────────────────────────────
st.subheader("Launch Training")

if not drive_path:
    st.warning("Enter a Google Drive dataset path in the sidebar.")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    wandb_project = st.text_input("W&B Project", value="gdl-automl")
    wandb_run_name = st.text_input(
        "W&B Run Name (optional)",
        value=f"{cfg.get('model_name', 'model')}_run",
    )

with col2:
    st.markdown("**Summary:**")
    st.markdown(f"- Model: **{cfg.get('model_name')}**")
    st.markdown(f"- Epochs: **{cfg.get('epochs')}**")
    st.markdown(f"- Drive Path: `{drive_path}`")

if st.button("Start Training", type="primary"):
    try:
        train_config = TrainingConfig(
            model_name=ModelName(cfg["model_name"]),
            hidden_channels=cfg["hidden_channels"],
            num_layers=cfg["num_layers"],
            learning_rate=cfg["learning_rate"],
            weight_decay=cfg.get("weight_decay", 5e-4),
            epochs=cfg["epochs"],
            dropout=cfg["dropout"],
            batch_size=cfg.get("batch_size"),
            num_neighbors=cfg.get("num_neighbors"),
            task_type=cfg.get("task_type", "node_classification"),
        )
        request = TrainRequest(
            config=train_config,
            drive_path=drive_path,
            dataset_format=dataset_format,
            wandb_project=wandb_project,
            wandb_run_name=wandb_run_name or None,
        )

        with st.spinner("Sending training request to Colab..."):
            response = bridge.start_training(request)

        if response.status == "accepted":
            st.session_state["training_run_id"] = response.run_id
            st.session_state["connection_status"] = "training"
            st.success(f"Training started! {response.message}")
            if response.wandb_run_url:
                st.markdown(f"[View on W&B]({response.wandb_run_url})")
            st.info("Go to **Monitoring** to track training progress.")
        else:
            st.error(f"Training request rejected: {response.message}")

    except ColabConnectionError as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"Failed to start training: {e}")
