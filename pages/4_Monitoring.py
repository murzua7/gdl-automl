"""Page 4: Monitor training progress via Colab status polling and W&B metrics."""

import time

import streamlit as st
import streamlit.components.v1 as components

from core.colab_bridge import ColabBridge, ColabConnectionError
from core.wandb_client import get_wandb_iframe_url

st.set_page_config(page_title="Monitoring", page_icon="📈", layout="wide")
st.title("Training Monitor")

# ── Check prerequisites ───────────────────────────────────────────────
colab_url = st.session_state.get("colab_url", "")
if not colab_url:
    st.warning("No Colab connection. Go to **Training** and connect first.")
    st.stop()

bridge = ColabBridge(colab_url)

# ── W&B Settings ──────────────────────────────────────────────────────
st.sidebar.header("W&B Settings")
wandb_entity = st.sidebar.text_input("W&B Entity (username)", value="")
wandb_project = st.sidebar.text_input("W&B Project", value="gdl-automl")

# ── Status Polling ────────────────────────────────────────────────────
st.subheader("Worker Status")

status_placeholder = st.empty()
progress_placeholder = st.empty()
metrics_placeholder = st.empty()
error_placeholder = st.empty()

# Manual refresh or auto-refresh
auto_refresh = st.checkbox("Auto-refresh (every 10s)", value=True)

consecutive_failures = 0
MAX_FAILURES = 3


def poll_status():
    global consecutive_failures
    try:
        status = bridge.get_status()
        consecutive_failures = 0
        return status
    except ColabConnectionError:
        consecutive_failures += 1
        return None


def display_status(status):
    if status is None:
        error_placeholder.error(
            f"Cannot reach Colab ({consecutive_failures}/{MAX_FAILURES} failures). "
            "The Colab runtime may have disconnected. Training may still be logging to W&B."
        )
        return

    error_placeholder.empty()

    color_map = {
        "idle": "🔵",
        "training": "🟢",
        "completed": "✅",
        "failed": "🔴",
    }
    icon = color_map.get(status.status, "⚪")
    status_placeholder.markdown(f"### {icon} Status: **{status.status.upper()}**")

    if status.status == "training" and status.current_epoch is not None:
        progress = (status.current_epoch + 1) / status.total_epochs if status.total_epochs else 0
        progress_placeholder.progress(progress, text=f"Epoch {status.current_epoch + 1}/{status.total_epochs}")
        if status.best_metric is not None:
            metrics_placeholder.metric("Best Validation Accuracy", f"{status.best_metric:.4f}")
    elif status.status == "completed":
        progress_placeholder.progress(1.0, text="Training complete!")
        if status.best_metric is not None:
            metrics_placeholder.metric("Final Best Validation Accuracy", f"{status.best_metric:.4f}")
    elif status.status == "failed":
        error_placeholder.error(f"Training failed: {status.error_message or 'Unknown error'}")

    if status.wandb_run_url:
        st.session_state["wandb_run_url"] = status.wandb_run_url


# Initial poll
status = poll_status()
if status:
    display_status(status)

# Auto-refresh loop
if auto_refresh:
    refresh_interval = 10
    for _ in range(60):  # Poll for up to 10 minutes
        time.sleep(refresh_interval)
        status = poll_status()
        display_status(status)
        if consecutive_failures >= MAX_FAILURES:
            st.warning("Stopped polling due to repeated connection failures.")
            break
        if status and status.status in ("completed", "failed", "idle"):
            break
        st.rerun()

# ── W&B Embed ─────────────────────────────────────────────────────────
st.subheader("W&B Training Dashboard")

wandb_run_url = st.session_state.get("wandb_run_url")
if wandb_entity and wandb_run_url:
    st.markdown(f"[Open in W&B]({wandb_run_url})")
    components.iframe(wandb_run_url, height=600, scrolling=True)
elif wandb_entity:
    # Try to embed the project-level dashboard
    project_url = f"https://wandb.ai/{wandb_entity}/{wandb_project}"
    st.markdown(f"No active run URL yet. [View project on W&B]({project_url})")
    components.iframe(project_url, height=600, scrolling=True)
else:
    st.info("Enter your W&B entity (username) in the sidebar to embed the training dashboard.")

# ── Stop Training ─────────────────────────────────────────────────────
st.markdown("---")
if st.button("Stop Training", type="secondary"):
    try:
        result = bridge.stop_training()
        st.success(result.get("message", "Stop signal sent."))
    except ColabConnectionError as e:
        st.error(str(e))
