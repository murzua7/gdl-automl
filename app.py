"""GDL AutoML Dashboard — Streamlit entry point."""

import streamlit as st

st.set_page_config(
    page_title="GDL AutoML Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Initialize session state ──────────────────────────────────────────
defaults = {
    "uploaded_file": None,
    "parsed_data": None,
    "fingerprint": None,
    "recommendation": None,
    "edited_config": None,
    "colab_url": "",
    "drive_path": "",
    "training_run_id": None,
    "connection_status": "disconnected",
    "wandb_run_url": None,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ── Landing Page ──────────────────────────────────────────────────────
st.title("GDL AutoML Dashboard")
st.markdown("""
An AutoML tool for **Geometric Deep Learning** that analyzes graph, mesh, and point cloud
datasets, recommends PyTorch Geometric architectures, and trains models on Google Colab.

### Workflow

1. **Upload & Fingerprint** — Upload a dataset (.csv, .ply, .obj) and compute structural statistics
2. **Recommendation** — Get a model recommendation based on your data's fingerprint
3. **Training** — Connect to a Colab GPU worker and launch training
4. **Monitoring** — Track training progress with live W&B metrics

### Quick Start

1. Upload your dataset on the **Upload & Fingerprint** page
2. Review the recommendation on the **Recommendation** page
3. Open the `colab/gdl_worker.ipynb` notebook in Google Colab
4. Fill in your ngrok and W&B tokens, run all cells
5. Paste the ngrok URL on the **Training** page and start training
6. Monitor progress on the **Monitoring** page

---
*Use the sidebar to navigate between pages.*
""")

# ── Status Summary ────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.markdown("### Session Status")

if st.session_state["fingerprint"]:
    fp = st.session_state["fingerprint"]
    st.sidebar.success(f"Dataset loaded: {fp['node_count']} nodes")
else:
    st.sidebar.info("No dataset loaded")

if st.session_state["recommendation"]:
    rec = st.session_state["recommendation"]
    st.sidebar.success(f"Recommended: {rec['model_name']}")

status = st.session_state["connection_status"]
status_icons = {
    "disconnected": "🔴 Disconnected",
    "connected": "🟢 Connected",
    "training": "🟡 Training",
    "error": "🔴 Error",
}
st.sidebar.markdown(f"Colab: {status_icons.get(status, status)}")
