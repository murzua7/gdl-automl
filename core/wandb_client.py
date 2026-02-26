"""Weights & Biases integration for fetching and displaying training metrics."""

from __future__ import annotations

from typing import Optional

import pandas as pd


def get_wandb_iframe_url(entity: str, project: str, run_id: str) -> str:
    """Build a W&B run URL suitable for iframe embedding."""
    return f"https://wandb.ai/{entity}/{project}/runs/{run_id}"


def fetch_run_metrics(
    entity: str, project: str, run_id: str, keys: Optional[list[str]] = None
) -> pd.DataFrame:
    """Fetch training metrics from a W&B run via the API.

    Requires the `wandb` package to be installed and WANDB_API_KEY set.

    Args:
        entity:  W&B username or team name.
        project: W&B project name.
        run_id:  The run ID to fetch.
        keys:    Specific metric keys to return. Defaults to common training metrics.

    Returns:
        DataFrame with columns for each metric and a _step column.
    """
    import wandb

    api = wandb.Api()
    run = api.run(f"{entity}/{project}/{run_id}")
    history = run.history()

    if keys is None:
        keys = ["_step", "train_loss", "val_loss", "val_accuracy"]

    available = [k for k in keys if k in history.columns]
    return history[available] if available else history


def get_run_summary(entity: str, project: str, run_id: str) -> dict:
    """Fetch the summary (final metrics) from a W&B run."""
    import wandb

    api = wandb.Api()
    run = api.run(f"{entity}/{project}/{run_id}")
    return dict(run.summary)
