"""Pydantic models defining API contracts between Dashboard and Colab worker."""

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class ModelName(str, Enum):
    GCN = "GCN"
    GAT = "GAT"
    GRAPHSAGE = "GraphSAGE"
    MIXHOP = "MixHop"
    POINTNET_PP = "PointNetPlusPlus"
    DIFFUSION_NET = "DiffusionNet"


class TrainingConfig(BaseModel):
    model_name: ModelName
    hidden_channels: int = 64
    num_layers: int = 2
    learning_rate: float = 0.01
    weight_decay: float = 5e-4
    epochs: int = 200
    dropout: float = 0.5
    batch_size: Optional[int] = None
    num_neighbors: Optional[list[int]] = None
    task_type: Literal[
        "node_classification", "graph_classification", "regression"
    ] = "node_classification"


class TrainRequest(BaseModel):
    config: TrainingConfig
    drive_path: str = Field(
        ...,
        description="Google Drive path, e.g. /content/drive/MyDrive/datasets/cora",
    )
    dataset_format: Literal["csv", "ply", "obj", "pyg_native"]
    wandb_project: str = "gdl-automl"
    wandb_run_name: Optional[str] = None


class TrainResponse(BaseModel):
    status: Literal["accepted", "error"]
    run_id: Optional[str] = None
    wandb_run_url: Optional[str] = None
    message: str


class StatusResponse(BaseModel):
    status: Literal["idle", "training", "completed", "failed"]
    current_epoch: Optional[int] = None
    total_epochs: Optional[int] = None
    best_metric: Optional[float] = None
    wandb_run_url: Optional[str] = None
    error_message: Optional[str] = None


class HealthResponse(BaseModel):
    status: str = "ok"
    gpu_available: bool
    gpu_name: Optional[str] = None
