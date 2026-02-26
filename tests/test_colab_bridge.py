"""Tests for core.colab_bridge — HTTP client for Colab worker."""

import pytest
import httpx
import respx

from core.colab_bridge import ColabBridge, ColabConnectionError
from core.schemas import TrainRequest, TrainingConfig, ModelName

BASE_URL = "https://fake-ngrok.ngrok.io"


@pytest.fixture
def bridge():
    return ColabBridge(BASE_URL, timeout=5.0)


class TestHealthCheck:
    @respx.mock
    def test_successful_health_check(self, bridge):
        respx.get(f"{BASE_URL}/health").mock(
            return_value=httpx.Response(200, json={
                "status": "ok",
                "gpu_available": True,
                "gpu_name": "Tesla T4",
            })
        )
        result = bridge.health_check()
        assert result.status == "ok"
        assert result.gpu_available is True
        assert result.gpu_name == "Tesla T4"

    @respx.mock
    def test_unreachable_raises_connection_error(self, bridge):
        respx.get(f"{BASE_URL}/health").mock(side_effect=httpx.ConnectError("refused"))
        with pytest.raises(ColabConnectionError, match="Cannot reach"):
            bridge.health_check()

    @respx.mock
    def test_timeout_raises_connection_error(self, bridge):
        respx.get(f"{BASE_URL}/health").mock(side_effect=httpx.TimeoutException("timeout"))
        with pytest.raises(ColabConnectionError, match="Cannot reach"):
            bridge.health_check()


class TestStartTraining:
    @respx.mock
    def test_successful_start(self, bridge):
        respx.post(f"{BASE_URL}/train").mock(
            return_value=httpx.Response(200, json={
                "status": "accepted",
                "run_id": "abc123",
                "wandb_run_url": "https://wandb.ai/user/proj/runs/abc123",
                "message": "Training started",
            })
        )
        req = TrainRequest(
            config=TrainingConfig(model_name=ModelName.GCN),
            drive_path="/content/drive/MyDrive/data",
            dataset_format="csv",
        )
        result = bridge.start_training(req)
        assert result.status == "accepted"
        assert result.run_id == "abc123"

    @respx.mock
    def test_connection_lost_during_start(self, bridge):
        respx.post(f"{BASE_URL}/train").mock(side_effect=httpx.ConnectError("lost"))
        req = TrainRequest(
            config=TrainingConfig(model_name=ModelName.GCN),
            drive_path="/content/drive/MyDrive/data",
            dataset_format="csv",
        )
        with pytest.raises(ColabConnectionError, match="Lost connection"):
            bridge.start_training(req)


class TestGetStatus:
    @respx.mock
    def test_training_in_progress(self, bridge):
        respx.get(f"{BASE_URL}/status").mock(
            return_value=httpx.Response(200, json={
                "status": "training",
                "current_epoch": 50,
                "total_epochs": 200,
                "best_metric": 0.85,
                "wandb_run_url": None,
                "error_message": None,
            })
        )
        result = bridge.get_status()
        assert result.status == "training"
        assert result.current_epoch == 50

    @respx.mock
    def test_idle_status(self, bridge):
        respx.get(f"{BASE_URL}/status").mock(
            return_value=httpx.Response(200, json={
                "status": "idle",
                "current_epoch": None,
                "total_epochs": None,
                "best_metric": None,
                "wandb_run_url": None,
                "error_message": None,
            })
        )
        result = bridge.get_status()
        assert result.status == "idle"


class TestStopTraining:
    @respx.mock
    def test_successful_stop(self, bridge):
        respx.post(f"{BASE_URL}/stop").mock(
            return_value=httpx.Response(200, json={"message": "Stop signal sent"})
        )
        result = bridge.stop_training()
        assert result["message"] == "Stop signal sent"
