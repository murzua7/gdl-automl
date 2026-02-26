"""HTTP client for communicating with the Colab FastAPI worker."""

from __future__ import annotations

import httpx

from core.schemas import (
    HealthResponse,
    StatusResponse,
    TrainRequest,
    TrainResponse,
)


class ColabConnectionError(Exception):
    """Raised when the Colab worker is unreachable."""


class ColabBridge:
    """Synchronous HTTP client for the Colab FastAPI server."""

    def __init__(self, base_url: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client = httpx.Client(timeout=timeout)

    def health_check(self) -> HealthResponse:
        """GET /health — verify Colab is reachable and check GPU status."""
        try:
            resp = self._client.get(f"{self.base_url}/health")
            resp.raise_for_status()
            return HealthResponse(**resp.json())
        except (httpx.ConnectError, httpx.TimeoutException) as e:
            raise ColabConnectionError(
                "Cannot reach Colab worker. Check that the notebook is running "
                "and the ngrok URL is correct."
            ) from e
        except httpx.HTTPStatusError as e:
            raise ColabConnectionError(
                f"Colab returned HTTP {e.response.status_code}: {e.response.text}"
            ) from e

    def start_training(self, request: TrainRequest) -> TrainResponse:
        """POST /train — send training configuration to Colab."""
        try:
            resp = self._client.post(
                f"{self.base_url}/train",
                json=request.model_dump(),
            )
            resp.raise_for_status()
            return TrainResponse(**resp.json())
        except (httpx.ConnectError, httpx.TimeoutException) as e:
            raise ColabConnectionError(
                "Lost connection to Colab while starting training."
            ) from e
        except httpx.HTTPStatusError as e:
            raise ColabConnectionError(
                f"Training request failed with HTTP {e.response.status_code}: "
                f"{e.response.text}"
            ) from e

    def get_status(self) -> StatusResponse:
        """GET /status — poll current training progress."""
        try:
            resp = self._client.get(f"{self.base_url}/status")
            resp.raise_for_status()
            return StatusResponse(**resp.json())
        except (httpx.ConnectError, httpx.TimeoutException) as e:
            raise ColabConnectionError(
                "Cannot reach Colab for status update."
            ) from e
        except httpx.HTTPStatusError as e:
            raise ColabConnectionError(
                f"Status check failed with HTTP {e.response.status_code}"
            ) from e

    def stop_training(self) -> dict:
        """POST /stop — request graceful training stop."""
        try:
            resp = self._client.post(f"{self.base_url}/stop")
            resp.raise_for_status()
            return resp.json()
        except (httpx.ConnectError, httpx.TimeoutException) as e:
            raise ColabConnectionError(
                "Cannot reach Colab to send stop signal."
            ) from e
        except httpx.HTTPStatusError as e:
            raise ColabConnectionError(
                f"Stop request failed with HTTP {e.response.status_code}"
            ) from e

    def close(self):
        self._client.close()
