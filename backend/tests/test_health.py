"""Tests for Stage 2A configuration, exception formatting, and health endpoint."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.config import BACKEND_DIR, get_settings
from app.main import app


def test_health_endpoint_returns_expected_payload() -> None:
    """GET /api/v1/health returns 200 with grounded runtime configuration."""
    with TestClient(app) as client:
        response = client.get("/api/v1/health")

    assert response.status_code == 200
    payload = response.json()

    expected_keys = {
        "status",
        "app_name",
        "app_env",
        "device",
        "cpu_threads",
        "max_active_models",
        "loaded_models",
        "memory_mb",
        "sam2_enabled",
        "realesrgan_enabled",
        "gfpgan_enabled",
    }
    assert expected_keys.issubset(payload.keys())
    assert payload["status"] == "ok"
    assert payload["app_name"] == "VisionTrack AI"
    assert payload["device"] == "cpu"
    assert payload["cpu_threads"] == 4
    assert payload["max_active_models"] == 1
    assert payload["loaded_models"] == []
    assert payload["memory_mb"] is None
    assert payload["sam2_enabled"] is False
    assert payload["realesrgan_enabled"] is False
    assert payload["gfpgan_enabled"] is False


def test_health_endpoint_allows_frontend_cors_origin() -> None:
    """CORS headers permit requests from the Vite dev origin http://localhost:5173."""
    origin = "http://localhost:5173"
    with TestClient(app) as client:
        response = client.get("/api/v1/health", headers={"Origin": origin})

    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == origin
    assert response.headers.get("access-control-allow-credentials") == "true"


def test_settings_resolve_paths_relative_to_backend_dir() -> None:
    """Storage and model paths resolve cleanly relative to BACKEND_DIR."""
    settings = get_settings()

    assert settings.uploads_dir == (BACKEND_DIR / "storage" / "uploads").resolve()
    assert settings.outputs_dir == (BACKEND_DIR / "storage" / "outputs").resolve()
    assert settings.reports_dir == (BACKEND_DIR / "storage" / "reports").resolve()
    assert settings.temp_dir == (BACKEND_DIR / "storage" / "temp").resolve()
    assert settings.models_dir == (BACKEND_DIR / "models").resolve()
    assert ".jpg" in settings.allowed_image_extensions
    assert ".mp4" in settings.allowed_video_extensions
    assert "http://localhost:5173" in settings.cors_origins


def test_unknown_route_returns_clean_json_error() -> None:
    """HTTP errors use the standardized structured JSON error envelope."""
    with TestClient(app) as client:
        response = client.get("/api/v1/nonexistent")

    assert response.status_code == 404
    body = response.json()
    assert "error" in body
    assert body["error"]["code"] == "http_404"
    assert "traceback" not in response.text.lower()
