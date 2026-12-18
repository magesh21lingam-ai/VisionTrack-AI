"""Tests for optional open-vocabulary YOLOE-26s detection, prompt validation, and caching."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import BACKEND_DIR, Settings, get_settings
from app.main import create_app
from app.schemas.detection import ImageAnalysisRequest


def _build_yoloe_settings(tmp_path: Path, *, models_dir: Path | None = None) -> Settings:
    storage_root = tmp_path / "storage"
    return Settings(
        storage_root=storage_root,
        uploads_dir=storage_root / "uploads",
        outputs_dir=storage_root / "outputs",
        reports_dir=storage_root / "reports",
        temp_dir=storage_root / "temp",
        models_dir=models_dir if models_dir is not None else (tmp_path / "models"),
        max_active_models=1,
    )


def _encode_test_jpeg(width: int = 240, height: int = 180) -> bytes:
    canvas = np.full((height, width, 3), 210, dtype=np.uint8)
    cv2.rectangle(canvas, (30, 30), (140, 150), (35, 90, 175), thickness=-1)
    ok, encoded = cv2.imencode(".jpg", canvas)
    assert ok
    return encoded.tobytes()


@pytest.fixture
def isolated_yoloe_app(tmp_path: Path) -> Iterator[tuple[TestClient, Settings]]:
    test_settings = _build_yoloe_settings(tmp_path)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(application) as client:
        yield client, test_settings
    application.dependency_overrides.clear()


def test_custom_classes_normalization_and_limits() -> None:
    req = ImageAnalysisRequest(
        media_id="abc",
        detector_model="yoloe26s",
        custom_classes=["  Person ", "coin", "Person", "", "   ", "  gold coin  ", "coin"],
    )
    assert req.custom_classes == ["Person", "coin", "gold coin"]

    # > 30 prompts rejected
    with pytest.raises(ValidationError):
        ImageAnalysisRequest(
            media_id="abc",
            detector_model="yoloe26s",
            custom_classes=[f"class_{i}" for i in range(31)],
        )

    # > 40 chars rejected
    with pytest.raises(ValidationError):
        ImageAnalysisRequest(
            media_id="abc",
            detector_model="yoloe26s",
            custom_classes=["a" * 41],
        )


def test_yoloe_validation_across_routes_and_503_when_missing(
    isolated_yoloe_app: tuple[TestClient, Settings],
) -> None:
    client, _settings = isolated_yoloe_app

    # 422 when detector_model="yoloe26s" without custom_classes or with blanks only
    for endpoint, extra_body in [
        ("/api/v1/image/analyze", {}),
        ("/api/v1/video/analyze", {}),
        ("/api/v1/video/track", {}),
        ("/api/v1/tracking/target", {"track_id": 1}),
    ]:
        res_none = client.post(
            endpoint,
            json={"media_id": "00000000000000000000000000000000", "detector_model": "yoloe26s", **extra_body},
        )
        assert res_none.status_code == 422

        res_blanks = client.post(
            endpoint,
            json={
                "media_id": "00000000000000000000000000000000",
                "detector_model": "yoloe26s",
                "custom_classes": ["  ", ""],
                **extra_body,
            },
        )
        assert res_blanks.status_code == 422

    # Missing yoloe-26s-seg.pt -> 503
    up = client.post(
        "/api/v1/media/upload",
        files={"file": ("probe.jpg", _encode_test_jpeg(), "image/jpeg")},
    )
    assert up.status_code == 201
    media_id = up.json()["media_id"]

    missing_weights = client.post(
        "/api/v1/image/analyze",
        json={
            "media_id": media_id,
            "detector_model": "yoloe26s",
            "custom_classes": ["person", "hand"],
        },
    )
    assert missing_weights.status_code == 503


def test_real_yoloe26s_image_detection_prompt_switching_and_eviction(tmp_path: Path) -> None:
    real_models_dir = (BACKEND_DIR / "models").resolve()
    yoloe_weights = real_models_dir / "yoloe-26s-seg.pt"
    mobileclip_file = (BACKEND_DIR / "mobileclip2_b.ts").resolve()
    if not yoloe_weights.is_file() or not mobileclip_file.is_file():
        pytest.skip("YOLOE-26s weights or mobileclip2_b.ts encoder are absent.")

    test_settings = _build_yoloe_settings(tmp_path, models_dir=real_models_dir)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings

    try:
        with TestClient(application) as client:
            up = client.post(
                "/api/v1/media/upload",
                files={"file": ("scene.jpg", _encode_test_jpeg(240, 180), "image/jpeg")},
            )
            assert up.status_code == 201
            media_id = up.json()["media_id"]

            # 1. First prompt set
            res1 = client.post(
                "/api/v1/image/analyze",
                json={
                    "media_id": media_id,
                    "detector_model": "yoloe26s",
                    "custom_classes": ["person", "coin"],
                    "imgsz": 320,
                    "conf_threshold": 0.25,
                },
            )
            assert res1.status_code == 200
            d1 = res1.json()
            assert d1["detector_model"] == "yoloe26s"
            assert d1["model_name"] == "yoloe-26s-seg.pt"
            assert d1["custom_classes"] == ["person", "coin"]
            assert d1["inference_ms"] > 0.0
            assert d1["detection_count"] == len(d1["detections"])

            report1 = client.get(f"/api/v1/reports/{d1['report_id']}").json()
            assert report1["detector_model"] == "yoloe26s"
            assert report1["custom_classes"] == ["person", "coin"]
            assert any("MobileCLIP" in note for note in report1.get("notes", []))

            health1 = client.get("/api/v1/health").json()
            assert health1["loaded_models"] == ["yoloe26s"]

            # 2. Switch prompts back-to-back on cached instance
            res2 = client.post(
                "/api/v1/image/analyze",
                json={
                    "media_id": media_id,
                    "detector_model": "yoloe26s",
                    "custom_classes": ["wristwatch", "hand"],
                    "imgsz": 320,
                    "conf_threshold": 0.25,
                },
            )
            assert res2.status_code == 200
            d2 = res2.json()
            assert d2["custom_classes"] == ["wristwatch", "hand"]
            assert d2["detection_count"] == len(d2["detections"])

            health2 = client.get("/api/v1/health").json()
            assert health2["loaded_models"] == ["yoloe26s"]
            assert len(health2["loaded_models"]) <= 1

            # 3. Switch to default yolo26n -> evicts yoloe26s (MAX_ACTIVE_MODELS=1)
            if (real_models_dir / "yolo26n.pt").is_file():
                res3 = client.post(
                    "/api/v1/image/analyze",
                    json={"media_id": media_id, "detector_model": "yolo26n", "imgsz": 320},
                )
                assert res3.status_code == 200
                health3 = client.get("/api/v1/health").json()
                assert health3["loaded_models"] == ["yolo26n"]
    finally:
        application.dependency_overrides.clear()


def test_yoloe26s_prompt_free_loads_without_calling_set_classes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.model_manager import ModelManager
    from app.services.detector_loader import load_detector_for_request

    req = ImageAnalysisRequest(media_id="abc", detector_model="yoloe26s_pf")
    assert req.detector_model == "yoloe26s_pf"
    assert req.custom_classes is None

    loaded_paths: list[str] = []

    class _DummyPromptFreeYOLOE:
        def __init__(self, weights_arg: str) -> None:
            loaded_paths.append(weights_arg)
            self.predictor = None
            self.set_classes_called = False

        def set_classes(self, *_args: object, **_kwargs: object) -> None:
            self.set_classes_called = True
            raise AssertionError("set_classes() must not be called on prompt-free checkpoints.")

    import ultralytics

    monkeypatch.setattr(ultralytics, "YOLOE", _DummyPromptFreeYOLOE)

    test_settings = _build_yoloe_settings(tmp_path)
    manager = ModelManager(test_settings)
    model, model_key, filename = load_detector_for_request(
        test_settings,
        manager,
        "yoloe26s_pf",
        custom_classes=None,
    )

    assert model_key == "yoloe26s_pf"
    assert filename == "yoloe-26s-seg-pf.pt"
    assert loaded_paths == [str((test_settings.models_dir / "yoloe-26s-seg-pf.pt").resolve())]
    assert model.set_classes_called is False
    assert manager.loaded_models() == ["yoloe26s_pf"]
