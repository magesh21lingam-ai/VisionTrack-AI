"""Tests for Stage 3 ModelManager, ReportService, and YOLO26n image detection."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import BACKEND_DIR, Settings, get_settings
from app.core.exceptions import BadRequestError, NotFoundError
from app.core.model_manager import ModelManager
from app.main import create_app
from app.services.report_service import ReportService


def _build_stage3_settings(tmp_path: Path, *, models_dir: Path | None = None) -> Settings:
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


def _encode_test_jpeg(width: int = 320, height: int = 240) -> bytes:
    canvas = np.full((height, width, 3), 210, dtype=np.uint8)
    cv2.rectangle(canvas, (40, 40), (180, 200), (40, 80, 160), thickness=-1)
    cv2.circle(canvas, (240, 120), 40, (30, 140, 50), thickness=-1)
    ok, encoded = cv2.imencode(".jpg", canvas)
    assert ok
    return encoded.tobytes()


def _minimal_mp4_bytes() -> bytes:
    return b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2mp41" + b"\x00" * 16


@pytest.fixture
def isolated_detection_app(tmp_path: Path) -> Iterator[tuple[TestClient, Settings, object]]:
    test_settings = _build_stage3_settings(tmp_path)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(application) as client:
        yield client, test_settings, application
    application.dependency_overrides.clear()


def test_model_manager_lazy_load_lru_eviction_and_unload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _build_stage3_settings(tmp_path)
    manager = ModelManager(settings)
    unloaded_events: list[str] = []
    gc_calls: list[int] = []
    monkeypatch.setattr("app.core.model_manager.gc.collect", lambda: gc_calls.append(1) or 0)

    assert manager.loaded_models() == []

    manager.register("model_a", lambda: {"name": "A"}, lambda m: unloaded_events.append(m["name"]))
    manager.register("model_b", lambda: {"name": "B"}, lambda m: unloaded_events.append(m["name"]))
    assert manager.loaded_models() == []

    loaded_a = manager.get_or_load("model_a")
    assert loaded_a == {"name": "A"}
    assert manager.loaded_models() == ["model_a"]

    loaded_b = manager.get_or_load("model_b")
    assert loaded_b == {"name": "B"}
    assert manager.loaded_models() == ["model_b"]
    assert unloaded_events == ["A"]
    assert len(gc_calls) >= 1

    manager.unload_all()
    assert manager.loaded_models() == []
    assert unloaded_events == ["A", "B"]


def test_report_service_save_list_get_and_security(tmp_path: Path) -> None:
    settings = _build_stage3_settings(tmp_path)
    settings.ensure_directories()
    service = ReportService(settings)

    service.save_report(
        "rep_001",
        {"report_id": "rep_001", "report_type": "image_detection", "created_at": "2026-12-17T10:00:00+00:00"},
    )
    service.save_report(
        "rep_002",
        {"report_id": "rep_002", "report_type": "video_detection", "created_at": "2026-12-17T11:00:00+00:00"},
    )

    loaded = service.get_report("rep_001")
    assert loaded["report_id"] == "rep_001"
    assert list(settings.temp_dir.iterdir()) == []

    listed = service.list_reports(limit=10, offset=0)
    assert listed.total == 2
    assert [item.report_id for item in listed.items] == ["rep_002", "rep_001"]

    filtered = service.list_reports(report_type="image_detection")
    assert filtered.total == 1
    assert filtered.items[0].report_id == "rep_001"

    with pytest.raises(NotFoundError):
        service.get_report("missing_report_id")

    for bad_id in ("../secret", "sub/file", "..\\secret", ".hidden"):
        with pytest.raises(BadRequestError):
            service.get_report(bad_id)


def test_analyze_image_validation_and_error_cases(
    isolated_detection_app: tuple[TestClient, Settings, object],
) -> None:
    client, _settings, _app = isolated_detection_app

    missing = client.post(
        "/api/v1/image/analyze",
        json={"media_id": "00000000000000000000000000000000"},
    )
    assert missing.status_code == 404

    video_upload = client.post(
        "/api/v1/media/upload",
        files={"file": ("clip.mp4", _minimal_mp4_bytes(), "video/mp4")},
    )
    assert video_upload.status_code == 201
    video_id = video_upload.json()["media_id"]

    wrong_type = client.post("/api/v1/image/analyze", json={"media_id": video_id})
    assert wrong_type.status_code == 400

    invalid_conf = client.post(
        "/api/v1/image/analyze",
        json={"media_id": video_id, "conf_threshold": 0.0},
    )
    assert invalid_conf.status_code == 422

    invalid_imgsz = client.post(
        "/api/v1/image/analyze",
        json={"media_id": video_id, "imgsz": 16},
    )
    assert invalid_imgsz.status_code == 422

    img_upload = client.post(
        "/api/v1/media/upload",
        files={"file": ("sample.jpg", _encode_test_jpeg(), "image/jpeg")},
    )
    assert img_upload.status_code == 201
    missing_weights = client.post(
        "/api/v1/image/analyze",
        json={"media_id": img_upload.json()["media_id"]},
    )
    assert missing_weights.status_code == 503


def test_real_yolo26n_image_detection_end_to_end(tmp_path: Path) -> None:
    real_models_dir = (BACKEND_DIR / "models").resolve()
    weights_file = real_models_dir / "yolo26n.pt"
    if not weights_file.is_file():
        pytest.skip("Pretrained yolo26n.pt weights file is absent.")

    test_settings = _build_stage3_settings(tmp_path, models_dir=real_models_dir)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings

    original_bytes = _encode_test_jpeg(width=320, height=240)

    try:
        with TestClient(application) as client:
            health_before = client.get("/api/v1/health").json()
            assert health_before["loaded_models"] == []

            upload_res = client.post(
                "/api/v1/media/upload",
                files={"file": ("site_frame.jpg", original_bytes, "image/jpeg")},
            )
            assert upload_res.status_code == 201
            uploaded = upload_res.json()
            media_id = uploaded["media_id"]
            original_upload_path = test_settings.uploads_dir / uploaded["stored_filename"]

            analyze_res = client.post(
                "/api/v1/image/analyze",
                json={"media_id": media_id, "imgsz": 320, "conf_threshold": 0.25},
            )
            assert analyze_res.status_code == 200
            data = analyze_res.json()

            assert data["media_id"] == media_id
            assert data["model_name"] == "yolo26n.pt"
            assert data["device"] == "cpu"
            assert data["used_nms"] is False
            assert data["image_width"] == 320
            assert data["image_height"] == 240
            assert data["inference_ms"] > 0.0
            assert data["detection_count"] == len(data["detections"])
            assert sum(data["class_counts"].values()) == data["detection_count"]
            assert data["annotated_url"].startswith("/api/v1/files/outputs/")

            output_filename = data["annotated_url"].rsplit("/", maxsplit=1)[-1]
            assert (test_settings.outputs_dir / output_filename).is_file()
            assert original_upload_path.read_bytes() == original_bytes
            assert (test_settings.reports_dir / f"{data['report_id']}.json").is_file()
            assert list(test_settings.temp_dir.iterdir()) == []

            annotated_fetch = client.get(data["annotated_url"])
            assert annotated_fetch.status_code == 200
            assert annotated_fetch.content.startswith(b"\xff\xd8\xff")

            health_after = client.get("/api/v1/health").json()
            assert "yolo26n" in health_after["loaded_models"]

            reports_list = client.get("/api/v1/reports?report_type=image_detection")
            assert reports_list.status_code == 200
            assert reports_list.json()["total"] == 1
            assert reports_list.json()["items"][0]["report_id"] == data["report_id"]

            report_detail = client.get(f"/api/v1/reports/{data['report_id']}")
            assert report_detail.status_code == 200
            assert report_detail.json()["report_id"] == data["report_id"]

            missing_report = client.get("/api/v1/reports/does_not_exist")
            assert missing_report.status_code == 404

        assert application.state.model_manager.loaded_models() == []
    finally:
        application.dependency_overrides.clear()
