"""Unit tests for read-only threat alert visual evidence and JPEG frame/crop endpoints."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import create_app
from app.schemas.analysis import ThreatAlertRecord
from app.schemas.detection import BoundingBox
from app.services.report_service import ReportService
from app.services.threat_service import ThreatService


def _build_test_settings(tmp_path: Path) -> Settings:
    storage_root = tmp_path / "storage"
    return Settings(
        storage_root=storage_root,
        uploads_dir=storage_root / "uploads",
        outputs_dir=storage_root / "outputs",
        reports_dir=storage_root / "reports",
        temp_dir=storage_root / "temp",
        models_dir=tmp_path / "models",
        max_active_models=1,
    )


def _create_synthetic_mp4(
    target_path: Path,
    *,
    width: int = 240,
    height: int = 160,
    fps: float = 5.0,
    frame_count: int = 10,
) -> bytes:
    writer = cv2.VideoWriter(
        str(target_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    assert writer.isOpened()
    try:
        for idx in range(frame_count):
            frame = np.full((height, width, 3), 170, dtype=np.uint8)
            x0 = 20 + idx * 10
            cv2.rectangle(frame, (x0, 35), (x0 + 50, 115), (25, 45, 200), thickness=-1)
            writer.write(frame)
    finally:
        writer.release()
    return target_path.read_bytes()


def _create_synthetic_png(target_path: Path, *, width: int = 220, height: int = 140) -> bytes:
    img = np.full((height, width, 3), 210, dtype=np.uint8)
    cv2.rectangle(img, (40, 30), (120, 100), (15, 110, 220), thickness=-1)
    assert cv2.imwrite(str(target_path), img)
    return target_path.read_bytes()


def _decode_jpeg(payload: bytes) -> np.ndarray:
    arr = np.frombuffer(payload, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.size > 0
    return decoded


@pytest.fixture
def isolated_evidence_app(tmp_path: Path) -> Iterator[tuple[TestClient, Settings]]:
    test_settings = _build_test_settings(tmp_path)
    test_settings.ensure_directories()
    test_settings.models_dir.mkdir(parents=True, exist_ok=True)
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings
    try:
        with TestClient(application) as client:
            yield client, test_settings
    finally:
        application.dependency_overrides.clear()


def test_video_alert_evidence_and_jpeg_full_and_crop(
    isolated_evidence_app: tuple[TestClient, Settings],
    tmp_path: Path,
) -> None:
    client, settings = isolated_evidence_app

    video_bytes = _create_synthetic_mp4(tmp_path / "evidence.mp4", width=240, height=160, fps=5.0, frame_count=10)
    up = client.post("/api/v1/media/upload", files={"file": ("evidence.mp4", video_bytes, "video/mp4")})
    assert up.status_code == 201
    media_id = up.json()["media_id"]

    # Create stub annotated video file in outputs/
    ann_name = f"{media_id}_repvid_annotated.mp4"
    _create_synthetic_mp4(settings.outputs_dir / ann_name, width=240, height=160, fps=5.0, frame_count=10)

    # Report without explicit timestamp_seconds in per_frame -> tests FPS fallback timestamp computation
    report_service = ReportService(settings)
    report_id = "repvid001"
    report_service.save_report(
        report_id,
        {
            "report_id": report_id,
            "report_type": "video_detection",
            "media_id": media_id,
            "output_url": f"/api/v1/files/outputs/{ann_name}",
            "video_metadata": {"width": 240, "height": 160, "fps": 5.0, "frame_count": 10},
            "per_frame": [
                {
                    "frame_index": 5,
                    "detections": [
                        {
                            "class_id": 43,
                            "class_name": "knife",
                            "confidence": 0.78,
                            "bbox": {"x1": 70.0, "y1": 35.0, "x2": 120.0, "y2": 115.0},
                        }
                    ],
                }
            ],
            "created_at": "2026-12-21T00:00:00+00:00",
        },
    )

    scan = client.post(f"/api/v1/threats/scan/{report_id}", json={"watchlist_classes": ["knife"], "min_confidence": 0.5})
    assert scan.status_code == 200
    alert_id = scan.json()["alerts"][0]["alert_id"]

    ev_res = client.get(f"/api/v1/threats/alerts/{alert_id}/evidence")
    assert ev_res.status_code == 200
    ev = ev_res.json()
    assert ev["alert_id"] == alert_id
    assert ev["report_id"] == report_id
    assert ev["report_type"] == "video_detection"
    assert ev["frame_index"] == 5
    assert ev["timestamp_seconds"] == pytest.approx(1.0, abs=1e-3)  # frame 5 / 5.0 fps
    assert ev["frame_width"] == 240
    assert ev["frame_height"] == 160
    assert ev["snapshot_url"] == f"/api/v1/threats/alerts/{alert_id}/frame?mode=full"
    assert ev["crop_url"] == f"/api/v1/threats/alerts/{alert_id}/frame?mode=crop"
    assert ev["annotated_media_url"] == f"/api/v1/files/outputs/{ann_name}"
    assert ev["original_media_url"].startswith("/api/v1/files/uploads/")
    assert ev["source_kind"] == "original"

    full_res = client.get(ev["snapshot_url"])
    assert full_res.status_code == 200
    assert full_res.headers["content-type"] == "image/jpeg"
    assert "max-age=300" in full_res.headers.get("cache-control", "")
    full_img = _decode_jpeg(full_res.content)
    assert full_img.shape[:2] == (160, 240)

    crop_res = client.get(ev["crop_url"])
    assert crop_res.status_code == 200
    assert crop_res.headers["content-type"] == "image/jpeg"
    crop_img = _decode_jpeg(crop_res.content)
    ch, cw = crop_img.shape[:2]
    assert 0 < cw <= 240
    assert 0 < ch <= 160
    assert (cw, ch) < (240, 160)


def test_image_alert_evidence_fallback_and_oob_bbox_clamping(
    isolated_evidence_app: tuple[TestClient, Settings],
    tmp_path: Path,
) -> None:
    client, settings = isolated_evidence_app

    png_bytes = _create_synthetic_png(tmp_path / "still.png", width=220, height=140)
    up = client.post("/api/v1/media/upload", files={"file": ("still.png", png_bytes, "image/png")})
    assert up.status_code == 201
    media_id = up.json()["media_id"]

    report_service = ReportService(settings)
    report_id = "repimg001"
    report_service.save_report(
        report_id,
        {
            "report_id": report_id,
            "report_type": "image_detection",
            "media_id": media_id,
            "image_width": 220,
            "image_height": 140,
            "detections": [
                {
                    "class_id": 76,
                    "class_name": "scissors",
                    "confidence": 0.85,
                    "bbox": {"x1": 40.0, "y1": 30.0, "x2": 120.0, "y2": 100.0},
                }
            ],
            "created_at": "2026-12-21T00:00:00+00:00",
        },
    )

    scan = client.post(f"/api/v1/threats/scan/{report_id}", json={"watchlist_classes": ["scissors"], "min_confidence": 0.5})
    assert scan.status_code == 200
    alert_id = scan.json()["alerts"][0]["alert_id"]

    ev = client.get(f"/api/v1/threats/alerts/{alert_id}/evidence").json()
    assert ev["report_type"] == "image_detection"
    assert ev["frame_index"] is None
    assert ev["timestamp_seconds"] is None
    assert ev["frame_width"] == 220
    assert ev["frame_height"] == 140

    img_full = _decode_jpeg(client.get(ev["snapshot_url"]).content)
    assert img_full.shape[:2] == (140, 220)
    img_crop = _decode_jpeg(client.get(ev["crop_url"]).content)
    assert 0 < img_crop.shape[1] < 220
    assert 0 < img_crop.shape[0] < 140

    # Persist an out-of-bounds bbox alert + malicious output_url directly and verify clamping & traversal rejection
    threat_service = ThreatService(settings=settings, report_service=report_service)
    oob_report_id = "repoob001"
    report_service.save_report(
        oob_report_id,
        {
            "report_id": oob_report_id,
            "report_type": "image_detection",
            "media_id": media_id,
            "output_url": "/api/v1/files/outputs/../../etc/passwd",
            "image_width": 220,
            "image_height": 140,
            "detections": [],
            "created_at": "2026-12-21T00:00:00+00:00",
        },
    )
    oob_alert = ThreatAlertRecord(
        alert_id="oob_alert_1",
        source_report_id=oob_report_id,
        media_id=media_id,
        class_name="knife",
        confidence=0.62,
        bbox=BoundingBox(x1=-25.0, y1=130.0, x2=290.0, y2=210.0),
        frame_index=None,
        timestamp_seconds=None,
        status="pending",
        created_at="2026-12-21T00:00:00+00:00",
        caveat="Test caveat",
    )
    threat_service._save_alert(oob_alert)

    oob_ev = client.get("/api/v1/threats/alerts/oob_alert_1/evidence").json()
    assert oob_ev["annotated_media_url"] is None  # Traversal path cleanly rejected!
    assert _decode_jpeg(client.get("/api/v1/threats/alerts/oob_alert_1/frame?mode=full").content).shape[:2] == (140, 220)
    assert _decode_jpeg(client.get("/api/v1/threats/alerts/oob_alert_1/frame?mode=crop").content).size > 0


def test_missing_alert_and_traversal_errors(
    isolated_evidence_app: tuple[TestClient, Settings],
) -> None:
    client, _settings = isolated_evidence_app

    assert client.get("/api/v1/threats/alerts/nonexistent123/evidence").status_code == 404
    assert client.get("/api/v1/threats/alerts/nonexistent123/frame?mode=full").status_code == 404
    assert client.get("/api/v1/threats/alerts/..%2Fsecret/evidence").status_code in (400, 404)
    assert client.get("/api/v1/threats/alerts/bad$id/frame").status_code == 400
