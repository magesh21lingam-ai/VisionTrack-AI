"""Tests for Stage 7 visibility assessment, HSV colour analysis, threat alerts, and enhancement stub."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import create_app
from app.services.color_service import classify_hsv_pixels


def _build_stage7_settings(tmp_path: Path) -> Settings:
    storage_root = tmp_path / "storage"
    return Settings(
        storage_root=storage_root,
        uploads_dir=storage_root / "uploads",
        outputs_dir=storage_root / "outputs",
        reports_dir=storage_root / "reports",
        temp_dir=storage_root / "temp",
        models_dir=tmp_path / "models",
    )


def _encode_png(image_bgr: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image_bgr)
    assert ok
    return encoded.tobytes()


def _make_textured_image(width: int = 128, height: int = 128) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(0, height, 8):
        for x in range(0, width, 8):
            if ((x // 8) + (y // 8)) % 2 == 0:
                img[y : y + 8, x : x + 8] = (230, 230, 230)
            else:
                img[y : y + 8, x : x + 8] = (30, 30, 30)
    return img


@pytest.fixture
def isolated_stage7_app(tmp_path: Path) -> Iterator[tuple[TestClient, Settings]]:
    test_settings = _build_stage7_settings(tmp_path)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(application) as client:
        yield client, test_settings
    application.dependency_overrides.clear()


def test_visibility_sharp_vs_blurry_tiny_dark_uniform_and_roi_validation(
    isolated_stage7_app: tuple[TestClient, Settings],
) -> None:
    client, _settings = isolated_stage7_app

    sharp_img = _make_textured_image(128, 128)
    blurred_img = cv2.GaussianBlur(sharp_img, (21, 21), 7.0)
    tiny_img = _make_textured_image(40, 40)
    dark_img = np.full((128, 128, 3), 15, dtype=np.uint8)
    dark_img[20:40, 20:40] = (30, 30, 30)
    uniform_img = np.full((128, 128, 3), 128, dtype=np.uint8)

    def _upload(name: str, arr: np.ndarray) -> str:
        res = client.post(
            "/api/v1/media/upload",
            files={"file": (name, _encode_png(arr), "image/png")},
        )
        assert res.status_code == 201
        return res.json()["media_id"]

    sharp_id = _upload("sharp.png", sharp_img)
    blur_id = _upload("blur.png", blurred_img)
    tiny_id = _upload("tiny.png", tiny_img)
    dark_id = _upload("dark.png", dark_img)
    uniform_id = _upload("uniform.png", uniform_img)

    sharp_res = client.post("/api/v1/visibility/analyze", json={"media_id": sharp_id})
    assert sharp_res.status_code == 200
    sharp_region = sharp_res.json()["results"][0]
    assert sharp_region["is_blurry"] is False
    assert sharp_region["overall_status"] == "clear"

    blur_res = client.post("/api/v1/visibility/analyze", json={"media_id": blur_id})
    assert blur_res.status_code == 200
    blur_region = blur_res.json()["results"][0]
    assert blur_region["laplacian_variance"] < sharp_region["laplacian_variance"]
    assert blur_region["is_blurry"] is True

    tiny_res = client.post("/api/v1/visibility/analyze", json={"media_id": tiny_id})
    assert tiny_res.status_code == 200
    tiny_region = tiny_res.json()["results"][0]
    assert tiny_region["is_low_resolution"] is True
    assert tiny_region["obstruction_suspected"] is False

    dark_res = client.post("/api/v1/visibility/analyze", json={"media_id": dark_id})
    assert dark_res.status_code == 200
    assert dark_res.json()["results"][0]["is_dark"] is True

    uniform_res = client.post("/api/v1/visibility/analyze", json={"media_id": uniform_id})
    assert uniform_res.status_code == 200
    uniform_region = uniform_res.json()["results"][0]
    assert uniform_region["is_low_resolution"] is False
    assert uniform_region["obstruction_suspected"] is True
    assert "possible_obstruction" in uniform_region["issues"]

    # Invalid ROI box (x2 <= x1) -> 422, out-of-bounds -> 400
    assert (
        client.post(
            "/api/v1/visibility/analyze",
            json={"media_id": sharp_id, "roi_bbox": {"x1": 50, "y1": 10, "x2": 50, "y2": 80}},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/visibility/analyze",
            json={"media_id": sharp_id, "roi_bbox": {"x1": 500, "y1": 500, "x2": 600, "y2": 600}},
        ).status_code
        == 400
    )


def test_visibility_assessment_from_image_detection_report(
    isolated_stage7_app: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_stage7_app

    canvas = np.full((160, 200, 3), 128, dtype=np.uint8)
    canvas[10:90, 10:90] = _make_textured_image(80, 80)
    canvas[100:130, 120:150] = _make_textured_image(30, 30)

    up = client.post("/api/v1/media/upload", files={"file": ("scene.png", _encode_png(canvas), "image/png")})
    assert up.status_code == 201
    media_id = up.json()["media_id"]

    source_report_id = "vis_src_report_01"
    (settings.reports_dir / f"{source_report_id}.json").write_text(
        json.dumps(
            {
                "report_id": source_report_id,
                "report_type": "image_detection",
                "media_id": media_id,
                "created_at": "2026-12-17T10:00:00+00:00",
                "detections": [
                    {
                        "class_id": 2,
                        "class_name": "car",
                        "confidence": 0.9,
                        "bbox": {"x1": 10, "y1": 10, "x2": 90, "y2": 90},
                    },
                    {
                        "class_id": 0,
                        "class_name": "person",
                        "confidence": 0.85,
                        "bbox": {"x1": 120, "y1": 100, "x2": 150, "y2": 130},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    res = client.post(
        "/api/v1/visibility/analyze",
        json={"media_id": media_id, "report_id": source_report_id},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["source_report_id"] == source_report_id
    assert len(body["results"]) == 2
    assert body["results"][0]["label"] == "car #1"
    assert body["results"][0]["is_low_resolution"] is False
    assert body["results"][1]["label"] == "person #2"
    assert body["results"][1]["is_low_resolution"] is True
    assert (settings.reports_dir / f"{body['report_id']}.json").is_file()


def test_color_classification_analyze_and_filter_workflow(
    isolated_stage7_app: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_stage7_app

    # Unit checks for pure HSV patches
    for bgr, expected in [
        ((0, 0, 255), "red"),
        ((255, 0, 0), "blue"),
        ((0, 255, 0), "green"),
        ((255, 255, 255), "white"),
        ((0, 0, 0), "black"),
    ]:
        patch = np.full((32, 32, 3), bgr, dtype=np.uint8)
        dom, shares = classify_hsv_pixels(patch, top_k=3)
        assert dom == expected
        assert shares[0].fraction == pytest.approx(1.0)

    # Synthetic scene with a red region and a blue region
    scene = np.full((120, 200, 3), 240, dtype=np.uint8)
    scene[20:80, 15:85] = (0, 0, 240)
    scene[20:80, 110:180] = (240, 0, 0)
    original_bytes = _encode_png(scene)

    up = client.post("/api/v1/media/upload", files={"file": ("vehicles.png", original_bytes, "image/png")})
    assert up.status_code == 201
    uploaded = up.json()
    media_id = uploaded["media_id"]
    upload_path = settings.uploads_dir / uploaded["stored_filename"]

    analyze_res = client.post(
        "/api/v1/color/analyze",
        json={"media_id": media_id, "roi_bbox": {"x1": 15, "y1": 20, "x2": 85, "y2": 80}},
    )
    assert analyze_res.status_code == 200
    analyze_data = analyze_res.json()
    assert analyze_data["dominant_color"] == "red"
    assert "lighting" in analyze_data["approximate_note"].lower()

    source_report_id = "color_src_report_01"
    (settings.reports_dir / f"{source_report_id}.json").write_text(
        json.dumps(
            {
                "report_id": source_report_id,
                "report_type": "image_detection",
                "media_id": media_id,
                "created_at": "2026-12-17T10:00:00+00:00",
                "detections": [
                    {
                        "class_id": 2,
                        "class_name": "car",
                        "confidence": 0.91,
                        "bbox": {"x1": 15, "y1": 20, "x2": 85, "y2": 80},
                    },
                    {
                        "class_id": 2,
                        "class_name": "car",
                        "confidence": 0.89,
                        "bbox": {"x1": 110, "y1": 20, "x2": 180, "y2": 80},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    filter_res = client.post(
        "/api/v1/color/filter",
        json={
            "report_id": source_report_id,
            "target_color": "red",
            "min_color_fraction": 0.5,
            "save_annotated": True,
        },
    )
    assert filter_res.status_code == 200
    filtered = filter_res.json()
    assert filtered["total_inspected"] == 2
    assert filtered["match_count"] == 1
    assert filtered["matches"][0]["dominant_color"] == "red"
    assert filtered["annotated_url"].startswith("/api/v1/files/outputs/")

    out_fetch = client.get(filtered["annotated_url"])
    assert out_fetch.status_code == 200
    assert out_fetch.content.startswith(b"\xff\xd8\xff")
    assert upload_path.read_bytes() == original_bytes


def test_threat_scan_deduplication_and_human_review_workflow(
    isolated_stage7_app: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_stage7_app

    cfg = client.get("/api/v1/threats/config")
    assert cfg.status_code == 200
    cfg_data = cfg.json()
    assert cfg_data["default_watchlist_classes"] == ["knife", "scissors", "baseball bat"]
    assert "human verification" in cfg_data["caveat"].lower()

    source_report_id = "threat_src_report_01"
    (settings.reports_dir / f"{source_report_id}.json").write_text(
        json.dumps(
            {
                "report_id": source_report_id,
                "report_type": "image_detection",
                "media_id": "cccccccccccccccccccccccccccccccc",
                "created_at": "2026-12-17T10:00:00+00:00",
                "detections": [
                    {
                        "class_id": 43,
                        "class_name": "knife",
                        "confidence": 0.82,
                        "bbox": {"x1": 10, "y1": 15, "x2": 60, "y2": 80},
                    },
                    {
                        "class_id": 0,
                        "class_name": "person",
                        "confidence": 0.94,
                        "bbox": {"x1": 70, "y1": 10, "x2": 140, "y2": 150},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    scan1 = client.post(f"/api/v1/threats/scan/{source_report_id}", json={})
    assert scan1.status_code == 200
    s1 = scan1.json()
    assert s1["created_count"] == 1
    assert s1["skipped_existing_count"] == 0
    alert_id = s1["alerts"][0]["alert_id"]
    assert s1["alerts"][0]["class_name"] == "knife"
    assert s1["alerts"][0]["status"] == "pending"

    # Re-scanning deduplicates cleanly
    scan2 = client.post(f"/api/v1/threats/scan/{source_report_id}", json={})
    assert scan2.status_code == 200
    s2 = scan2.json()
    assert s2["created_count"] == 0
    assert s2["skipped_existing_count"] == 1

    listed = client.get("/api/v1/threats/alerts?status=pending")
    assert listed.status_code == 200
    assert listed.json()["total"] == 1

    fetched = client.get(f"/api/v1/threats/alerts/{alert_id}")
    assert fetched.status_code == 200
    assert fetched.json()["alert_id"] == alert_id

    reviewed = client.patch(
        f"/api/v1/threats/alerts/{alert_id}/review",
        json={"decision": "confirmed", "reviewer_name": "Operator Alpha", "review_note": "Verified in crop"},
    )
    assert reviewed.status_code == 200
    rev_data = reviewed.json()
    assert rev_data["status"] == "confirmed"
    assert rev_data["reviewer_name"] == "Operator Alpha"
    assert rev_data["reviewed_at"] is not None

    # Second review returns 409 Conflict
    second_review = client.patch(
        f"/api/v1/threats/alerts/{alert_id}/review",
        json={"decision": "dismissed", "reviewer_name": "Operator Beta"},
    )
    assert second_review.status_code == 409

    # Missing ID -> 404, path traversal -> 400/404
    assert client.get("/api/v1/threats/alerts/nonexistent_alert").status_code == 404
    assert client.get("/api/v1/threats/alerts/..%2Fsecret").status_code in {400, 404}
    assert client.get("/api/v1/threats/alerts/..bad").status_code == 400


def test_enhancement_status_and_501_when_disabled(
    isolated_stage7_app: tuple[TestClient, Settings],
) -> None:
    client, _settings = isolated_stage7_app

    status_res = client.get("/api/v1/enhancement/status")
    assert status_res.status_code == 200
    status_data = status_res.json()
    assert status_data["sam2_enabled"] is False
    assert status_data["realesrgan_enabled"] is False
    assert status_data["gfpgan_enabled"] is False
    assert status_data["available_locally"] is False
    assert len(status_data["notes"]) >= 2

    missing_media = client.post(
        "/api/v1/enhancement/enhance",
        json={"media_id": "00000000000000000000000000000000", "mode": "super_resolution"},
    )
    assert missing_media.status_code == 404

    up = client.post(
        "/api/v1/media/upload",
        files={"file": ("enh.png", _encode_png(_make_textured_image(64, 64)), "image/png")},
    )
    media_id = up.json()["media_id"]

    disabled_res = client.post(
        "/api/v1/enhancement/enhance",
        json={"media_id": media_id, "mode": "face_restoration"},
    )
    assert disabled_res.status_code == 501
    assert disabled_res.json()["error"]["code"] == "not_implemented"
