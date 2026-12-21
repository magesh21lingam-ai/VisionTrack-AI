"""Unit tests for Danger Watchlist video overlays and Threat Review Queue support."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.core.model_manager import ModelManager, get_model_manager
from app.main import create_app
from app.schemas.detection import BoundingBox, DetectionItem
from app.schemas.video import VideoAnalysisRequest
from app.services.video_service import apply_danger_watchlist_to_items
from app.utils.image_ops import draw_detections_overlay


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
    width: int = 160,
    height: int = 120,
    fps: float = 6.0,
    frame_count: int = 3,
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
            frame = np.full((height, width, 3), 185, dtype=np.uint8)
            x_offset = 12 + idx * 14
            cv2.rectangle(frame, (x_offset, 24), (x_offset + 34, 88), (25, 85, 175), thickness=-1)
            writer.write(frame)
    finally:
        writer.release()
    return target_path.read_bytes()


def _poll_until_terminal(client: TestClient, job_id: str, timeout_s: float = 15.0) -> dict[str, object]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/jobs/{job_id}")
        assert res.status_code == 200
        body = res.json()
        if body["status"] in {"completed", "failed", "cancelled"}:
            return body
        time.sleep(0.03)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_s}s.")


class _FakeBoxes:
    def __init__(self, rows: list[tuple[list[float], int, float]]) -> None:
        if rows:
            self.xyxy = torch.tensor([row[0] for row in rows], dtype=torch.float32)
            self.cls = torch.tensor([row[1] for row in rows], dtype=torch.float32)
            self.conf = torch.tensor([row[2] for row in rows], dtype=torch.float32)
        else:
            self.xyxy = torch.zeros((0, 4), dtype=torch.float32)
            self.cls = torch.zeros((0,), dtype=torch.float32)
            self.conf = torch.zeros((0,), dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])


@pytest.fixture
def isolated_danger_app(
    tmp_path: Path,
) -> Iterator[tuple[TestClient, Settings, ModelManager]]:
    test_settings = _build_test_settings(tmp_path)
    test_settings.ensure_directories()
    test_settings.models_dir.mkdir(parents=True, exist_ok=True)
    manager = ModelManager(test_settings)
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings
    application.dependency_overrides[get_model_manager] = lambda: manager
    try:
        with TestClient(application) as client:
            yield client, test_settings, manager
    finally:
        manager.unload_all()
        application.dependency_overrides.clear()


def test_danger_watchlist_defaults_normalization_and_validation_422(
    isolated_danger_app: tuple[TestClient, Settings, ModelManager],
) -> None:
    req_default_off = VideoAnalysisRequest(media_id="abc")
    assert req_default_off.danger_highlight_enabled is False
    assert req_default_off.danger_watchlist == []

    req_fallback = VideoAnalysisRequest(media_id="abc", danger_highlight_enabled=True)
    assert req_fallback.danger_watchlist == ["knife", "scissors", "baseball bat"]

    req_custom = VideoAnalysisRequest(
        media_id="abc",
        danger_highlight_enabled=True,
        danger_watchlist=[" Pistol ", "rifle", "PISTOL", ""],
    )
    assert req_custom.danger_watchlist == ["pistol", "rifle"]

    client, _settings, _manager = isolated_danger_app
    for endpoint in ("/api/v1/video/analyze", "/api/v1/video/track"):
        assert (
            client.post(endpoint, json={"media_id": "abc", "danger_min_conf": 0.04}).status_code
            == 422
        )
        assert (
            client.post(endpoint, json={"media_id": "abc", "danger_min_conf": 0.99}).status_code
            == 422
        )


def test_danger_overlay_helper_case_insensitive_min_conf_and_primary_only() -> None:
    knife_hit = DetectionItem(
        class_id=43,
        class_name="Knife",
        confidence=0.68,
        bbox=BoundingBox(x1=30.0, y1=40.0, x2=90.0, y2=110.0),
    )
    below_min = DetectionItem(
        class_id=76,
        class_name="scissors",
        confidence=0.31,
        bbox=BoundingBox(x1=110.0, y1=40.0, x2=150.0, y2=100.0),
    )
    low_conf_knife = DetectionItem(
        class_id=43,
        class_name="knife",
        confidence=0.12,
        bbox=BoundingBox(x1=160.0, y1=40.0, x2=210.0, y2=100.0),
        tier="low_conf",
    )

    # Disabled leaves items untouched with no banner
    items_off, banner_off = apply_danger_watchlist_to_items(
        [knife_hit, below_min],
        enabled=False,
        watchlist_set=frozenset({"knife", "scissors"}),
        min_conf=0.45,
        img_w=320,
        img_h=240,
    )
    assert banner_off is None
    assert items_off == [knife_hit, below_min]

    # Enabled overrides only knife_hit (>= 0.45) to red with POTENTIAL DANGER label + banner
    items_on, banner_on = apply_danger_watchlist_to_items(
        [knife_hit, below_min],
        enabled=True,
        watchlist_set=frozenset({"knife", "scissors"}),
        min_conf=0.45,
        img_w=320,
        img_h=240,
        include_track_id=False,
    )
    assert banner_on == "POTENTIAL DANGER - VERIFY"
    assert getattr(items_on[0], "display_label") == "POTENTIAL DANGER: Knife 68.0%"
    assert getattr(items_on[0], "color_override") == (0, 0, 230)
    assert items_on[1] is below_min

    # Rendered frame has red banner & red box pixels, and low_conf_knife stays dashed non-red
    canvas = np.full((240, 320, 3), 220, dtype=np.uint8)
    rendered = draw_detections_overlay(
        canvas,
        items_on,
        low_conf_detections=[low_conf_knife],
        include_low_conf=True,
        danger_banner=banner_on,
    )
    assert rendered.shape == canvas.shape
    # Check top-left danger banner dark-crimson pixels exist near (12, 12)
    assert int(rendered[14, 14, 2]) >= 180 and int(rendered[14, 14, 0]) <= 20
    # Check knife box top border pixel near (60, 40) is bright red (B<=20, R>=200)
    assert int(rendered[40, 60, 2]) >= 200 and int(rendered[40, 60, 0]) <= 20


def test_video_detection_danger_watchlist_summary_and_threat_scan_with_yoloe_and_bytetrack(
    isolated_danger_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, settings, _manager = isolated_danger_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"stub-yolo")
    (settings.models_dir / "yoloe-26s-seg.pt").write_bytes(b"stub-yoloe")

    predict_idx = 0

    class _FakeYOLO:
        def __init__(self, _path: str, task: str = "detect") -> None:
            self.task = task
            self.predictor = None
            self.names = {0: "person", 43: "knife", 76: "scissors"}

        def predict(self, source: np.ndarray, **_kwargs: object) -> list[SimpleNamespace]:
            nonlocal predict_idx
            step = predict_idx
            predict_idx += 1
            if step == 0:
                rows = [
                    ([10.0, 20.0, 50.0, 90.0], 0, 0.88),
                    ([60.0, 20.0, 100.0, 80.0], 43, 0.75),  # knife hit
                    ([105.0, 20.0, 140.0, 80.0], 76, 0.62),  # scissors hit (2 hits on frame 0)
                ]
            elif step == 1:
                rows = [
                    ([15.0, 20.0, 55.0, 90.0], 0, 0.90),
                    ([62.0, 22.0, 102.0, 82.0], 43, 0.14),  # low_conf knife -> MUST be ignored!
                ]
            else:
                rows = [([60.0, 20.0, 100.0, 80.0], 43, 0.81)]  # knife hit
            return [
                SimpleNamespace(
                    orig_img=source,
                    orig_shape=(source.shape[0], source.shape[1]),
                    names=self.names,
                    boxes=_FakeBoxes(rows),
                )
            ]

    class _FakeYOLOE:
        def __init__(self, _path: str, task: str = "segment") -> None:
            self.task = task
            self.predictor = None
            self.names = {0: "0"}

        def set_classes(self, classes: list[str]) -> None:
            self.names = {idx: name for idx, name in enumerate(classes)}

        def predict(self, source: np.ndarray, **_kwargs: object) -> list[SimpleNamespace]:
            rows = [
                ([20.0, 25.0, 70.0, 95.0], 0, 0.84),  # custom prompt "handgun"
                ([85.0, 30.0, 120.0, 85.0], 0, 0.15),  # low_conf ignored by ByteTrack & Threat Scan
            ]
            return [
                SimpleNamespace(
                    orig_img=source,
                    orig_shape=(source.shape[0], source.shape[1]),
                    names=self.names,
                    boxes=_FakeBoxes(rows),
                )
            ]

    monkeypatch.setattr("ultralytics.YOLO", _FakeYOLO)
    monkeypatch.setattr("ultralytics.YOLOE", _FakeYOLOE)

    video_bytes = _create_synthetic_mp4(tmp_path / "danger.mp4", frame_count=3)
    upload = client.post("/api/v1/media/upload", files={"file": ("danger.mp4", video_bytes, "video/mp4")})
    media_id = upload.json()["media_id"]

    # 1) Default danger_highlight_enabled=False leaves behavior unchanged
    off_job_res = client.post("/api/v1/video/analyze", json={"media_id": media_id})
    assert off_job_res.status_code == 202
    off_done = _poll_until_terminal(client, off_job_res.json()["job_id"])
    assert off_done["status"] == "completed"
    assert off_done["danger_summary"]["enabled"] is False
    assert off_done["danger_summary"]["frames_with_hits"] == 0

    # 2) Enabled with empty danger_watchlist -> falls back to ["knife", "scissors", "baseball bat"]
    predict_idx = 0
    on_job_res = client.post(
        "/api/v1/video/analyze",
        json={
            "media_id": media_id,
            "danger_highlight_enabled": True,
            "danger_watchlist": [],
            "danger_min_conf": 0.50,
            "include_low_conf": True,
            "low_conf_threshold": 0.08,
        },
    )
    assert on_job_res.status_code == 202
    on_done = _poll_until_terminal(client, on_job_res.json()["job_id"])
    assert on_done["status"] == "completed", on_done.get("error")

    ds = on_done["danger_summary"]
    assert ds["enabled"] is True
    assert ds["watchlist"] == ["knife", "scissors", "baseball bat"]
    assert ds["frames_with_hits"] == 2  # frames 0 and 2 (frame 1 low-conf knife excluded)
    assert ds["hit_classes"] == ["knife", "scissors"]
    assert ds["peak_per_frame"] == 2
    assert ds["max_confidence"] == pytest.approx(0.81, abs=1e-4)

    vid_report = client.get(f"/api/v1/reports/{on_done['report_id']}").json()
    assert vid_report["danger_highlight_enabled"] is True
    assert vid_report["danger_min_conf"] == 0.50
    assert vid_report["danger_summary"] == ds

    # 3) ByteTrack + YOLOE custom prompts + Danger Watchlist -> Threat Review Queue scan!
    bt_res = client.post(
        "/api/v1/video/track",
        json={
            "media_id": media_id,
            "detector_model": "yoloe26s",
            "custom_classes": ["handgun"],
            "conf_threshold": 0.25,
            "danger_highlight_enabled": True,
            "danger_watchlist": ["handgun"],
        },
    )
    assert bt_res.status_code == 202
    bt_done = _poll_until_terminal(client, bt_res.json()["job_id"])
    assert bt_done["status"] == "completed", bt_done.get("error")
    assert bt_done["danger_summary"]["frames_with_hits"] == 3
    assert bt_done["danger_summary"]["hit_classes"] == ["handgun"]
    assert bt_done["danger_summary"]["max_confidence"] == pytest.approx(0.84, abs=1e-4)

    # Scan the ByteTrack yoloe26s report via Threat Review Queue
    scan_res = client.post(
        f"/api/v1/threats/scan/{bt_done['report_id']}",
        json={"watchlist_classes": ["handgun"], "min_confidence": 0.4},
    )
    assert scan_res.status_code == 200
    scan_body = scan_res.json()
    assert scan_body["created_count"] == 3
    assert all(alert["class_name"] == "handgun" for alert in scan_body["alerts"])
    assert all(alert["status"] == "pending" for alert in scan_body["alerts"])
