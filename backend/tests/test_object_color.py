"""Unit tests for per-object HSV dominant color estimation, filtering, and reporting."""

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
from app.schemas.detection import BoundingBox
from app.schemas.tracking import VideoTrackingRequest
from app.schemas.video import VideoAnalysisRequest
from app.services.tracking_service import draw_tracking_overlay
from app.utils.image_ops import estimate_box_color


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


def _create_colored_objects_mp4(
    target_path: Path,
    *,
    width: int = 180,
    height: int = 120,
    fps: float = 6.0,
    frame_count: int = 3,
) -> bytes:
    """Create a synthetic video with a red left object, blue middle object, and dark knife right."""
    writer = cv2.VideoWriter(
        str(target_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    assert writer.isOpened()
    try:
        for _idx in range(frame_count):
            frame = np.full((height, width, 3), 210, dtype=np.uint8)
            # Red region (BGR: 15, 15, 225) at [10, 20, 60, 90]
            cv2.rectangle(frame, (10, 20), (60, 90), (15, 15, 225), thickness=-1)
            # Blue region (BGR: 225, 50, 15) at [70, 20, 120, 90]
            cv2.rectangle(frame, (70, 20), (120, 90), (225, 50, 15), thickness=-1)
            # Black/dark danger region (BGR: 12, 12, 12) at [130, 20, 170, 90]
            cv2.rectangle(frame, (130, 20), (170, 90), (12, 12, 12), thickness=-1)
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
def isolated_color_app(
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


@pytest.mark.parametrize(
    ("expected_color", "bgr"),
    [
        ("black", (10, 10, 10)),
        ("white", (240, 240, 240)),
        ("gray", (120, 120, 120)),
        ("red", (20, 20, 220)),
        ("orange", (20, 120, 240)),
        ("yellow", (20, 220, 220)),
        ("green", (20, 190, 20)),
        ("blue", (220, 60, 20)),
        ("purple", (200, 40, 150)),
        ("pink", (180, 100, 240)),
        ("brown", (25, 65, 115)),
    ],
)
def test_estimate_box_color_classifies_all_11_supported_bins(
    expected_color: str,
    bgr: tuple[int, int, int],
) -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[:, :] = bgr
    color, share = estimate_box_color(frame, (10, 10, 90, 90), class_name="backpack")
    assert color == expected_color
    assert share > 0.9


def test_estimate_box_color_vehicle_inner_crop_and_tiny_guards() -> None:
    # Construct a car box where top 25% is white sky, bottom 25% is black asphalt,
    # left/right 15% edges are gray background, and middle body is bright red.
    frame = np.full((120, 120, 3), (120, 120, 120), dtype=np.uint8)
    # Inside box [10, 10, 110, 110] (100x100):
    frame[10:35, 10:110] = (240, 240, 240)  # white sky in top 25%
    frame[86:110, 10:110] = (10, 10, 10)    # black asphalt in bottom 24%
    frame[35:86, 25:95] = (15, 15, 225)      # red car body in inner core

    color, share = estimate_box_color(frame, (10, 10, 110, 110), class_name="car")
    assert color == "red"
    assert share > 0.9

    # Tiny (< 4x4) or out-of-bounds boxes cleanly return (None, 0.0)
    assert estimate_box_color(frame, (10, 10, 13, 13), class_name="car") == (None, 0.0)
    assert estimate_box_color(frame, (150, 150, 180, 180), class_name="car") == (None, 0.0)


def test_object_color_schema_defaults_auto_enable_and_422_validation(
    isolated_color_app: tuple[TestClient, Settings, ModelManager],
) -> None:
    vid_default = VideoAnalysisRequest(media_id="m1")
    assert vid_default.object_color_enabled is False
    assert vid_default.color_filter == []

    vid_auto = VideoAnalysisRequest(media_id="m1", color_filter=[" Red ", "blue", "RED"])
    assert vid_auto.object_color_enabled is True
    assert vid_auto.color_filter == ["red", "blue"]

    trk_auto = VideoTrackingRequest(media_id="m1", color_filter=["White"])
    assert trk_auto.object_color_enabled is True
    assert trk_auto.color_filter == ["white"]

    client, _settings, _manager = isolated_color_app
    for endpoint in ("/api/v1/video/analyze", "/api/v1/video/track"):
        bad = client.post(
            endpoint,
            json={"media_id": "m1", "object_color_enabled": True, "color_filter": ["turquoise"]},
        )
        assert bad.status_code == 422


def test_draw_tracking_overlay_includes_color_label_formatting() -> None:
    from app.services.video_service import apply_danger_watchlist_to_items

    frame = np.full((120, 220, 3), 200, dtype=np.uint8)
    track_item = SimpleNamespace(
        track_id=4,
        class_id=2,
        class_name="car",
        confidence=0.88,
        color="red",
        bbox=BoundingBox(x1=20, y1=30, x2=100, y2=95),
    )
    formatted, banner = apply_danger_watchlist_to_items(
        [track_item],
        enabled=False,
        watchlist_set=frozenset(),
        min_conf=0.25,
        img_w=220,
        img_h=120,
        include_track_id=True,
    )
    assert banner is None
    assert formatted[0].display_label == "#4 car · red 88.0%"

    rendered = draw_tracking_overlay(
        frame,
        tracked_objects=[track_item],
        trails={4: [(60, 62)]},
        draw_trajectories=False,
        class_colors={"car": "#ef4444"},
    )
    assert rendered.shape == frame.shape
    # Box perimeter should be drawn (non-200 pixels along edge)
    assert not np.array_equal(rendered, frame)


def test_video_and_bytetrack_color_filtering_danger_override_and_summaries(
    isolated_color_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, settings, _manager = isolated_color_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"fake-yolo-weights")

    class _FakeYOLO:
        def __init__(self, _path: str, **_kwargs: object) -> None:
            self.names = {0: "car", 1: "truck", 2: "knife"}
            self.predictor = None

        def predict(self, source: np.ndarray, **_kwargs: object) -> list[SimpleNamespace]:
            # car (red), truck (blue), knife (black), plus a low-conf person
            rows = [
                ([10.0, 20.0, 60.0, 90.0], 0, 0.86),   # red car
                ([70.0, 20.0, 120.0, 90.0], 1, 0.81),  # blue truck
                ([130.0, 20.0, 170.0, 90.0], 2, 0.77), # black knife
                ([15.0, 25.0, 50.0, 80.0], 0, 0.14),   # low_conf car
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

    video_bytes = _create_colored_objects_mp4(tmp_path / "colors.mp4", frame_count=3)
    upload = client.post(
        "/api/v1/media/upload",
        files={"file": ("colors.mp4", video_bytes, "video/mp4")},
    )
    assert upload.status_code == 201
    media_id = upload.json()["media_id"]

    # 1) Default OFF keeps exact backwards-compatible behavior
    default_job = client.post("/api/v1/video/analyze", json={"media_id": media_id})
    assert default_job.status_code == 202
    default_done = _poll_until_terminal(client, default_job.json()["job_id"])
    assert default_done["status"] == "completed", default_done.get("error")
    assert default_done["object_color_summary"]["enabled"] is False
    default_report = client.get(f"/api/v1/reports/{default_done['report_id']}").json()
    assert all(
        item.get("color") is None
        for item in default_report["per_frame"][0]["detections"]
    )

    # 2) Video Detection with color_filter=["red"] + danger_highlight_enabled=True
    # Keeps red car AND preserves black knife (danger override), while filtering blue truck.
    filtered_job = client.post(
        "/api/v1/video/analyze",
        json={
            "media_id": media_id,
            "object_color_enabled": True,
            "color_filter": ["red"],
            "danger_highlight_enabled": True,
            "danger_watchlist": ["knife"],
            "danger_min_conf": 0.5,
            "include_low_conf": True,
            "low_conf_threshold": 0.08,
        },
    )
    assert filtered_job.status_code == 202
    filtered_done = _poll_until_terminal(client, filtered_job.json()["job_id"])
    assert filtered_done["status"] == "completed", filtered_done.get("error")

    summary = filtered_done["object_color_summary"]
    assert summary["enabled"] is True
    assert summary["filter_colors"] == ["red"]
    assert summary["color_counts"] == {"red": 3, "black": 3}
    assert summary["by_class_color"] == {"car": {"red": 3}, "knife": {"black": 3}}
    assert "truck" not in summary["by_class_color"]

    vid_report = client.get(f"/api/v1/reports/{filtered_done['report_id']}").json()
    assert vid_report["object_color_enabled"] is True
    assert vid_report["color_filter"] == ["red"]
    assert vid_report["object_color_summary"] == summary
    frame0_primary = [
        d for d in vid_report["per_frame"][0]["detections"] if d.get("tier") != "low_conf"
    ]
    assert [d["class_name"] for d in frame0_primary] == ["car", "knife"]
    assert [d["color"] for d in frame0_primary] == ["red", "black"]
    assert frame0_primary[0]["color_share"] > 0.9

    # 3) ByteTrack Tracking with object_color_enabled=True & color_filter=["red", "blue"]
    class _FakeTracker:
        def reset(self) -> None:
            return None

        def update(self, det_results: object, _img: object) -> np.ndarray:
            xyxy = det_results.xyxy
            confs = det_results.conf
            clss = det_results.cls
            rows = []
            for idx in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[idx].tolist()
                rows.append([x1, y1, x2, y2, float(idx + 1), float(confs[idx]), float(clss[idx]), float(idx)])
            return np.asarray(rows, dtype=np.float32)

    monkeypatch.setattr("ultralytics.trackers.BYTETracker", lambda *_a, **_kw: _FakeTracker())

    bt_job = client.post(
        "/api/v1/video/track",
        json={
            "media_id": media_id,
            "color_filter": ["red", "blue"],
            "include_low_conf": False,
        },
    )
    assert bt_job.status_code == 202
    bt_done = _poll_until_terminal(client, bt_job.json()["job_id"])
    assert bt_done["status"] == "completed", bt_done.get("error")

    bt_summary = bt_done["object_color_summary"]
    assert bt_summary["enabled"] is True
    assert bt_summary["filter_colors"] == ["red", "blue"]
    assert bt_summary["color_counts"] == {"red": 3, "blue": 3}
    assert bt_summary["by_class_color"] == {"car": {"red": 3}, "truck": {"blue": 3}}

    bt_report = client.get(f"/api/v1/reports/{bt_done['report_id']}").json()
    assert bt_report["object_color_enabled"] is True
    assert bt_report["color_filter"] == ["red", "blue"]
    bt_frame0 = bt_report["per_frame"][0]["tracks"]
    assert [(t["track_id"], t["class_name"], t["color"]) for t in bt_frame0] == [
        (1, "car", "red"),
        (2, "truck", "blue"),
    ]
