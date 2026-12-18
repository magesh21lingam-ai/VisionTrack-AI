"""Tests for Stage 5 ByteTrack video tracking, tracker isolation, overlays, and end-to-end jobs."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import BACKEND_DIR, Settings, get_settings
from app.main import create_app
from app.schemas.detection import BoundingBox
from app.schemas.tracking import TrackedObjectItem
from app.services.tracking_service import draw_tracking_overlay, reset_model_tracker


def _build_stage5_settings(tmp_path: Path, *, models_dir: Path | None = None) -> Settings:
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


def _create_synthetic_mp4(
    target_path: Path,
    *,
    width: int = 160,
    height: int = 120,
    fps: float = 6.0,
    frame_count: int = 6,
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
            frame = np.full((height, width, 3), 205, dtype=np.uint8)
            x_offset = 10 + idx * 14
            cv2.rectangle(frame, (x_offset, 30), (x_offset + 40, 90), (20, 70, 175), thickness=-1)
            writer.write(frame)
    finally:
        writer.release()
    return target_path.read_bytes()


def _encode_test_png() -> bytes:
    canvas = np.full((80, 100, 3), 180, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", canvas)
    assert ok
    return encoded.tobytes()


def _poll_until_terminal(client: TestClient, job_id: str, timeout_s: float = 30.0) -> dict[str, object]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/jobs/{job_id}")
        assert response.status_code == 200
        payload = response.json()
        if payload["status"] in {"completed", "failed", "cancelled"}:
            return payload
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_s}s.")


@pytest.fixture
def isolated_tracking_app(tmp_path: Path) -> Iterator[tuple[TestClient, Settings]]:
    test_settings = _build_stage5_settings(tmp_path)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(application) as client:
        yield client, test_settings
    application.dependency_overrides.clear()


def test_video_track_validation_errors(
    isolated_tracking_app: tuple[TestClient, Settings],
) -> None:
    client, _settings = isolated_tracking_app

    missing = client.post(
        "/api/v1/video/track",
        json={"media_id": "00000000000000000000000000000000"},
    )
    assert missing.status_code == 404

    img_res = client.post(
        "/api/v1/media/upload",
        files={"file": ("still.png", _encode_test_png(), "image/png")},
    )
    assert img_res.status_code == 201
    image_id = img_res.json()["media_id"]

    wrong_type = client.post("/api/v1/video/track", json={"media_id": image_id})
    assert wrong_type.status_code == 400

    assert client.post("/api/v1/video/track", json={"media_id": image_id, "frame_stride": 0}).status_code == 422
    assert client.post("/api/v1/video/track", json={"media_id": image_id, "frame_stride": 11}).status_code == 422
    assert (
        client.post("/api/v1/video/track", json={"media_id": image_id, "trajectory_length": 1}).status_code == 422
    )
    assert (
        client.post("/api/v1/video/track", json={"media_id": image_id, "trajectory_length": 201}).status_code == 422
    )
    assert (
        client.post("/api/v1/video/track", json={"media_id": image_id, "conf_threshold": 0.0}).status_code == 422
    )


def test_reset_model_tracker_resets_all_attached_trackers() -> None:
    class _DummyTracker:
        def __init__(self) -> None:
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1

    class _DummyPredictor:
        def __init__(self, trackers: list[_DummyTracker]) -> None:
            self.trackers = trackers

    class _DummyModel:
        def __init__(self, predictor: _DummyPredictor | None) -> None:
            self.predictor = predictor

    t1 = _DummyTracker()
    t2 = _DummyTracker()
    model = _DummyModel(_DummyPredictor([t1, t2]))

    reset_model_tracker(model)
    assert t1.reset_calls == 1
    assert t2.reset_calls == 1
    assert model.predictor is None

    # Calling again when predictor is already None should be a safe no-op.
    reset_model_tracker(model)
    assert model.predictor is None


def test_draw_tracking_overlay_preserves_shape_dtype_and_renders_overlay() -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    item = TrackedObjectItem(
        track_id=7,
        class_id=0,
        class_name="person",
        confidence=0.91,
        bbox=BoundingBox(x1=20.0, y1=25.0, x2=80.0, y2=95.0),
        center_x=50.0,
        center_y=60.0,
    )
    trails = {7: deque([(30, 50), (40, 55), (50, 60)], maxlen=30)}

    rendered = draw_tracking_overlay(frame, [item], trails, draw_trajectories=True)

    assert rendered.shape == frame.shape
    assert rendered.dtype == frame.dtype
    assert np.array_equal(frame, np.zeros((120, 160, 3), dtype=np.uint8))
    assert not np.array_equal(rendered, frame)


def test_real_yolo26n_bytetrack_video_tracking_end_to_end_and_sequential_reset(tmp_path: Path) -> None:
    real_models_dir = (BACKEND_DIR / "models").resolve()
    if not (real_models_dir / "yolo26n.pt").is_file():
        pytest.skip("Pretrained yolo26n.pt weights file is absent.")

    test_settings = _build_stage5_settings(tmp_path, models_dir=real_models_dir)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings

    original_bytes = _create_synthetic_mp4(tmp_path / "track_src.mp4", width=160, height=120, fps=6.0, frame_count=6)

    try:
        with TestClient(application) as client:
            upload_res = client.post(
                "/api/v1/media/upload",
                files={"file": ("track_clip.mp4", original_bytes, "video/mp4")},
            )
            assert upload_res.status_code == 201
            uploaded = upload_res.json()
            media_id = uploaded["media_id"]
            original_upload_path = test_settings.uploads_dir / uploaded["stored_filename"]

            # First tracking job
            submit_1 = client.post(
                "/api/v1/video/track",
                json={"media_id": media_id, "frame_stride": 1, "imgsz": 320, "conf_threshold": 0.25},
            )
            assert submit_1.status_code == 202
            assert submit_1.json()["job_type"] == "video_tracking"

            job_1 = _poll_until_terminal(client, submit_1.json()["job_id"])
            assert job_1["status"] == "completed", f"Job 1 error: {job_1.get('error')}"
            assert job_1["job_type"] == "video_tracking"
            assert job_1["processed_frames"] == 6
            assert job_1["sampled_frames"] == 6
            assert job_1["progress_pct"] == 100.0
            assert job_1["output_url"] is not None
            assert job_1["report_id"] is not None
            assert original_upload_path.read_bytes() == original_bytes

            file_res = client.get(str(job_1["output_url"]))
            assert file_res.status_code == 200
            assert file_res.headers["content-type"].startswith(("video/mp4", "video/webm"))

            report_res = client.get(f"/api/v1/reports/{job_1['report_id']}")
            assert report_res.status_code == 200
            report = report_res.json()
            assert report["report_type"] == "video_tracking"
            assert report["tracker_name"] == "bytetrack"
            assert report["unique_track_count"] == len(report["tracks"])
            assert any("ByteTrack" in note and "occlusion" in note for note in report["notes"])

            # Verify cached model predictor was reset after job 1
            yolo_model = application.state.model_manager.get_or_load("yolo26n")
            assert getattr(yolo_model, "predictor", None) is None

            # Second sequential tracking job on the same cached ModelManager instance
            submit_2 = client.post(
                "/api/v1/video/track",
                json={
                    "media_id": media_id,
                    "frame_stride": 2,
                    "imgsz": 320,
                    "preferred_codec": "VP80",
                },
            )
            assert submit_2.status_code == 202
            job_2 = _poll_until_terminal(client, submit_2.json()["job_id"])
            assert job_2["status"] == "completed", f"Job 2 error: {job_2.get('error')}"
            assert job_2["job_type"] == "video_tracking"
            assert job_2["processed_frames"] == 6
            assert job_2["sampled_frames"] == 3
            assert str(job_2["output_url"]).endswith(".webm")
            assert getattr(yolo_model, "predictor", None) is None
    finally:
        application.dependency_overrides.clear()
