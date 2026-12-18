"""Tests for Stage 6 selected-target tracking, reacquisition, overlays, and pause/resume/stop."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import BACKEND_DIR, Settings, get_settings
from app.core.exceptions import ConflictError
from app.core.model_manager import ModelManager
from app.main import create_app
from app.schemas.detection import BoundingBox
from app.schemas.tracking import TrackedObjectItem
from app.schemas.video import VideoAnalysisRequest
from app.services.job_service import JobService
from app.services.target_tracking_service import (
    TargetTrackerStateMachine,
    compare_hs_histograms,
    compute_iou,
    draw_target_overlay,
    extract_hs_histogram,
)
from app.services.video_service import VideoProcessOutcome


def _build_stage6_settings(tmp_path: Path, *, models_dir: Path | None = None) -> Settings:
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
            cv2.rectangle(frame, (x_offset, 25), (x_offset + 45, 95), (20, 40, 210), thickness=-1)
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
def isolated_target_app(tmp_path: Path) -> Iterator[tuple[TestClient, Settings]]:
    test_settings = _build_stage6_settings(tmp_path)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(application) as client:
        yield client, test_settings
    application.dependency_overrides.clear()


def test_target_tracking_request_and_route_validation(
    isolated_target_app: tuple[TestClient, Settings],
) -> None:
    client, _settings = isolated_target_app

    # Neither track_id nor roi_bbox
    assert (
        client.post(
            "/api/v1/tracking/target",
            json={"media_id": "00000000000000000000000000000000"},
        ).status_code
        == 422
    )

    # Both track_id and roi_bbox
    assert (
        client.post(
            "/api/v1/tracking/target",
            json={
                "media_id": "00000000000000000000000000000000",
                "track_id": 1,
                "roi_bbox": {"x1": 10, "y1": 10, "x2": 50, "y2": 50},
            },
        ).status_code
        == 422
    )

    # Invalid roi_bbox x2 <= x1
    assert (
        client.post(
            "/api/v1/tracking/target",
            json={
                "media_id": "00000000000000000000000000000000",
                "roi_bbox": {"x1": 50, "y1": 10, "x2": 50, "y2": 50},
            },
        ).status_code
        == 422
    )

    # Missing media_id
    assert (
        client.post(
            "/api/v1/tracking/target",
            json={"media_id": "00000000000000000000000000000000", "track_id": 1},
        ).status_code
        == 404
    )

    # Image media_id rejected
    img_res = client.post(
        "/api/v1/media/upload",
        files={"file": ("still.png", _encode_test_png(), "image/png")},
    )
    image_id = img_res.json()["media_id"]
    assert (
        client.post(
            "/api/v1/tracking/target",
            json={"media_id": image_id, "track_id": 1},
        ).status_code
        == 400
    )

    assert client.post("/api/v1/jobs/unknown_job/pause").status_code == 404
    assert client.post("/api/v1/jobs/unknown_job/resume").status_code == 404


def test_iou_and_hs_histogram_helpers() -> None:
    box_a = BoundingBox(x1=0.0, y1=0.0, x2=40.0, y2=40.0)
    box_b = BoundingBox(x1=20.0, y1=0.0, x2=60.0, y2=40.0)
    box_c = BoundingBox(x1=100.0, y1=100.0, x2=140.0, y2=140.0)

    assert compute_iou(box_a, box_a) == pytest.approx(1.0)
    assert compute_iou(box_a, box_b) == pytest.approx(1.0 / 3.0)
    assert compute_iou(box_a, box_c) == 0.0

    frame = np.zeros((100, 140, 3), dtype=np.uint8)
    # Red BGR patch 1 & 2, Blue BGR patch 3
    frame[10:50, 10:50] = (15, 25, 220)
    frame[10:50, 55:95] = (18, 28, 215)
    frame[55:95, 10:50] = (220, 25, 15)

    hist_red_1 = extract_hs_histogram(frame, BoundingBox(x1=10, y1=10, x2=50, y2=50))
    hist_red_2 = extract_hs_histogram(frame, BoundingBox(x1=55, y1=10, x2=95, y2=50))
    hist_blue = extract_hs_histogram(frame, BoundingBox(x1=10, y1=55, x2=50, y2=95))
    hist_tiny = extract_hs_histogram(frame, BoundingBox(x1=0, y1=0, x2=3, y2=3))

    assert hist_red_1 is not None
    assert hist_red_2 is not None
    assert hist_blue is not None
    assert hist_tiny is None

    assert compare_hs_histograms(hist_red_1, hist_red_2) > 0.8
    assert compare_hs_histograms(hist_red_1, hist_blue) < 0.3
    assert compare_hs_histograms(hist_tiny, hist_red_1) == 0.0


def test_target_tracker_state_machine_lifecycle_and_reacquisition() -> None:
    machine = TargetTrackerStateMachine(
        roi_bbox=BoundingBox(x1=15, y1=15, x2=55, y2=75),
        frame_width=200,
        frame_height=120,
        min_selection_iou=0.2,
        color_similarity_threshold=0.65,
        reacquisition_max_frames=10,
        reacquisition_max_distance_ratio=0.4,
    )

    def _make_frame_with_patches(red_box: BoundingBox | None, blue_box: BoundingBox | None) -> np.ndarray:
        canvas = np.full((120, 200, 3), 180, dtype=np.uint8)
        if red_box is not None:
            canvas[int(red_box.y1) : int(red_box.y2), int(red_box.x1) : int(red_box.x2)] = (15, 25, 220)
        if blue_box is not None:
            canvas[int(blue_box.y1) : int(blue_box.y2), int(blue_box.x1) : int(blue_box.x2)] = (220, 25, 15)
        return canvas

    red_0 = BoundingBox(x1=18, y1=18, x2=52, y2=72)
    blue_0 = BoundingBox(x1=130, y1=20, x2=170, y2=75)
    f0 = _make_frame_with_patches(red_0, blue_0)

    # Frame 0: lock onto track #1 via ROI IoU
    s0 = machine.step(
        frame_index=0,
        timestamp_seconds=0.0,
        frame=f0,
        tracked_objects=[
            TrackedObjectItem(
                track_id=1, class_id=0, class_name="person", confidence=0.9, bbox=red_0, center_x=35.0, center_y=45.0
            ),
            TrackedObjectItem(
                track_id=2, class_id=0, class_name="person", confidence=0.88, bbox=blue_0, center_x=150.0, center_y=47.5
            ),
        ],
    )
    assert s0.state == "active"
    assert s0.active_track_id == 1

    # Frame 1 & 2: track #1 disappears; only blue track #2 (even near center) -> stays lost
    blue_near = BoundingBox(x1=30, y1=20, x2=68, y2=74)
    f1 = _make_frame_with_patches(None, blue_near)
    s1 = machine.step(
        frame_index=1,
        timestamp_seconds=0.1,
        frame=f1,
        tracked_objects=[
            TrackedObjectItem(
                track_id=2, class_id=0, class_name="person", confidence=0.85, bbox=blue_near, center_x=49.0, center_y=47.0
            )
        ],
    )
    assert s1.state == "lost"
    assert machine.lost_events == 1

    s2 = machine.step(
        frame_index=2,
        timestamp_seconds=0.2,
        frame=f1,
        tracked_objects=[
            TrackedObjectItem(
                track_id=2, class_id=0, class_name="person", confidence=0.84, bbox=blue_near, center_x=49.0, center_y=47.0
            )
        ],
    )
    assert s2.state == "lost"
    assert machine.lost_events == 1

    # Frame 3: red person returns under new ByteTrack ID #5 nearby -> reacquired
    red_reappeared = BoundingBox(x1=32, y1=20, x2=68, y2=74)
    f3 = _make_frame_with_patches(red_reappeared, blue_0)
    s3 = machine.step(
        frame_index=3,
        timestamp_seconds=0.3,
        frame=f3,
        tracked_objects=[
            TrackedObjectItem(
                track_id=5, class_id=0, class_name="person", confidence=0.92, bbox=red_reappeared, center_x=50.0, center_y=47.0
            ),
            TrackedObjectItem(
                track_id=2, class_id=0, class_name="person", confidence=0.85, bbox=blue_0, center_x=150.0, center_y=47.5
            ),
        ],
    )
    assert s3.state == "reacquired"
    assert s3.active_track_id == 5
    assert s3.similarity is not None and s3.similarity >= 0.65
    assert machine.reacquired_events == 1

    # Frame 4: track #5 continues -> active
    s4 = machine.step(
        frame_index=4,
        timestamp_seconds=0.4,
        frame=f3,
        tracked_objects=[
            TrackedObjectItem(
                track_id=5, class_id=0, class_name="person", confidence=0.93, bbox=red_reappeared, center_x=50.0, center_y=47.0
            )
        ],
    )
    assert s4.state == "active"
    assert s4.active_track_id == 5


def test_draw_target_overlay_preserves_shape_and_dtype_across_all_states() -> None:
    base = np.zeros((120, 160, 3), dtype=np.uint8)
    box = BoundingBox(x1=20, y1=25, x2=80, y2=95)
    other = TrackedObjectItem(
        track_id=2, class_id=2, class_name="car", confidence=0.75, bbox=BoundingBox(x1=90, y1=30, x2=140, y2=80), center_x=115, center_y=55
    )
    target = TrackedObjectItem(
        track_id=1, class_id=0, class_name="person", confidence=0.9, bbox=box, center_x=50, center_y=60
    )
    trail = [(30, 50), (40, 55), (50, 60)]

    for state in ("searching", "active", "lost", "reacquired"):
        out = draw_target_overlay(
            base,
            [target, other],
            state,  # type: ignore[arg-type]
            1 if state in {"active", "reacquired"} else None,
            box,
            trail,
            roi_bbox=box,
            confidence=0.9,
        )
        assert out.shape == base.shape
        assert out.dtype == base.dtype
        assert np.array_equal(base, np.zeros((120, 160, 3), dtype=np.uint8))
        assert not np.array_equal(out, base)


def test_job_service_pause_resume_cancel_and_409_conflicts(tmp_path: Path) -> None:
    test_settings = _build_stage6_settings(tmp_path)
    test_settings.ensure_directories()

    video_bytes = _create_synthetic_mp4(tmp_path / "gate_src.mp4", frame_count=4)
    stored_name = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb_gate_src.mp4"
    (test_settings.uploads_dir / stored_name).write_bytes(video_bytes)
    meta_dir = test_settings.storage_root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.json").write_text(
        (
            '{"media_id":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","media_type":"video",'
            f'"original_filename":"gate_src.mp4","stored_filename":"{stored_name}",'
            f'"content_type":"video/mp4","size_bytes":{len(video_bytes)},'
            '"created_at":"2026-12-17T10:00:00+00:00",'
            '"metadata":{"width":null,"height":null,"fps":null,"frame_count":null,"duration_seconds":null},'
            f'"original_url":"/api/v1/files/uploads/{stored_name}","outputs":[]}}'
        ),
        encoding="utf-8",
    )

    step1_started = threading.Event()
    allow_finish = threading.Event()
    partial_file = test_settings.outputs_dir / "partial_paused.mp4"

    def _gated_processor(
        _req: VideoAnalysisRequest,
        *,
        cancel_event: threading.Event,
        pause_event: threading.Event,
        progress_callback: object | None = None,
        report_id: str | None = None,
    ) -> VideoProcessOutcome:
        partial_file.write_bytes(b"partial")
        step1_started.set()
        while not allow_finish.is_set() and not cancel_event.is_set():
            cancel_event.wait(timeout=0.02)
        while not pause_event.is_set():
            if cancel_event.is_set():
                partial_file.unlink(missing_ok=True)
                return VideoProcessOutcome(
                    status="cancelled",
                    report_id=None,
                    processed_frames=1,
                    sampled_frames=1,
                    total_frames=4,
                    progress_pct=0.0,
                    fps_effective=1.0,
                    elapsed_seconds=0.1,
                    codec_used="avc1",
                    backend_used="MSMF",
                    output_url=None,
                    playback_warning=None,
                )
            pause_event.wait(timeout=0.05)

        if cancel_event.is_set():
            partial_file.unlink(missing_ok=True)
            return VideoProcessOutcome(
                status="cancelled",
                report_id=None,
                processed_frames=1,
                sampled_frames=1,
                total_frames=4,
                progress_pct=0.0,
                fps_effective=1.0,
                elapsed_seconds=0.1,
                codec_used="avc1",
                backend_used="MSMF",
                output_url=None,
                playback_warning=None,
            )

        return VideoProcessOutcome(
            status="completed",
            report_id=report_id,
            processed_frames=4,
            sampled_frames=4,
            total_frames=4,
            progress_pct=100.0,
            fps_effective=10.0,
            elapsed_seconds=0.2,
            codec_used="avc1",
            backend_used="MSMF",
            output_url="/api/v1/files/outputs/done.mp4",
            playback_warning=None,
        )

    manager = ModelManager(test_settings)
    job_service = JobService(test_settings, manager, processor=_gated_processor)
    try:
        # Job 1: pause -> resume -> complete -> verify 409 conflicts
        job1 = job_service.submit_video_job(
            VideoAnalysisRequest(media_id="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
        )
        assert step1_started.wait(timeout=5.0)

        paused = job_service.pause_job(job1.job_id)
        assert paused.status == "paused"
        assert paused.paused is True

        resumed = job_service.resume_job(job1.job_id)
        assert resumed.status == "running"
        assert resumed.paused is False

        allow_finish.set()
        deadline = time.monotonic() + 5.0
        while job_service.get_job(job1.job_id).status != "completed" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert job_service.get_job(job1.job_id).status == "completed"

        with pytest.raises(ConflictError):
            job_service.pause_job(job1.job_id)
        with pytest.raises(ConflictError):
            job_service.resume_job(job1.job_id)

        # Job 2: pause -> cancel while paused -> wakes immediately and cleans up
        step1_started.clear()
        allow_finish.clear()
        job2 = job_service.submit_video_job(
            VideoAnalysisRequest(media_id="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
        )
        assert step1_started.wait(timeout=5.0)

        paused2 = job_service.pause_job(job2.job_id)
        assert paused2.status == "paused"
        assert paused2.paused is True

        cancelled_ack = job_service.cancel_job(job2.job_id)
        assert cancelled_ack.cancel_requested is True

        deadline = time.monotonic() + 5.0
        final2 = job_service.get_job(job2.job_id)
        while final2.status not in {"cancelled", "completed", "failed"} and time.monotonic() < deadline:
            time.sleep(0.02)
            final2 = job_service.get_job(job2.job_id)

        assert final2.status == "cancelled"
        assert final2.paused is False
        assert not partial_file.exists()
    finally:
        job_service.shutdown()


def test_real_yolo26n_target_tracking_end_to_end(tmp_path: Path) -> None:
    real_models_dir = (BACKEND_DIR / "models").resolve()
    if not (real_models_dir / "yolo26n.pt").is_file():
        pytest.skip("Pretrained yolo26n.pt weights file is absent.")

    test_settings = _build_stage6_settings(tmp_path, models_dir=real_models_dir)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings

    original_bytes = _create_synthetic_mp4(tmp_path / "target_src.mp4", width=160, height=120, fps=6.0, frame_count=6)

    try:
        with TestClient(application) as client:
            upload_res = client.post(
                "/api/v1/media/upload",
                files={"file": ("target_clip.mp4", original_bytes, "video/mp4")},
            )
            assert upload_res.status_code == 201
            uploaded = upload_res.json()
            media_id = uploaded["media_id"]
            original_upload_path = test_settings.uploads_dir / uploaded["stored_filename"]

            submit_res = client.post(
                "/api/v1/tracking/target",
                json={
                    "media_id": media_id,
                    "roi_bbox": {"x1": 10, "y1": 25, "x2": 60, "y2": 95},
                    "imgsz": 320,
                    "conf_threshold": 0.25,
                },
            )
            assert submit_res.status_code == 202
            submitted = submit_res.json()
            assert submitted["job_type"] == "target_tracking"
            job_id = submitted["job_id"]

            final_job = _poll_until_terminal(client, job_id)
            assert final_job["status"] == "completed", f"Target job error: {final_job.get('error')}"
            assert final_job["job_type"] == "target_tracking"
            assert final_job["processed_frames"] == 6
            assert final_job["progress_pct"] == 100.0
            assert final_job["target_status"] in {"searching", "active", "lost", "reacquired"}
            assert final_job["output_url"] is not None
            assert final_job["report_id"] is not None
            assert original_upload_path.read_bytes() == original_bytes

            # Completed job returns 409 on pause/resume HTTP endpoints
            assert client.post(f"/api/v1/jobs/{job_id}/pause").status_code == 409
            assert client.post(f"/api/v1/jobs/{job_id}/resume").status_code == 409

            file_res = client.get(str(final_job["output_url"]))
            assert file_res.status_code == 200
            assert file_res.headers["content-type"].startswith(("video/mp4", "video/webm"))

            report_res = client.get(f"/api/v1/reports/{final_job['report_id']}")
            assert report_res.status_code == 200
            report = report_res.json()
            assert report["report_type"] == "target_tracking"
            assert report["selection_mode"] == "roi_bbox"
            assert report["tracker_name"] == "bytetrack"
            assert any("SAM 2" in note for note in report["notes"])
    finally:
        application.dependency_overrides.clear()
