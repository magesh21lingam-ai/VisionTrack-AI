"""Tests for Stage 4 video metadata extraction, codec selection, job management, and CPU video pipeline."""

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
from app.core.exceptions import BadRequestError
from app.core.model_manager import ModelManager
from app.main import create_app
from app.schemas.video import VideoAnalysisRequest
from app.services.job_service import JobService
from app.services.video_service import VideoProcessOutcome, extract_video_metadata


def _build_stage4_settings(tmp_path: Path, *, models_dir: Path | None = None) -> Settings:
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
    """Create a synthetic MP4 file with a moving rectangle and return its bytes."""
    writer = cv2.VideoWriter(
        str(target_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    assert writer.isOpened()
    try:
        for idx in range(frame_count):
            frame = np.full((height, width, 3), 200, dtype=np.uint8)
            x_offset = 10 + idx * 15
            cv2.rectangle(frame, (x_offset, 25), (x_offset + 45, 95), (25, 90, 180), thickness=-1)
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
def isolated_video_app(tmp_path: Path) -> Iterator[tuple[TestClient, Settings]]:
    test_settings = _build_stage4_settings(tmp_path)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(application) as client:
        yield client, test_settings
    application.dependency_overrides.clear()


def test_extract_video_metadata_returns_real_values_and_handles_corrupt_file(tmp_path: Path) -> None:
    video_path = tmp_path / "synthetic.mp4"
    _create_synthetic_mp4(video_path, width=160, height=120, fps=6.0, frame_count=6)

    metadata = extract_video_metadata(video_path)
    assert metadata.width == 160
    assert metadata.height == 120
    assert metadata.fps == pytest.approx(6.0, abs=0.1)
    assert metadata.frame_count == 6
    assert metadata.duration_seconds == pytest.approx(1.0, abs=0.05)

    corrupt_path = tmp_path / "corrupt.mp4"
    corrupt_path.write_bytes(b"\x00\x00\x00\x18ftypisomcorrupt_data_only")
    with pytest.raises(BadRequestError):
        extract_video_metadata(corrupt_path)


def test_video_analyze_and_jobs_validation_errors(
    isolated_video_app: tuple[TestClient, Settings],
) -> None:
    client, _settings = isolated_video_app

    missing_media = client.post(
        "/api/v1/video/analyze",
        json={"media_id": "00000000000000000000000000000000"},
    )
    assert missing_media.status_code == 404

    img_res = client.post(
        "/api/v1/media/upload",
        files={"file": ("frame.png", _encode_test_png(), "image/png")},
    )
    assert img_res.status_code == 201
    image_id = img_res.json()["media_id"]

    wrong_type = client.post("/api/v1/video/analyze", json={"media_id": image_id})
    assert wrong_type.status_code == 400

    bad_stride = client.post("/api/v1/video/analyze", json={"media_id": image_id, "frame_stride": 0})
    assert bad_stride.status_code == 422

    bad_max_frames = client.post("/api/v1/video/analyze", json={"media_id": image_id, "max_frames": 0})
    assert bad_max_frames.status_code == 422

    bad_conf = client.post("/api/v1/video/analyze", json={"media_id": image_id, "conf_threshold": 0.0})
    assert bad_conf.status_code == 422

    assert client.get("/api/v1/jobs/nonexistent_job").status_code == 404
    assert client.post("/api/v1/jobs/nonexistent_job/cancel").status_code == 404

    empty_jobs = client.get("/api/v1/jobs")
    assert empty_jobs.status_code == 200
    assert empty_jobs.json()["total"] == 0


def test_real_yolo26n_video_analysis_end_to_end(tmp_path: Path) -> None:
    real_models_dir = (BACKEND_DIR / "models").resolve()
    if not (real_models_dir / "yolo26n.pt").is_file():
        pytest.skip("Pretrained yolo26n.pt weights file is absent.")

    test_settings = _build_stage4_settings(tmp_path, models_dir=real_models_dir)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings

    original_bytes = _create_synthetic_mp4(tmp_path / "source.mp4", width=160, height=120, fps=6.0, frame_count=6)

    try:
        with TestClient(application) as client:
            upload_res = client.post(
                "/api/v1/media/upload",
                files={"file": ("patrol.mp4", original_bytes, "video/mp4")},
            )
            assert upload_res.status_code == 201
            uploaded = upload_res.json()
            media_id = uploaded["media_id"]
            original_upload_path = test_settings.uploads_dir / uploaded["stored_filename"]

            submit_res = client.post(
                "/api/v1/video/analyze",
                json={
                    "media_id": media_id,
                    "frame_stride": 2,
                    "imgsz": 320,
                    "conf_threshold": 0.25,
                },
            )
            assert submit_res.status_code == 202
            submitted = submit_res.json()
            assert submitted["status"] in {"queued", "running"}
            job_id = submitted["job_id"]

            final_job = _poll_until_terminal(client, job_id)
            assert final_job["status"] == "completed", f"Unexpected job error: {final_job.get('error')}"
            assert final_job["processed_frames"] == 6
            assert final_job["sampled_frames"] == 3
            assert final_job["progress_pct"] == 100.0
            assert final_job["codec_used"] is not None
            assert final_job["backend_used"] is not None
            assert final_job["output_url"] is not None
            assert final_job["report_id"] is not None

            output_filename = str(final_job["output_url"]).rsplit("/", maxsplit=1)[-1]
            output_path = test_settings.outputs_dir / output_filename
            assert output_path.is_file()
            assert output_path.stat().st_size > 0
            assert original_upload_path.read_bytes() == original_bytes

            file_res = client.get(str(final_job["output_url"]))
            assert file_res.status_code == 200
            assert file_res.headers["content-type"].startswith(("video/mp4", "video/webm"))

            media_res = client.get(f"/api/v1/media/{media_id}")
            assert media_res.status_code == 200
            media_meta = media_res.json()["metadata"]
            assert media_meta["width"] == 160
            assert media_meta["height"] == 120
            assert media_meta["fps"] == pytest.approx(6.0, abs=0.1)
            assert media_meta["duration_seconds"] == pytest.approx(1.0, abs=0.05)

            report_res = client.get(f"/api/v1/reports/{final_job['report_id']}")
            assert report_res.status_code == 200
            report_data = report_res.json()
            assert report_data["report_type"] == "video_detection"
            assert report_data["frames_processed"] == 6
            assert report_data["frames_analyzed"] == 3

            jobs_list = client.get("/api/v1/jobs").json()
            assert jobs_list["total"] == 1
            assert jobs_list["items"][0]["job_id"] == job_id
    finally:
        application.dependency_overrides.clear()


def test_video_preferred_codec_vp80_outputs_webm(tmp_path: Path) -> None:
    real_models_dir = (BACKEND_DIR / "models").resolve()
    if not (real_models_dir / "yolo26n.pt").is_file():
        pytest.skip("Pretrained yolo26n.pt weights file is absent.")

    test_settings = _build_stage4_settings(tmp_path, models_dir=real_models_dir)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings

    original_bytes = _create_synthetic_mp4(tmp_path / "vp8_src.mp4", width=160, height=120, fps=6.0, frame_count=4)

    try:
        with TestClient(application) as client:
            upload_res = client.post(
                "/api/v1/media/upload",
                files={"file": ("vp8_clip.mp4", original_bytes, "video/mp4")},
            )
            media_id = upload_res.json()["media_id"]

            submit_res = client.post(
                "/api/v1/video/analyze",
                json={
                    "media_id": media_id,
                    "frame_stride": 2,
                    "imgsz": 320,
                    "preferred_codec": "VP80",
                },
            )
            assert submit_res.status_code == 202
            final_job = _poll_until_terminal(client, submit_res.json()["job_id"])

            assert final_job["status"] == "completed", f"Unexpected job error: {final_job.get('error')}"
            assert final_job["codec_used"] == "VP80"
            assert str(final_job["output_url"]).endswith(".webm")
            assert final_job["playback_warning"] is None

            file_res = client.get(str(final_job["output_url"]))
            assert file_res.status_code == 200
            assert file_res.headers["content-type"].startswith("video/webm")
    finally:
        application.dependency_overrides.clear()


def test_job_service_cooperative_cancellation_removes_partial_output(tmp_path: Path) -> None:
    test_settings = _build_stage4_settings(tmp_path)
    test_settings.ensure_directories()

    # Seed a valid media metadata record so JobService submission succeeds without HTTP mocking.
    video_bytes = _create_synthetic_mp4(tmp_path / "cancel_src.mp4", frame_count=4)
    stored_name = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa_cancel_src.mp4"
    (test_settings.uploads_dir / stored_name).write_bytes(video_bytes)
    meta_dir = test_settings.storage_root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.json").write_text(
        (
            '{"media_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","media_type":"video",'
            f'"original_filename":"cancel_src.mp4","stored_filename":"{stored_name}",'
            f'"content_type":"video/mp4","size_bytes":{len(video_bytes)},'
            '"created_at":"2026-12-17T10:00:00+00:00",'
            '"metadata":{"width":null,"height":null,"fps":null,"frame_count":null,"duration_seconds":null},'
            f'"original_url":"/api/v1/files/uploads/{stored_name}","outputs":[]}}'
        ),
        encoding="utf-8",
    )

    started_event = threading.Event()
    partial_file = test_settings.outputs_dir / "partial_video.mp4"

    def _blocking_processor(
        _req: VideoAnalysisRequest,
        *,
        cancel_event: threading.Event,
        progress_callback: object | None = None,
        report_id: str | None = None,
    ) -> VideoProcessOutcome:
        partial_file.write_bytes(b"partial-bytes")
        started_event.set()
        cancel_event.wait(timeout=5.0)
        if cancel_event.is_set() and partial_file.exists():
            partial_file.unlink()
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

    manager = ModelManager(test_settings)
    job_service = JobService(test_settings, manager, processor=_blocking_processor)
    try:
        queued = job_service.submit_video_job(
            VideoAnalysisRequest(media_id="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        )
        assert started_event.wait(timeout=5.0)

        cancelled_ack = job_service.cancel_job(queued.job_id)
        assert cancelled_ack.cancel_requested is True

        deadline = time.monotonic() + 5.0
        final_job = job_service.get_job(queued.job_id)
        while final_job.status not in {"cancelled", "completed", "failed"} and time.monotonic() < deadline:
            time.sleep(0.02)
            final_job = job_service.get_job(queued.job_id)

        assert final_job.status == "cancelled"
        assert final_job.output_url is None
        assert final_job.report_id is None
        assert not partial_file.exists()
        assert list(test_settings.reports_dir.glob("*.json")) == []
    finally:
        job_service.shutdown()
