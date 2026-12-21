"""Unit tests for Stage 11 hardening across Video Detection, ByteTrack, Selected-Target, & /frame."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.core.model_manager import ModelManager, get_model_manager
from app.main import create_app
from app.services.tracking_service import build_bytetrack_params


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
    frame_count: int = 4,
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
            frame = np.full((height, width, 3), 195, dtype=np.uint8)
            x_offset = 15 + idx * 10
            cv2.rectangle(frame, (x_offset, 25), (x_offset + 40, 95), (25, 45, 200), thickness=-1)
            writer.write(frame)
    finally:
        writer.release()
    return target_path.read_bytes()


def _encode_png() -> bytes:
    canvas = np.full((64, 64, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", canvas)
    assert ok
    return buf.tobytes()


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
    def __init__(
        self,
        rows: list[tuple[list[float], int, float, int | None]],
    ) -> None:
        if rows:
            self.xyxy = torch.tensor([r[0] for r in rows], dtype=torch.float32)
            self.cls = torch.tensor([r[1] for r in rows], dtype=torch.float32)
            self.conf = torch.tensor([r[2] for r in rows], dtype=torch.float32)
            if rows[0][3] is not None:
                self.id = torch.tensor([r[3] for r in rows], dtype=torch.float32)
            else:
                self.id = None
        else:
            self.xyxy = torch.zeros((0, 4), dtype=torch.float32)
            self.cls = torch.zeros((0,), dtype=torch.float32)
            self.conf = torch.zeros((0,), dtype=torch.float32)
            self.id = None

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])


@pytest.fixture
def isolated_hardening_app(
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


def test_video_detection_persists_all_request_parameters_in_report(
    isolated_hardening_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, settings, _manager = isolated_hardening_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"stub-yolo")

    class _FakeYOLO:
        def __init__(self, _path: str, task: str = "detect") -> None:
            self.task = task
            self.predictor = None
            self.names = {0: "person", 2: "car"}

        def predict(self, source: np.ndarray, **_kwargs: object) -> list[SimpleNamespace]:
            rows = [
                ([15.0, 25.0, 55.0, 95.0], 0, 0.72, None),
                ([90.0, 30.0, 125.0, 80.0], 2, 0.14, None),
            ]
            return [SimpleNamespace(names=self.names, boxes=_FakeBoxes(rows))]

    fake_ultralytics = ModuleType("ultralytics")
    fake_ultralytics.YOLO = _FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    video_bytes = _create_synthetic_mp4(tmp_path / "det_params.mp4", frame_count=4)
    upload = client.post("/api/v1/media/upload", files={"file": ("det_params.mp4", video_bytes, "video/mp4")})
    assert upload.status_code == 201
    media_id = upload.json()["media_id"]

    submit = client.post(
        "/api/v1/video/analyze",
        json={
            "media_id": media_id,
            "conf_threshold": 0.35,
            "include_low_conf": True,
            "low_conf_threshold": 0.10,
            "low_conf_cap_per_frame": 12,
            "imgsz": 320,
            "frame_stride": 2,
            "max_frames": 3,
            "use_nms": True,
            "preferred_codec": "VP80",
        },
    )
    assert submit.status_code == 202
    done = _poll_until_terminal(client, submit.json()["job_id"])
    assert done["status"] == "completed", done.get("error")

    report = client.get(f"/api/v1/reports/{done['report_id']}").json()
    assert report["detector_model"] == "yolo26n"
    assert report["conf_threshold"] == 0.35
    assert report["include_low_conf"] is True
    assert report["low_conf_threshold"] == 0.10
    assert report["low_conf_cap_per_frame"] == 12
    assert report["imgsz"] == 320
    assert report["frame_stride"] == 2
    assert report["max_frames"] == 3
    assert report["used_nms"] is True
    assert report["preferred_codec"] == "VP80"
    assert report["frames_processed"] == 3
    assert report["frames_analyzed"] == 2
    assert len(report["detected_summary"]) == 1
    assert len(report["low_conf_summary"]) == 1


def test_bytetrack_local_config_aligns_low_conf_and_records_tracker_config(
    isolated_hardening_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    params = build_bytetrack_params(conf_threshold=0.15, low_conf_threshold=0.07, track_buffer=55)
    assert params["tracker_type"] == "bytetrack"
    assert params["track_high_thresh"] == 0.15
    assert params["new_track_thresh"] == 0.15
    assert params["track_low_thresh"] == 0.07
    assert params["track_low_thresh"] <= params["track_high_thresh"]
    assert params["track_buffer"] == 55
    assert params["match_thresh"] == 0.8
    assert params["fuse_score"] is True

    client, settings, _manager = isolated_hardening_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"stub-yolo")

    class _FakeYOLO:
        def __init__(self, _path: str, task: str = "detect") -> None:
            self.task = task
            self.predictor = None
            self.names = {0: "person"}

        def predict(self, source: np.ndarray, **_kwargs: object) -> list[SimpleNamespace]:
            # Detection score 0.18 < default site-packages 0.25, >= request conf_threshold 0.15
            rows = [([20.0, 25.0, 60.0, 95.0], 0, 0.18, None)]
            return [
                SimpleNamespace(
                    orig_img=source,
                    orig_shape=(source.shape[0], source.shape[1]),
                    names=self.names,
                    boxes=_FakeBoxes(rows),
                )
            ]

    fake_ultralytics = ModuleType("ultralytics")
    fake_ultralytics.YOLO = _FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    video_bytes = _create_synthetic_mp4(tmp_path / "bt_low_conf.mp4", frame_count=4)
    upload = client.post("/api/v1/media/upload", files={"file": ("bt_low_conf.mp4", video_bytes, "video/mp4")})
    media_id = upload.json()["media_id"]

    submit = client.post(
        "/api/v1/video/track",
        json={
            "media_id": media_id,
            "conf_threshold": 0.15,
            "include_low_conf": True,
            "low_conf_threshold": 0.08,
            "frame_stride": 2,
            "track_buffer": 60,
        },
    )
    assert submit.status_code == 202
    done = _poll_until_terminal(client, submit.json()["job_id"])
    assert done["status"] == "completed", done.get("error")
    assert done["tracker_config"]["track_high_thresh"] == 0.15
    assert done["tracker_config"]["new_track_thresh"] == 0.15
    assert done["tracker_config"]["track_low_thresh"] == 0.08
    assert done["tracker_config"]["track_buffer"] == 60

    report = client.get(f"/api/v1/reports/{done['report_id']}").json()
    assert report["unique_track_count"] == 1
    assert report["tracker_config"] == done["tracker_config"]
    assert any("per analyzed step" in note and "reduces" not in note for note in report["notes"])


def test_target_tracking_roi_validation_diagnostics_and_lock(
    isolated_hardening_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, settings, _manager = isolated_hardening_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"stub-yolo")

    video_bytes = _create_synthetic_mp4(tmp_path / "target_lock.mp4", width=160, height=120, frame_count=4)
    upload = client.post("/api/v1/media/upload", files={"file": ("target_lock.mp4", video_bytes, "video/mp4")})
    media_id = upload.json()["media_id"]

    # Out-of-bounds ROI completely outside 160x120 -> HTTP 422
    bad_roi = client.post(
        "/api/v1/tracking/target",
        json={"media_id": media_id, "roi_bbox": {"x1": 300, "y1": 300, "x2": 360, "y2": 360}},
    )
    assert bad_roi.status_code == 422

    # Out-of-range selection_frame >= frame_count (4) -> HTTP 422
    bad_frame = client.post(
        "/api/v1/tracking/target",
        json={
            "media_id": media_id,
            "roi_bbox": {"x1": 10, "y1": 20, "x2": 60, "y2": 95},
            "selection_frame": 4,
        },
    )
    assert bad_frame.status_code == 422

    seen_track_frames: list[int] = []
    seen_tracker_yamls: list[str] = []

    class _FakeYOLO:
        def __init__(self, _path: str, task: str = "detect") -> None:
            self.task = task
            self.predictor = None
            self.names = {0: "person"}

        def track(self, source: np.ndarray, tracker: str = "", **_kwargs: object) -> list[SimpleNamespace]:
            idx = len(seen_track_frames)
            seen_track_frames.append(idx)
            seen_tracker_yamls.append(tracker)
            assert Path(tracker).is_file()
            rows = [([20.0, 25.0, 60.0, 95.0], 0, 0.88, 7)]
            return [SimpleNamespace(names=self.names, boxes=_FakeBoxes(rows))]

    fake_ultralytics = ModuleType("ultralytics")
    fake_ultralytics.YOLO = _FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    # Case 1: Non-overlapping ROI -> active_frames == 0 with clear diagnostics + settings persisted
    miss_res = client.post(
        "/api/v1/tracking/target",
        json={
            "media_id": media_id,
            "roi_bbox": {"x1": 110, "y1": 10, "x2": 155, "y2": 60},
            "selection_frame": 0,
            "min_selection_iou": 0.25,
            "color_similarity_threshold": 0.70,
            "reacquisition_max_frames": 45,
            "show_other_tracks": False,
            "draw_trajectory": False,
        },
    )
    assert miss_res.status_code == 202
    miss_done = _poll_until_terminal(client, miss_res.json()["job_id"])
    assert miss_done["status"] == "completed", miss_done.get("error")
    assert miss_done["diagnostics"] is not None
    assert "min_selection_iou" in miss_done["diagnostics"]

    miss_report = client.get(f"/api/v1/reports/{miss_done['report_id']}").json()
    assert miss_report["active_frames"] == 0
    assert miss_report["roi_bbox"] == {"x1": 110.0, "y1": 10.0, "x2": 155.0, "y2": 60.0}
    assert miss_report["selection_frame"] == 0
    assert miss_report["min_selection_iou"] == 0.25
    assert miss_report["hsv_reacq_similarity"] == 0.70
    assert miss_report["reacq_window"] == 45
    assert miss_report["dim_non_target_tracks"] is False
    assert miss_report["draw_target_trail"] is False
    assert miss_report["diagnostics"] == miss_done["diagnostics"]

    # Case 2: Partially negative overhanging ROI clamped + selection_frame=1 analyzed despite frame_stride=2
    seen_track_frames.clear()
    lock_res = client.post(
        "/api/v1/tracking/target",
        json={
            "media_id": media_id,
            "roi_bbox": {"x1": -10, "y1": 20, "x2": 65, "y2": 100},
            "selection_frame": 1,
            "frame_stride": 2,
        },
    )
    assert lock_res.status_code == 202
    lock_done = _poll_until_terminal(client, lock_res.json()["job_id"])
    assert lock_done["status"] == "completed", lock_done.get("error")
    assert lock_done["diagnostics"] is None
    # Frames analyzed should include 0, 1 (selection_frame!), and 2
    assert len(seen_track_frames) == 3
    # Temporary YAML cleaned up after completion
    assert all(not Path(p).exists() for p in seen_tracker_yamls)

    lock_report = client.get(f"/api/v1/reports/{lock_done['report_id']}").json()
    assert lock_report["roi_bbox"] == {"x1": 0.0, "y1": 20.0, "x2": 65.0, "y2": 100.0}
    assert lock_report["active_frames"] >= 1
    assert lock_report["final_track_id"] == 7
    assert lock_report["diagnostics"] is None


def test_media_frame_preview_and_security(
    isolated_hardening_app: tuple[TestClient, Settings, ModelManager],
    tmp_path: Path,
) -> None:
    client, _settings, _manager = isolated_hardening_app

    video_bytes = _create_synthetic_mp4(tmp_path / "preview.mp4", width=160, height=120, frame_count=4)
    up_vid = client.post("/api/v1/media/upload", files={"file": ("preview.mp4", video_bytes, "video/mp4")})
    assert up_vid.status_code == 201
    vid_id = up_vid.json()["media_id"]

    res = client.get(f"/api/v1/media/{vid_id}/frame?frame_index=1")
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/jpeg"
    assert res.headers["x-frame-width"] == "160"
    assert res.headers["x-frame-height"] == "120"
    assert res.headers["x-frame-count"] == "4"
    assert res.headers["x-frame-index"] == "1"
    decoded = cv2.imdecode(np.frombuffer(res.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape[:2] == (120, 160)

    # Out-of-range frame_index -> 400
    assert client.get(f"/api/v1/media/{vid_id}/frame?frame_index=99").status_code == 400

    # Non-video media -> 400
    up_img = client.post("/api/v1/media/upload", files={"file": ("still.png", _encode_png(), "image/png")})
    img_id = up_img.json()["media_id"]
    assert client.get(f"/api/v1/media/{img_id}/frame?frame_index=0").status_code == 400

    # Path traversal / missing ID -> 404
    assert client.get("/api/v1/media/..%2F..%2F.env/frame").status_code == 404
    assert client.get("/api/v1/media/00000000000000000000000000000000/frame").status_code == 404
