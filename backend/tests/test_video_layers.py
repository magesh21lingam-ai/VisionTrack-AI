"""Mocked unit tests for Step 1 two-tier video detection & ByteTrack low-conf separation."""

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
    frame_count: int = 5,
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
            x_offset = 10 + idx * 12
            cv2.rectangle(frame, (x_offset, 25), (x_offset + 35, 90), (25, 80, 175), thickness=-1)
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
def isolated_video_layers_app(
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


def test_video_and_tracking_validation_422(
    isolated_video_layers_app: tuple[TestClient, Settings, ModelManager],
) -> None:
    client, _settings, _manager = isolated_video_layers_app

    for endpoint in ("/api/v1/video/analyze", "/api/v1/video/track"):
        assert (
            client.post(
                endpoint,
                json={"media_id": "abc", "conf_threshold": 0.25, "low_conf_threshold": 0.25},
            ).status_code
            == 422
        )
        assert (
            client.post(
                endpoint,
                json={"media_id": "abc", "low_conf_threshold": 0.30},
            ).status_code
            == 422
        )
        assert (
            client.post(
                endpoint,
                json={"media_id": "abc", "low_conf_cap_per_frame": 0},
            ).status_code
            == 422
        )
        assert (
            client.post(
                endpoint,
                json={"media_id": "abc", "low_conf_cap_per_frame": 101},
            ).status_code
            == 422
        )


def test_video_detection_single_model_load_midclip_consistent_colors_and_peak_summary(
    isolated_video_layers_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, settings, manager = isolated_video_layers_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"stub-yolo")

    yolo_init_calls = 0
    predict_calls = 0
    rendered_color_maps: list[dict[str, str] | None] = []
    rendered_low_flags: list[bool] = []

    class _FakeYOLO:
        def __init__(self, _path: str, task: str = "detect") -> None:
            nonlocal yolo_init_calls
            yolo_init_calls += 1
            self.task = task
            self.predictor = None
            self.names = {0: "person", 1: "bicycle", 2: "car"}

        def predict(self, source: np.ndarray, **_kwargs: object) -> list[SimpleNamespace]:
            nonlocal predict_calls
            call_idx = predict_calls
            predict_calls += 1
            assert manager.loaded_models() == ["yolo26n"]

            if call_idx == 0:
                rows = [([10.0, 20.0, 50.0, 100.0], 0, 0.88)]
            elif call_idx == 1:
                # Mid-clip entry of bicycle + low-conf car
                rows = [
                    ([70.0, 25.0, 120.0, 95.0], 1, 0.81),
                    ([125.0, 60.0, 155.0, 110.0], 2, 0.13),
                ]
            else:
                # 2 people + 1 bicycle
                rows = [
                    ([15.0, 20.0, 55.0, 100.0], 0, 0.90),
                    ([58.0, 22.0, 95.0, 98.0], 0, 0.76),
                    ([100.0, 30.0, 145.0, 105.0], 1, 0.84),
                ]
            return [
                SimpleNamespace(
                    orig_img=source,
                    orig_shape=(source.shape[0], source.shape[1]),
                    names=self.names,
                    boxes=_FakeBoxes(rows),
                )
            ]

    from app.services import video_service as vs_module

    orig_draw = vs_module.draw_detections_overlay

    def _spy_draw(frame_bgr, detections, *, low_conf_detections=None, include_low_conf=False, class_colors=None):
        rendered_color_maps.append(class_colors)
        rendered_low_flags.append(bool(include_low_conf))
        return orig_draw(
            frame_bgr,
            detections,
            low_conf_detections=low_conf_detections,
            include_low_conf=include_low_conf,
            class_colors=class_colors,
        )

    monkeypatch.setattr("ultralytics.YOLO", _FakeYOLO)
    monkeypatch.setattr(vs_module, "draw_detections_overlay", _spy_draw)

    src_bytes = _create_synthetic_mp4(tmp_path / "src_det.mp4", frame_count=5)
    up_res = client.post(
        "/api/v1/media/upload",
        files={"file": ("clip.mp4", src_bytes, "video/mp4")},
    )
    assert up_res.status_code == 201
    media_id = up_res.json()["media_id"]

    submit_res = client.post(
        "/api/v1/video/analyze",
        json={
            "media_id": media_id,
            "frame_stride": 2,
            "conf_threshold": 0.25,
            "include_low_conf": True,
            "low_conf_threshold": 0.08,
            "preferred_codec": "VP80",
        },
    )
    assert submit_res.status_code == 202
    final_job = _poll_until_terminal(client, submit_res.json()["job_id"])
    assert final_job["status"] == "completed", final_job.get("error")

    # Model loaded strictly once per job under MAX_ACTIVE_MODELS=1
    assert yolo_init_calls == 1
    assert predict_calls == 3  # frames 0, 2, 4

    # Pass 2 computed video-wide colors across all 5 frames consistently from frame 0
    assert len(rendered_color_maps) == 5
    first_map = rendered_color_maps[0]
    assert first_map is not None
    assert set(first_map.keys()) == {"person", "bicycle", "car"}
    assert len(set(first_map.values())) == 3
    assert all(cmap == first_map for cmap in rendered_color_maps)
    assert all(rendered_low_flags)

    # Summary checks on BOTH Job API response and persisted Report JSON
    report = client.get(f"/api/v1/reports/{final_job['report_id']}").json()
    for container in (final_job, report):
        assert container["class_colors"] == first_map
        det_by_cls = {item["class_name"]: item for item in container["detected_summary"]}
        assert det_by_cls["person"]["peak_per_frame"] == 2
        assert det_by_cls["person"]["frames_present"] == 2
        assert det_by_cls["person"]["max_confidence"] == pytest.approx(0.90, abs=1e-3)
        assert det_by_cls["person"]["source"] == "COCO"
        assert det_by_cls["person"]["unique_track_ids"] is None

        assert det_by_cls["bicycle"]["peak_per_frame"] == 1
        assert det_by_cls["bicycle"]["frames_present"] == 2

        low_by_cls = {item["class_name"]: item for item in container["low_conf_summary"]}
        assert list(low_by_cls.keys()) == ["car"]
        assert low_by_cls["car"]["peak_per_frame"] == 1
        assert low_by_cls["car"]["frames_present"] == 1
        assert low_by_cls["car"]["max_confidence"] == pytest.approx(0.13, abs=1e-3)


def test_bytetrack_excludes_low_conf_from_tracker_and_reports_unique_track_ids(
    isolated_video_layers_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, settings, manager = isolated_video_layers_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"stub-yolo")

    yolo_init_calls = 0
    tracker_input_confs: list[list[float]] = []

    class _FakeYOLO:
        def __init__(self, _path: str, task: str = "detect") -> None:
            nonlocal yolo_init_calls
            yolo_init_calls += 1
            self.task = task
            self.predictor = None
            self.names = {0: "person", 2: "car", 16: "dog"}

        def predict(self, source: np.ndarray, **_kwargs: object) -> list[SimpleNamespace]:
            assert manager.loaded_models() == ["yolo26n"]
            rows = [
                ([20.0, 20.0, 65.0, 100.0], 0, 0.86),   # primary person -> goes to ByteTrack
                ([110.0, 60.0, 150.0, 110.0], 2, 0.12), # low_conf car -> excluded from ByteTrack
                ([75.0, 70.0, 105.0, 108.0], 16, 0.11), # low_conf dog -> excluded from ByteTrack
            ]
            return [
                SimpleNamespace(
                    orig_img=source,
                    orig_shape=(source.shape[0], source.shape[1]),
                    names=self.names,
                    boxes=_FakeBoxes(rows),
                )
            ]

    from ultralytics.trackers.byte_tracker import BYTETracker

    orig_update = BYTETracker.update

    def _spy_update(self, results, img=None, feats=None, **kwargs):
        tracker_input_confs.append([float(c) for c in results.conf.tolist()])
        return orig_update(self, results, img, feats, **kwargs)

    monkeypatch.setattr("ultralytics.YOLO", _FakeYOLO)
    monkeypatch.setattr(BYTETracker, "update", _spy_update)

    src_bytes = _create_synthetic_mp4(tmp_path / "src_track.mp4", frame_count=4)
    up_res = client.post(
        "/api/v1/media/upload",
        files={"file": ("track.mp4", src_bytes, "video/mp4")},
    )
    assert up_res.status_code == 201
    media_id = up_res.json()["media_id"]

    submit_res = client.post(
        "/api/v1/video/track",
        json={
            "media_id": media_id,
            "frame_stride": 1,
            "conf_threshold": 0.25,
            "include_low_conf": True,
            "low_conf_threshold": 0.08,
            "preferred_codec": "VP80",
        },
    )
    assert submit_res.status_code == 202
    final_job = _poll_until_terminal(client, submit_res.json()["job_id"])
    assert final_job["status"] == "completed", final_job.get("error")

    assert yolo_init_calls == 1
    assert len(tracker_input_confs) == 4
    # ByteTrack ONLY received >= 0.25 primary boxes on every frame, never 0.12 or 0.11 noise
    for frame_confs in tracker_input_confs:
        assert len(frame_confs) == 1
        assert all(c >= 0.25 for c in frame_confs)

    report = client.get(f"/api/v1/reports/{final_job['report_id']}").json()
    assert report["unique_track_count"] == 1
    assert len(report["tracks"]) == 1
    assert report["tracks"][0]["class_name"] == "person"

    det_by_cls = {item["class_name"]: item for item in report["detected_summary"]}
    assert list(det_by_cls.keys()) == ["person"]
    assert det_by_cls["person"]["unique_track_ids"] == 1
    assert det_by_cls["person"]["peak_per_frame"] == 1
    assert det_by_cls["person"]["frames_present"] == 4

    low_by_cls = {item["class_name"]: item for item in report["low_conf_summary"]}
    assert set(low_by_cls.keys()) == {"car", "dog"}
    assert low_by_cls["car"]["unique_track_ids"] is None
    assert low_by_cls["dog"]["frames_present"] == 4
